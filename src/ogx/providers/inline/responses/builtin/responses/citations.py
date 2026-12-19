# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Citations in Responses answers.

web_search results are listed to the model as `[N] url`, numbered across the conversation. The model
cites `[N]`, and CitationRewriter replaces each cited number with ` ([domain](url))` and a url_citation spanning
that link. file_search keeps its `<|file-id|>` markers, which the same pass removes and turns into file_citations.
"""

import ipaddress
import json
import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from unicodedata import category, normalize
from urllib.parse import urlsplit

from ogx_api import (
    OpenAIChatCompletionContentPartTextParam,
    OpenAIResponseAnnotationCitation,
    OpenAIResponseAnnotationFileCitation,
    OpenAIResponseInputFunctionToolCallOutput,
    OpenAIResponseMessage,
    OpenAIResponseOutputMessageFileSearchToolCall,
    OpenAIResponseOutputMessageFunctionToolCall,
    OpenAIResponseOutputMessageWebSearchToolCall,
    WebSearchActionSearch,
)

Annotation = OpenAIResponseAnnotationCitation | OpenAIResponseAnnotationFileCitation

# Sent on every inference call that has numbers to cite. Each rule names a marker the rewriter leaves as text or a
# form models used instead of [N].
CITATION_INSTRUCTION = (
    "Each source your searches and page reads return is listed with a number in square brackets, like [3]. "
    "Cite each claim you take from a source with that source's number at the end of the sentence, bullet or "
    "table cell it supports, before the full stop and with a space before it, like 'A fact [3].' Write one "
    "number per bracket, [3] or [3][7], never [3, 7] or [3-7]. Do not put a marker at the start of a line, "
    "after a heading or right after a colon. Use only numbers that were listed. Write the marker with these "
    "exact characters in every language, including Arabic: [3], not [٣] and not [مصدر 3]. For example: "
    "'تقع المدينة على ساحل البحر [2].' Never write a source's name, link or URL in place of its number, and do not "
    "add a list of sources: each number becomes a link for the reader."
)

_MAX_URL_CHARS = 2048
# Past this many links an answer keeps its markers as text, so a long URL cited many times stays cheap.
_MAX_LINKS = 64
_MAX_TITLE_CHARS = 200
# Percent-encoded in an inserted link destination, so it cannot end early, escape a character, split a table cell,
# close a code span, or leave an HTML attribute it was put in. Other characters stay for the renderer to encode.
_LINK_ESCAPED = re.compile(r"[()\[\]<>\"'\\|`]")
# Marker look-alikes, variation selectors, and letters and marks that render as nothing. Together with the C
# categories (tag characters and the ZWJ among them) this leaves a title no hidden text.
_TITLE_DROPPED = frozenset(
    [
        *"[]<>【】\u034f\u115f\u1160\u3164\uffa0\u2800",
        *map(chr, range(0xFE00, 0xFE10)),
        *map(chr, range(0xE0100, 0xE01F0)),
    ]
)

_NUMERIC_LABEL = re.compile(r"0x[0-9a-f]*|[0-9]+")
_INTERNAL_SUFFIXES = (
    ".internal",
    ".local",
    ".localdomain",
    ".localhost",
    ".home.arpa",
    ".lan",
    ".corp",
    ".intranet",
    ".svc",
    ".cluster.local",
)
# IPv6 forms that carry an IPv4 address in their last 32 bits: compatible, mapped, translated and NAT64.
_EMBEDS_IPV4 = tuple(
    ipaddress.IPv6Network(network) for network in ("::/96", "::ffff:0:0/96", "::ffff:0:0:0/96", "64:ff9b::/96")
)
_NUMBER = r"[1-9][0-9]{0,3}"
# The URL is the line's last word. Only a whitespace character ends the part before it, so a long line without
# one is scanned once, not once per position as a lazy ".*?" would.
_LISTED_LINE = re.compile(r"^\[(?P<number>[1-9][0-9]{0,3})\] (?:[^\n]*[^\S\n])?(?P<url>\S+)$", re.MULTILINE)
_NUMBERS = rf"{_NUMBER}(?:, ?{_NUMBER}){{0,5}}"
_FILE_ID = r"file-[A-Za-z0-9_-]{1,64}"
# A file marker <|id|>, [id] or (id), with the space before it and any parentheses around it. It counts in code too.
_FILE = (
    rf" ?(?P<paren>\()?(?:<\|(?P<pipe>{_FILE_ID})\|>|\[(?P<bracket>{_FILE_ID})\]|\((?P<round>{_FILE_ID})\))(?(paren)\))"
)
# Outside code: a backtick run that opens code, a web marker [N] or [N, M], or a file marker. Whether a web marker
# cites is decided by CitationRewriter._cites.
_TOKEN = re.compile(rf"(?P<ticks>(?<!`)`+)|\[(?P<numbers>{_NUMBERS})\]|{_FILE}")
_FILE_PREFIX = r"(?:f(?:i(?:l(?:e(?:-[A-Za-z0-9_-]{0,64})?)?)?)?)?"
# A tail that more text could still turn into a token, or a [N] whose next two characters are not all here yet.
# It is held back until that is settled.
_HOLD = re.compile(
    r"(?<!`)`{1,2}\Z"
    rf"| ?(?:\(?(?:<(?:\|{_FILE_PREFIX}(?:\|>?)?)?|\[{_FILE_PREFIX}\]?|\({_FILE_PREFIX}\)?))?\Z"
    rf"|\[(?:{_NUMBER}(?:, ?(?:{_NUMBER})?){{0,5}}(?:\](?s:.)?)?)?\Z"
)
# Links the model writes itself, checked when web citations are on: [text](url) or ![alt](url), alone or in
# parentheses, an autolink <url>, a bare URL, or a reference definition. Each part has a fixed bound and repeats
# possessively, so a run of link starts costs linear time. A URL stops at a character that can start another token,
# so no hold splits one. The space before a link is part of it, so a link that leaves no text takes its space too.
_LINK_TEXT = r"[^\[\]`\n]{0,300}+"
# Around a destination CommonMark allows spaces and tabs with at most one line ending.
_SPACES = r"[ \t]{0,256}+"
_WS = rf"{_SPACES}(?:(?:\r\n?|\n){_SPACES})?"
_WS1 = rf"(?:[ \t]{{1,256}}+(?:(?:\r\n?|\n){_SPACES})?|(?:\r\n?|\n){_SPACES})"
# Not a space, control or parenthesis; a backslash may escape ASCII punctuation.
_DEST_CHAR = r"(?:[^\x00-\x20\x7f()\\]|\\[!-/:-@\[-`{-~]?)"
# A link destination may hold one pair of parentheses, as in a Wikipedia URL, or be in angle brackets.
_DEST = rf"{_DEST_CHAR}{{0,2048}}+(?:\({_DEST_CHAR}{{0,256}}+\){_DEST_CHAR}{{0,256}}+)?"
_DEST_START = rf"{_DEST_CHAR}{{0,2048}}+(?:\({_DEST_CHAR}{{0,256}}+(?:\){_DEST_CHAR}{{0,256}}+)?)?"
_ANGLE_DEST = r"(?:[^<>\r\n\\]|\\[!-/:-@\[-`{-~]?){0,2048}+"
_TITLE = r"""(?s:"(?:[^"\\]|\\.?){0,300}+"|'(?:[^'\\]|\\.?){0,300}+'|\((?:[^()\\]|\\.?){0,300}+\))"""
_TITLE_START = r"""(?s:"(?:[^"\\]|\\.?){0,300}+"?|'(?:[^'\\]|\\.?){0,300}+'?|\((?:[^()\\]|\\.?){0,300}+\)?)"""
# A definition's title on its own line; one that goes on is left as text.
_LINE_TITLE = r"""(?:"(?:[^"\\\r\n]|\\.?){0,300}+"|'(?:[^'\\\r\n]|\\.?){0,300}+'|\((?:[^()\\\r\n]|\\.?){0,300}+\))"""
_LINK_DEST = rf"\({_WS}(?:<(?P<angle>{_ANGLE_DEST})>|(?P<dest>{_DEST}))(?:{_WS1}{_TITLE})?{_WS}\)"
_AFTER_DEST_START = rf"(?:{_WS1}(?:{_TITLE_START}|{_TITLE}{_WS}\)?)?|{_WS}\)?)"
_LINK_DEST_START = rf"\({_WS}(?:<{_ANGLE_DEST}(?:>{_AFTER_DEST_START})?|{_DEST}{_AFTER_DEST_START}|{_DEST_START})?"
_URL_CHAR = r"[^\s()<>\[\]`!]"
# A bare URL may end in one pair of parentheses. Text after them would let a URL inside it start a hold.
_URL_REST = rf"{_URL_CHAR}{{0,2048}}+(?:\({_URL_CHAR}{{0,256}}+\))?"
# Bare email addresses, mailto: and xmpp: are left alone: GFM links them only to start an email, a low risk.
_BARE_URL = rf"(?i:https?)://{_URL_REST}"
# GFM also links "www." without a scheme, even with nothing after it, but not after these characters. A removal
# never ends in one, so the character stays next to "www" (bar a URL cut at its bound).
_WWW_URL = rf"(?<![A-Za-z0-9./:-])(?i:www)\.{_URL_REST}"
_AUTOLINK_REST = r"[^\x00-\x20\x7f<>]{0,2048}+"
_BARE_URL_START = rf"{_URL_CHAR}{{0,2048}}+(?:\({_URL_CHAR}{{0,256}}+\)?)?"
# Any scheme or none ("//host"), then anything but a space, control or angle bracket, so a javascript:, data: or
# mailto: autolink is removed like an unlisted page.
_AUTOLINK = rf"(?:[A-Za-z][A-Za-z0-9+.-]{{1,31}}:|//){_AUTOLINK_REST}"
_MODEL_LINK = (
    rf"(?P<space> )?(?P<lparen>\()?(?:(?P<bang>!)?\[(?P<link_text>{_LINK_TEXT}|\[{_NUMBER}\])\]{_LINK_DEST}"
    rf"|<(?P<auto>{_AUTOLINK})>|(?P<bare>{_BARE_URL}|{_WWW_URL}))(?(lparen)\))"
)
# "[label]: url" at the start of a line, quote or list item, unless text follows the URL on its line. It would
# turn [x][label], [x][] and [x] into links, so it is checked like a link. The rest of the line is held.
_DEF_PREFIX_CHARS = " \t>*+-.)0123456789"
_DEF_PREFIX = rf"[{re.escape(_DEF_PREFIX_CHARS)}]{{0,256}}+"
_LABEL = r"(?:[^\[\]\\]|\\(?s:.)?){1,999}+"
_DEF = (
    rf"(?m:^)(?P<def_prefix>{_DEF_PREFIX})\[{_LABEL}\]:{_WS}"
    rf"(?:<(?P<def_angle>{_ANGLE_DEST})>|(?P<def_dest>{_DEST_CHAR}{_DEST}|\({_DEST_CHAR}{{0,256}}+\){_DEST}))"
    rf"(?:[ \t]{{1,256}}+{_LINE_TITLE})?(?![ \t]{{1,256}}+[^ \t\r\n\"'(])"
)
_DEF_START = (
    rf"(?m:^){_DEF_PREFIX}(?:\[(?:[^\[\]\\]|\\(?s:.)?){{0,999}}+"
    rf"(?:\](?::(?:[^\r\n]{{0,4096}}+|[ \t]{{0,256}}+(?:\r\n?|\n)[^\r\n]{{0,4096}}+))?)?)?\Z"
)
# A "(" right after "]" that starts no link we checked: split from it, so the renderer cannot read one there.
_SPLIT = r"(?<=\])(?P<split>\()"
_TOKEN_LINKS = re.compile(rf"(?P<ticks>(?<!`)`+)|{_DEF}|{_FILE}|{_SPLIT}|{_MODEL_LINK}|\[(?P<numbers>{_NUMBERS})\]")
_HOLD_LINKS = re.compile(
    rf"{_HOLD.pattern}| ?\(?!?(?:\[(?:{_LINK_TEXT}|\[(?:{_NUMBER}\]?)?)(?:\](?:{_LINK_DEST_START})?)?)?\Z"
    rf"| ?\(?(?i:h(?:t(?:t(?:p(?:s?(?::(?:/(?:/{_BARE_URL_START})?)?)?)?)?)?)?)\Z"
    rf"| ?\(?(?<![A-Za-z0-9./:-])(?i:w(?:w(?:w(?:\.{_BARE_URL_START})?)?)?)\Z"
    rf"| ?\(?<(?:[A-Za-z][A-Za-z0-9+.-]{{0,31}}(?::{_AUTOLINK_REST}>?)?|/(?:/{_AUTOLINK_REST}>?)?)?\Z"
    rf"|{_DEF_START}"
)
# A hold, or a token whose text a hold cannot start in: a title or a line of a link may look like one.
_HOLD_OR_TOKEN = re.compile(rf"(?P<held>{_HOLD_LINKS.pattern})|{_TOKEN_LINKS.pattern}")
# How far past a hold a definition looks to see whether text follows it on its line.
_LOOKAHEAD = 258
_BARE_URLS = re.compile(rf"{_BARE_URL}|{_WWW_URL}")
# A renderer may not read code where we do, so links are checked in code too; code only keeps [N] as text.
_MODEL_LINKS = re.compile(rf"{_DEF}|{_SPLIT}|{_MODEL_LINK}")
# Link text that is only a number, likely a copied marker; the citation shows its source instead.
_NUMBER_TEXT = re.compile(r"\[?[0-9]{1,4}\]?")
# Trailing characters a bare URL leaves to the sentence, as GitHub's autolinks do.
_URL_TRAILING = ".,:;!?*_~'\""

# What a web marker may not follow, and may not follow across whitespace (a value, as in "x = [1]"). A list
# [N, M] must also come right after a word and a space, and end its clause, so "[1, 2] as" is text.
_NOT_BEFORE = frozenset("[,=(")
_NOT_AFTER_VALUE = frozenset("=:")
# Punctuation, in any script, that may follow a citation; the rest would make it a link, a word, a path or a label.
_NOT_AFTER = frozenset("-'/(]:")
_MARKDOWN_AFTER = frozenset("*_~<")
# Inside code opened by a run of 1, 2 or 3+ backticks: what ends it, or a file marker, or with web citations on
# a model link.
_CODE_END = {1: r"(?<!`)`(?!`)|\n", 2: r"(?<!`)``(?!`)|\n", 3: r"(?<!`)`{3,}"}
_CODE = {n: re.compile(rf"(?:{end})|{_FILE}") for n, end in _CODE_END.items()}
_CODE_LINKS = {
    n: re.compile(rf"(?P<ticks>{end})|{_DEF}|{_FILE}|{_SPLIT}|{_MODEL_LINK}") for n, end in _CODE_END.items()
}


def valid_url(url: object) -> str | None:
    """url, unchanged, if it is a printable http(s) URL without spaces or angle brackets, whose host is public and
    an IPv6 address or made of letters, marks, digits, "-" and "_", else None."""
    if not isinstance(url, str) or len(url) > _MAX_URL_CHARS or not url.isprintable() or any(c in url for c in " <>"):
        return None
    try:
        parts = urlsplit(url)
        host, _port = parts.hostname or "", parts.port
        if "[" in parts.netloc:
            ipaddress.IPv6Address(host)  # not an IPvFuture literal such as [v1.x]
        else:
            host.encode("idna")  # only to reject empty and over-long labels
    except ValueError:
        return None
    # "%" in the host is an IPv6 zone id, which ipaddress accepts, or an encoded host.
    if parts.scheme not in ("http", "https") or not host or len(host) > 253 or "@" in parts.netloc or "%" in host:
        return None
    if not _public_host(host):  # a link to an internal host is never a source
        return None
    return url if "[" in parts.netloc or all(c in ".-_" or category(c)[0] in "LMN" for c in host) else None


def _public_host(host: str) -> bool:
    """Whether host can name a public site: not a non-global or multicast address, not a host a browser reads
    as one, not an internal name such as localhost or *.internal, and not a single label. A public name that
    resolves to a private address (nip.io and the like) cannot be told from the URL."""
    if normalize("NFKC", host).lower() != host.lower():
        return False  # full-width and compatibility forms a browser folds into another host
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        try:
            name = host.encode("idna").decode("ascii").lower().rstrip(".")
        except UnicodeError:
            return False
        labels = name.split(".")
        # A numeric last label makes a browser read the host as an IPv4 address, as in 127.1 or 0x7f.0.0.1.
        if len(labels) < 2 or labels[-1] == "localhost" or _NUMERIC_LABEL.fullmatch(labels[-1]):
            return False
        return not any(f".{name}".endswith(suffix) for suffix in _INTERNAL_SUFFIXES)
    if isinstance(ip, ipaddress.IPv6Address) and any(ip in network for network in _EMBEDS_IPV4):
        ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
    return ip.is_global and not ip.is_multicast


def link_label(url: str) -> str:
    """The domain an inserted link shows, in punycode, so a look-alike host cannot pass for another. NFKC maps it
    to the host a browser resolves, as for full-width letters."""
    host = normalize("NFKC", urlsplit(url).hostname or "").lower().removeprefix("www.")
    return ".".join(part if part.isascii() else "xn--" + part.encode("punycode").decode() for part in host.split("."))


def sanitize_title(title: object, url: str) -> str:
    """title as one line of visible text with no marker look-alikes, else the URL's domain."""
    text = " ".join(title.split()) if isinstance(title, str) else ""
    kept = "".join(c for c in text if c == " " or (c not in _TITLE_DROPPED and category(c)[0] != "C"))
    return " ".join(kept.split())[:_MAX_TITLE_CHARS].strip() or link_label(url)


@dataclass(frozen=True, slots=True)
class WebSource:
    """A web_search result: its URL as the tool returned it, a sanitised title, and the label and escaped target
    of the link that cites it."""

    url: str
    title: str
    label: str
    target: str

    @classmethod
    def of(cls, url: str, title: object) -> "WebSource":
        # An escaped "&" cannot start a character reference.
        target = _LINK_ESCAPED.sub(lambda c: f"%{ord(c[0]):02X}", url).replace("&", "\\&")
        return cls(url, sanitize_title(title, url), link_label(url), target)


class CitationRegistry:
    """The web sources of one conversation, under the numbers the model sees.

    file_search labels its chunks [1], [2], ... in each search until the conversation has a web number. From then
    on its labels start above every number shown so far, and new web numbers always do, so no number names two
    things. Only numbers listed to the model in this request are cited; the rest only keep the count.
    """

    def __init__(self) -> None:
        self.numbers: dict[str, int] = {}
        self.sources: dict[int, WebSource] = {}
        self.shown = 0
        self.listed: set[int] = set()

    def label_chunks(self, count: int) -> int:
        """The first of the labels for one search's count chunks."""
        first = self.shown + 1 if self.numbers else 1
        self.shown = max(self.shown, first + count - 1)
        return first

    def add(self, url: object, title: object, listed: bool = True) -> int | None:
        """The number of url, which a search of this request lists to the model unless listed is False."""
        if (checked := valid_url(url)) is None:
            return None
        number = self.numbers.get(checked)
        if number is None:
            number = self.numbers[checked] = self.shown = self.shown + 1
        if listed:
            self.listed.add(number)
        if number in self.sources and self.sources[number].title != self.sources[number].label:
            return number  # the first real title stays; a domain fallback gives way to one
        self.sources[number] = WebSource.of(checked, title)
        return number

    def mark_listed(self, messages: Iterable[object]) -> None:
        """Mark the numbers that the messages sent to the model list as "[N] title url"."""
        for message in messages:
            self.listed.update(self._numbers_listed(getattr(message, "content", None)))

    def lists_shown(self, content: object) -> bool:
        """Whether a message content lists a number the model is shown."""
        return any(number in self.listed for number in self._numbers_listed(content))

    def _numbers_listed(self, content: object) -> Iterator[int]:
        for text in _texts(content):
            for line in _LISTED_LINE.finditer(text):
                number = int(line["number"])
                if (source := self.sources.get(number)) and source.url == line["url"]:
                    yield number

    def with_instruction(self, messages: list[Any]) -> list[Any]:
        """messages with the citation instruction once, after the last tool message that lists shown numbers,
        outside its untrusted wrap. Unchanged when none does."""
        for i in range(len(messages) - 1, -1, -1):
            message = messages[i]
            if getattr(message, "role", None) == "tool" and self.lists_shown(message.content):
                content = message.content
                instructed = (
                    f"{content}\n\n{CITATION_INSTRUCTION}"
                    if isinstance(content, str)
                    else [*content, OpenAIChatCompletionContentPartTextParam(text=CITATION_INSTRUCTION)]
                )
                return [*messages[:i], message.model_copy(update={"content": instructed}), *messages[i + 1 :]]
        return messages

    def with_numbered_links(self, messages: list[Any]) -> list[Any]:
        """messages with earlier answers' links to listed sources shown as their [n], and other links removed, so
        the model cites by number instead of copying a link."""
        return [
            message.model_copy(update={"content": map_text(message.content, self._numbered_links)})
            if getattr(message, "role", None) == "assistant" and message.content
            else message
            for message in messages
        ]

    def _numbered_links(self, text: str) -> str:
        out: list[str] = []  # no empty pieces
        i, number_end, removed = 0, -2, -1

        def add(*pieces: str) -> None:
            for piece in filter(None, pieces):
                if len(out) == removed and (separator := _separator(out[-1][-1] if out else "", piece[0])):
                    out.append(separator)
                out.append(piece)

        while match := _MODEL_LINKS.search(text, i):
            add(text[i : match.start()])
            i = match.end()
            if match["split"]:
                add(" (")
                continue
            add(match["def_prefix"])
            source, link_text, trailing = _link_parts(match, self)
            if source is None:
                kept = f"({link_text})" if link_text and match["lparen"] else link_text
                removed = len(out)
                add(match["space"] if kept else "", kept)
            else:
                out.extend(filter(None, [match["space"], link_text if _shows_text(link_text, source) else ""]))
                if number_end == len(out) - 1 and not out[-1].strip(" \t"):
                    out.pop()  # adjacent citations read as [1][2]
                elif number_end != len(out) and out and not out[-1][-1].isspace():
                    out.append(" ")
                out.append(f"[{self.numbers[source.url]}]")
                number_end = len(out)
            add(trailing)
            removed = len(out)  # a number ends in "]" too
        add(text[i:])
        return "".join(out)

    def number_replayed(self, text: str) -> str:
        """text with each "- <url>" line of a numbered source as "[n] <url>"."""

        def numbered(line: re.Match[str]) -> str:
            number = self.numbers.get(line["url"])
            return f"[{number}] {line['url']}" if number else line[0]

        return _REPLAYED_URL_LINE.sub(numbered, text)

    def shown_number(self, url: object) -> int | None:
        """The number of url if the model was already shown it; never a new one."""
        number = self.numbers.get(url) if isinstance(url, str) else None
        return number if number in self.listed else None

    def cited(self, number: int) -> WebSource | None:
        return self.sources.get(number) if number in self.listed else None

    def cited_url(self, url: str) -> WebSource | None:
        """The listed source at url, as the tool returned it or as the target of a link that cites it."""
        return next((s for n, s in self.sources.items() if n in self.listed and url in (s.url, s.target)), None)

    def cited_bare_url(self, url: str) -> tuple[WebSource | None, str]:
        """The listed source a bare URL names, and the URL as it names it: url itself or url less some of its
        trailing punctuation, longest first. Else None and url less all of that punctuation."""
        shortest = len(url.rstrip(_URL_TRAILING))
        named = [
            (len(candidate), source)
            for n, source in self.sources.items()
            if n in self.listed
            for candidate in (source.url, source.target)
            if shortest <= len(candidate) <= len(url) and url.startswith(candidate)
        ]
        length, source = max(named, key=lambda named: named[0], default=(shortest, None))
        return source, url[:length]

    def replay(self, items: Iterable[object], stored: bool) -> None:
        """Number the sources of earlier web_search_call items, and of searches a client replays as function_call
        items with their outputs, and the chunks of earlier file_search_call items (one result per chunk). Only
        stored items, the server's own output, give titles, from their url_citations; a client can send any
        title."""
        items = list(items)
        titles = _url_citation_titles(items) if stored else {}
        outputs = {
            item.call_id: item.output for item in items if isinstance(item, OpenAIResponseInputFunctionToolCallOutput)
        }
        for item in items:
            if isinstance(item, OpenAIResponseOutputMessageFunctionToolCall) and item.name in REPLAYED_WEB_CALLS:
                # As live, a page read only shows a number a search gave its URL; number_replayed shows it.
                if _is_page_read(item):
                    continue
                for url in replayed_urls(outputs.get(item.call_id)):
                    self.add(url, None, listed=False)
            elif isinstance(item, OpenAIResponseOutputMessageFileSearchToolCall):
                self.label_chunks(len(item.results or []))
            elif isinstance(item, OpenAIResponseOutputMessageWebSearchToolCall) and isinstance(
                item.action, WebSearchActionSearch
            ):
                for source in item.action.sources or []:
                    self.add(source.url, titles.get(source.url), listed=False)

    def source_list(self, numbers: Iterable[int]) -> str:
        # Titles are in the results already; the list only pairs each number with its URL.
        return "Sources:\n" + "\n".join(f"[{n}] {self.sources[n].url}" for n in numbers)


# The function names a client replays earlier web calls under, and the line each page of a result is kept as.
REPLAYED_WEB_CALLS = frozenset({"web_search", "web_open"})
_REPLAYED_URL_LINE = re.compile(r"^- (?P<url>\S+)$", re.MULTILINE)


_PAGE_MARKER = re.compile(rf"\[(?P<numbers>{_NUMBERS})\]")


def escape_markers(text: str) -> str:
    """text with every [N] or [N, M] it holds in fullwidth brackets, so page text cannot cite a source."""
    return _PAGE_MARKER.sub(lambda m: f"\uff3b{m['numbers']}\uff3d", text)


def _is_page_read(call: OpenAIResponseOutputMessageFunctionToolCall) -> bool:
    """Whether a replayed web call read a page rather than searched: web_open, or arguments with a "url"."""
    if call.name == "web_open":
        return True
    arguments = _json_object(call.arguments)
    return arguments is not None and "url" in arguments


def _json_object(text: str) -> dict[str, Any] | None:
    """text parsed as a JSON object, else None. Replayed arguments come from the client."""
    try:
        parsed = json.loads(text)
    except (ValueError, RecursionError):  # RecursionError: deeply nested input
        return None
    return parsed if isinstance(parsed, dict) else None


def replayed_urls(output: object) -> list[str]:
    """The valid http(s) URLs of a replayed web call's "- <url>" lines, in order."""
    return [url for text in _texts(output) for url in _REPLAYED_URL_LINE.findall(text) if valid_url(url)]


def _texts(content: object) -> list[str]:
    """The text of a message content or tool output: a string, or the text of each part."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [text for part in content if isinstance(text := getattr(part, "text", None), str)]
    return []


def map_text(content: str | list[Any], change: Callable[[str], str]) -> str | list[Any]:
    """content with change applied to its text, a string or each text part."""
    if isinstance(content, str):
        return change(content)
    return [
        part.model_copy(update={"text": change(part.text)})
        if isinstance(part, OpenAIChatCompletionContentPartTextParam)
        else part
        for part in content
    ]


def _link_parts(match: re.Match[str], registry: CitationRegistry) -> tuple[WebSource | None, str, str]:
    """A model-written link's listed source, its text without URLs, and what a bare URL leaves to the sentence."""
    text = _BARE_URLS.sub("", match["link_text"] or "").strip()
    text = "" if _NUMBER_TEXT.fullmatch(text) else text
    if not match["bare"]:
        url = next(filter(None, (match[g] for g in ("dest", "angle", "auto", "def_dest", "def_angle"))), "")
        return registry.cited_url(url), text, ""
    bare = match["bare"]
    for scheme in ("https://", "http://") if bare[:1] in "wW" else ("",):
        source, url = registry.cited_bare_url(scheme + bare)
        if source is not None:
            break
    # In parentheses the URL is all there is; punctuation before ")" is not the sentence's.
    return source, text, "" if match["lparen"] else bare[len(url) - len(scheme) :]


def _separator(before: str, after: str) -> str:
    """What keeps the characters on either side of removed text apart: an escape for a "[" that may now start a
    line's reference definition, a space where they would join, else nothing."""
    if after == "[" and (not before or before in _DEF_PREFIX_CHARS + "\r\n"):
        return "\\"
    return " " if _joins(before, after) else ""


def _joins(before: str, after: str) -> bool:
    """Whether the characters on either side of removed text would join into markdown neither side had: a link,
    an autolink or URL, or a longer backtick or tilde run or an escape."""
    if not before or not after or before.isspace() or after.isspace():
        return False
    return (
        (before == "]" and after in "([")
        or (before == after and before in "`~")
        or before == "\\"
        or after == ">"
        or ((before.isalnum() or before in ".:/<") and (after.isalnum() or after in ":/("))
        or (before in "wW" and after == ".")
    )


def _shows_text(text: str, source: WebSource) -> bool:
    """Whether a link's text stays before its citation: not when only the domain the citation shows."""
    return text.lower().removeprefix("www.") not in ("", source.label)


def _ends_clause(char: str) -> bool:
    return char in _MARKDOWN_AFTER or (category(char)[0] == "P" and char not in _NOT_AFTER)


def _url_citation_titles(items: list[object]) -> dict[str, str]:
    titles: dict[str, str] = {}
    for item in items:
        if isinstance(item, OpenAIResponseMessage) and isinstance(item.content, list):
            for part in item.content:
                for annotation in getattr(part, "annotations", None) or []:
                    if isinstance(annotation, OpenAIResponseAnnotationCitation):
                        titles.setdefault(annotation.url, annotation.title)
    return titles


class CitationRewriter:
    """Rewrites one streamed answer. Web markers stay text inside backtick code spans and fences; file markers and
    model links do not.

    files maps the file ids file_search returned in this response to their filenames, best first. sources is
    None when web citations are off.
    """

    def __init__(self, files: Mapping[str, str], sources: CitationRegistry | None = None) -> None:
        self._files = files
        self._sources = sources
        self.annotations: list[Annotation] = []
        self._out: list[str] = []
        self._out_len = 0
        # Raw text not yet rewritten starts at _start in _buf, after one character of context. _offset is where
        # _buf starts in the raw answer.
        self._buf = ""
        self._start = 0
        self._offset = 0
        # The length of the backtick run that opened the code we are in (3 for any fence), else 0.
        self._code = 0
        # Where the last [N] left as text ends, so "[9][1]" and "x[1][2]" stay text whole.
        self._text_end = -1
        # Whether the output since the last newline is only whitespace, its last two characters, and where the
        # last inserted link ends in it.
        self._line_start = True
        self._tail = ""
        self._link_end = -1
        self._last_visible = ""
        self._links = 0
        # Where text was removed in the output, so _emit keeps what was on either side of it apart.
        self._removed = -1
        self._token, self._hold = (_TOKEN, _HOLD) if sources is None else (_TOKEN_LINKS, _HOLD_OR_TOKEN)
        self._code_token = _CODE if sources is None else _CODE_LINKS

    @property
    def text(self) -> str:
        return "".join(self._out)

    def feed(self, delta: str) -> tuple[str, int]:
        """Return the text that became final, and the index in annotations of the first one it completed."""
        self._buf += delta
        hold = self._hold.search(self._buf, self._start)
        while hold and self._sources is not None and hold["held"] is None:
            hold = self._hold.search(self._buf, hold.end())
        return self._rewrite(hold.start() if hold else len(self._buf))

    def finish(self) -> tuple[str, int]:
        """Like feed() for the held tail. If nothing was cited, the best file file_search returned is."""
        step = self._rewrite(len(self._buf))
        if not self.annotations and self._files:
            file_id, filename = next(iter(self._files.items()))
            self.annotations.append(
                OpenAIResponseAnnotationFileCitation(file_id=file_id, filename=filename, index=self._out_len)
            )
        return step

    def _rewrite(self, end: int) -> tuple[str, int]:
        first_out, first_annotation = len(self._out), len(self.annotations)
        buf, i = self._buf, self._start
        stop = end if self._sources is None else min(end + _LOOKAHEAD, len(buf))
        while i < end:
            match = (self._code_token[self._code] if self._code else self._token).search(buf, i, stop)
            if match is None or match.start() >= end:
                self._emit(buf[i:end])
                break
            self._emit(buf[i : match.start()])
            if match["pipe"] or match["bracket"] or match["round"]:
                self._file(match)
            elif self._code and (self._sources is None or match["ticks"]):
                self._code = 0
                self._emit(match[0])
            elif not self._code and match["numbers"]:
                self._web(match)
            elif not self._code and match["ticks"]:
                self._code = min(len(match["ticks"]), 3)
                self._emit(match[0])
            elif match["split"]:
                self._emit(" (")
            else:
                self._model_link(match)
            i = match.end()
        end = max(end, i)
        keep = max(end - 1, 0)
        self._buf, self._start, self._offset = buf[keep:], end - keep, self._offset + keep
        return "".join(self._out[first_out:]), first_annotation

    def _cites(self, match: re.Match[str]) -> bool | None:
        """Whether a web marker reads as a citation, not a list, interval, index or numbered line. None when it
        does and sits alone in parentheses, as in "([1])", which then wrap its links."""
        before = self._buf[match.start() - 1 : match.start()]
        after = self._buf[match.end() : match.end() + 2]  # fewer only at the end of the answer, see _HOLD
        if self._line_start or (before.isascii() and before.isalnum()):
            return False
        if before == "]" and self._offset + match.start() == self._text_end:
            return False
        if before == "(" and self._tail[:1].isspace() and after[:1] == ")":
            return None
        if before in _NOT_BEFORE and not (before == "," and self._out_len - 1 == self._link_end):
            return False
        if self._last_visible in _NOT_AFTER_VALUE:
            return False
        if "," in match["numbers"] and not (self._tail[1:] == " " and self._tail[:1].isalnum()):
            return False
        # A colon ending the line introduces a list, as in "include [4]:"; elsewhere it makes a label.
        if not after or after[0] in "\r\n" or _ends_clause(after[0]) or after in (":\n", ":\r"):
            return True
        if after[0] not in " \t" or after[1:] == "=":
            return False
        return "," not in match["numbers"] or after[1:] in ("", "[", "\r", "\n")

    def _web(self, match: re.Match[str]) -> None:
        numbers = [int(n) for n in match["numbers"].split(",")]
        sources = [s for n in numbers if self._sources and (s := self._sources.cited(n))]
        cites = self._cites(match)
        if cites is False or len(sources) < len(numbers) or self._links + len(sources) > _MAX_LINKS:
            self._text_end = self._offset + match.end()
            self._emit(match[0])
            return
        for k, source in enumerate(sources):
            if cites is None:
                if k:
                    self._emit(", ")
            elif k or (self._out and not self._out[-1][-1].isspace()):
                self._emit(" ")
            self._cite(source, f"[{source.label}]({source.target})" if cites is None else None)

    def _cite(self, source: WebSource, link: str | None = None) -> None:
        link = link or f"([{source.label}]({source.target}))"
        self._emit(link)
        self.annotations.append(
            OpenAIResponseAnnotationCitation(
                start_index=self._out_len - len(link),
                end_index=self._out_len,
                url=source.url,
                title=source.title,
            )
        )
        self._link_end = self._out_len
        self._links += 1

    def _model_link(self, match: re.Match[str]) -> None:
        """A link the model wrote becomes a citation if its URL is a listed source, else its text alone. Text
        that is only a URL or the source's domain is dropped."""
        assert self._sources is not None  # links are only tokens when web citations are on
        source, text, trailing = _link_parts(match, self._sources)
        self._emit(match["def_prefix"] or "")
        if source is not None and self._links < _MAX_LINKS:
            self._emit(match["space"] or "")
            if _shows_text(text, source):
                self._emit(text)
            if self._out and not self._out[-1][-1].isspace():
                self._emit(" ")
            self._cite(source)
            self._emit(trailing)
            return
        kept = f"({text})" if text and match["lparen"] else text
        self._removed = self._out_len  # also before a bare URL's trailing punctuation
        self._emit(f"{match['space'] or ''}{kept}" if kept else "")
        self._emit(trailing)
        self._removed = self._out_len

    def _file(self, match: re.Match[str]) -> None:
        file_id = match["pipe"] or match["bracket"] or match["round"]
        filename = self._files.get(file_id)
        if filename is None:
            self._emit(match[0])
            return
        self.annotations.append(
            OpenAIResponseAnnotationFileCitation(file_id=file_id, filename=filename, index=self._out_len)
        )
        if self._sources is not None:
            self._removed = self._out_len

    def _emit(self, text: str) -> None:
        if text:
            if self._removed == self._out_len:
                self._removed = -1
                if separator := _separator(self._tail[-1:], text[0]):
                    self._emit(separator)
            self._out.append(text)
            self._out_len += len(text)
            self._tail = (self._tail + text)[-2:]
            if visible := text.rstrip():
                self._last_visible = visible[-1]
            line = text.rsplit("\n", 1)
            self._line_start = (len(line) == 2 or self._line_start) and (not line[-1] or line[-1].isspace())
