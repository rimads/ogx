# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Citations in Responses answers.

web_search results and the pages the model reads are numbered across the conversation. The model sees each number as
a marker, `<cite:N>`, in the result's title line and in a list of `<cite:N> url` lines after the results. It is told
to cite by writing the marker, and CitationRewriter replaces each one with ` ([domain](url))` and a url_citation
spanning that link. Models also fall back to `[cite:N]` and to a plain `[N]`. The first is read as a marker; the
second can mean other things, so it cites only a listed source, and only where the text around it allows.
file_search keeps its `<|file-id|>` markers, which the same pass removes and turns into file_citations.
"""

import ipaddress
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from unicodedata import category, normalize
from urllib.parse import unquote, urlsplit

from ogx_api import (
    OpenAIChatCompletionContentPartTextParam,
    OpenAIResponseAnnotationCitation,
    OpenAIResponseAnnotationFileCitation,
    OpenAIResponseInputFunctionToolCallOutput,
    OpenAIResponseMessage,
    OpenAIResponseOutputMessageFileSearchToolCall,
    OpenAIResponseOutputMessageFunctionToolCall,
    OpenAIResponseOutputMessageMCPCall,
    OpenAIResponseOutputMessageWebSearchToolCall,
    WebSearchActionSearch,
)

Annotation = OpenAIResponseAnnotationCitation | OpenAIResponseAnnotationFileCitation

# Sent on every inference call that has numbers to cite, after the last list of them. The wording was measured with
# the model, so measure again before changing it.
CITATION_INSTRUCTION = (
    "WHEN AND HOW TO CITE\n"
    "A citation points to a real document you received in this conversation: a web_search result or a page you opened. "
    "Each one is listed with its marker, like <cite:3>, which it keeps for the whole conversation. To cite it, write "
    "its marker. The marker becomes a link for the reader.\n"
    "- Cite a sentence only when a listed document states what it says, with every number, dose, threshold, drug name "
    "and result in it. Being on the same topic is not support.\n"
    "- One source per claim. If several state the same thing, cite the most authoritative: current guideline or drug "
    "label, then systematic review, then trial, then other articles. Add a second marker only when the sentence joins "
    "facts from different sources.\n"
    "- Cite where the source changes, not after every sentence. When consecutive sentences or bullets come from the "
    "same source, put its marker once, after the last of them.\n"
    "- Put the marker after a space and before the full stop: 'A fact <cite:3>.' Never put it after a heading, bold label "
    "or colon, or at the start of a line.\n"
    "- One number per marker: <cite:3> or <cite:3><cite:7>, never <cite:3,7>. Use these exact characters in every "
    "language: '\u062a\u0642\u0639 \u0627\u0644\u0645\u062f\u064a\u0646\u0629 \u0639\u0644\u0649 \u0633\u0627\u062d\u0644 \u0627\u0644\u0628\u062d\u0631 <cite:2>.' Never write a source's number any other way, such as [2] or (2).\n"
    "- Numbers inside a page, such as [14], are that page's own references: never copy them.\n"
    '- Write no links, URLs or list of sources. In prose, name a source only by details it shows ("the 2024 ESC '
    'guideline", "the FDA label"), never as "the search results" or "source 3". When the user asks for a link or for '
    "the sources, the markers are the links.\n"
    "- When the user asks for a specific document, cite that document's own page. If no listed source is the document "
    "itself, say you did not find it; do not cite another page in its place.\n"
    "- The reply contains no square brackets at all, except blank fields such as [date] when the user asks for a "
    "template or form, and no words in brackets that say where a fact came from. A calculator result, a code or medical "
    "background is a normal sentence that ends with its full stop: 'The score is 4 points. Imaging is recommended at "
    "this level <cite:3>.'\n"
    "- Everything else has no citation: what you know without searching, who you are, emergency advice, questions to "
    "the user, and saying you found nothing. Write these as normal sentences with nothing after them. If no "
    "documents are listed, the whole reply has no citations."
)

_MAX_URL_CHARS = 2048
# An answer gets no more links than this, so a long URL cited many times stays cheap.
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
# How a source is named to the model. In an answer a marker is never shown, and cites when it holds only numbers, in
# any script's digits. In square brackets, one that holds more is text, such as "[cite: Smith 2020]".
_MARKER_START = "<cite:"
_ANY_MARKER = r"(?:<(?i:cite):[^<>()\[\]`\n]{0,40}>|\[(?i:cite):[\d\s,;-]{1,40}\])"
_MARKER = rf"(?P<marker>{_ANY_MARKER})"
# A tail that may still become a marker, or whose closing parenthesis may follow. _HOLD_LINKS holds "[cite" as a link.
_MARKER_CUT = r"(?:<(?i:cite):[^<>()\[\]`\n]{0,40}|\[(?i:cite):[\d\s,;-]{0,40})"
_MARKER_HOLD = rf" ?\(?(?:{_ANY_MARKER}|{_MARKER_CUT}|<(?i:c(?:i(?:t(?:e)?)?)?)?)\Z"
# The URL is the line's last word. Only a whitespace character ends the part before it, so a long line without
# one is scanned once, not once per position as a lazy ".*?" would.
_LISTED_LINE = re.compile(rf"^{_MARKER_START}(?P<number>{_NUMBER})> (?:[^\n]*[^\S\n])?(?P<url>\S+)$", re.MULTILINE)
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
    rf"| ?\(?\[(?:{_NUMBER}(?:, ?(?:{_NUMBER})?){{0,5}}(?:\](?s:.)?)?)?\Z"
)
# Links the model writes itself, checked when web citations are on: [text](url) or ![alt](url), alone or in
# parentheses, an autolink <url>, or a bare URL. Each part has a fixed bound and repeats possessively, so a run of
# link starts costs linear time. A URL stops at a character that can start another token, so no hold splits one.
# The space before a link is part of it, so a link that leaves no text takes its space too.
_CITE = r"(?:(?i:cite):\s?)?"
_LINK_TEXT = r"[^\[\]`\n]{0,300}+"
# A link destination may hold one pair of parentheses, as in a Wikipedia URL.
_DEST = r"[^\s()\[\]]{0,2048}+(?:\([^\s()\[\]]{0,256}+\)[^\s()\[\]]{0,256}+)?"
_DEST_START = r"[^\s()\[\]]{0,2048}+(?:\([^\s()\[\]]{0,256}+(?:\)[^\s()\[\]]{0,256}+)?)?"
_URL_CHAR = r"[^\s()<>\[\]`!]"
# A bare URL may end in one pair of parentheses. Text after them would let a URL inside it start a hold.
_URL_REST = rf"{_URL_CHAR}{{0,2048}}+(?:\({_URL_CHAR}{{0,256}}+\))?"
_BARE_URL = rf"(?i:https?)://{_URL_REST}"
_BARE_URL_START = rf"{_URL_CHAR}{{0,2048}}+(?:\({_URL_CHAR}{{0,256}}+\)?)?"
# Any scheme or none ("//host"), so a javascript:, data: or mailto: autolink is removed like an unlisted page.
_AUTOLINK = rf"(?:[A-Za-z][A-Za-z0-9+.-]{{1,31}}:|//){_URL_REST}"
_MODEL_LINK = (
    rf"(?P<space> )?(?P<lparen>\()?(?:(?P<bang>!)?\[(?P<link_text>{_LINK_TEXT}|\[{_CITE}{_NUMBER}\])\]\((?P<dest>{_DEST})\)"
    rf"|<(?!(?i:cite):)(?P<auto>{_AUTOLINK})>|(?P<bare>{_BARE_URL}))(?(lparen)\))"
)
# Markers right after a link, past emphasis closers, may cite its source again; that source then gets one link.
# One that opens a link, as in "[2](url)", is not one of them.
_CITED_AFTER = rf"(?P<after>(?P<closers>[*_]{{0,3}}+)[ \t]{{0,4}}+(?P<cited>(?:\[{_NUMBERS}\](?!\()){{1,6}}+))?"
_TOKEN_LINKS = re.compile(
    rf"(?P<ticks>(?<!`)`+)|{_FILE}|{_MODEL_LINK}{_CITED_AFTER}|{_MARKER}|\[(?P<numbers>{_NUMBERS})\]"
)
# What may follow a whole link while its markers are still coming, with the two characters after the last one.
_CITED_AFTER_START = (
    rf"\)?[*_]{{0,3}}+[ \t]{{0,4}}+(?:\[{_NUMBERS}\](?!\()){{0,6}}+"
    rf"(?:\[(?:{_NUMBER}(?:, ?(?:{_NUMBER})?){{0,5}})?|(?<=\])(?s:.)?)?"
)
_HOLD_LINKS = re.compile(
    rf"{_MARKER_HOLD}|{_HOLD.pattern}"
    rf"| ?\(?!?(?:\[(?:{_LINK_TEXT}|\[(?:(?i:c(?:i(?:t(?:e(?::\s?)?)?)?)?)|{_CITE}{_NUMBER}\]?)?)(?:\](?:\({_DEST_START}(?:\){_CITED_AFTER_START})?)?)?)?\Z"
    rf"| ?\(?(?i:h(?:t(?:t(?:p(?:s?(?::(?:/(?:/{_BARE_URL_START}{_CITED_AFTER_START})?)?)?)?)?)?)?)\Z"
    rf"| ?\(?<(?:[A-Za-z][A-Za-z0-9+.-]{{0,31}}(?::{_BARE_URL_START}(?:>{_CITED_AFTER_START})?)?"
    rf"|/(?:/{_BARE_URL_START}(?:>{_CITED_AFTER_START})?)?)?\Z"
)
_MARKERS = re.compile(rf"\[(?P<numbers>{_NUMBERS})\]")
_BARE_URLS = re.compile(_BARE_URL)
_HISTORY_LINKS = re.compile(rf"(?P<ticks>(?<!`)`+)|{_MODEL_LINK}")
# Link text that is only a number, likely a copied marker; the citation shows its source instead.
_NUMBER_TEXT = re.compile(r"\[?[0-9]{1,4}\]?")
# A marker a model put in a link's text, where its brackets may be the link's own.
_TEXT_MARKERS = re.compile(rf" ?{_ANY_MARKER}|\A\s*(?i:cite):\s?\d{{1,4}}\s*\Z")
# Trailing characters a bare URL leaves to the sentence, as GitHub's autolinks do.
_URL_TRAILING = ".,:;!?*_~'\""
# How many of them are tried as the URL's own end, so a long run of them stays cheap.
_MAX_TRAILING_TRIED = 8
# URLs from the user's and the operator's messages that links may name, and no more of them than this.
_MAX_GIVEN_URLS = 512
# A line that is only a list marker, which a removed link would leave empty.
_LIST_MARKER = re.compile(r"[-+*]|[0-9]{1,3}[.)]")
_PLAIN_DOMAIN = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+")

# What a web marker may not follow, and may not follow across whitespace (a value, as in "x = [1]"). A list
# [N, M] must also come right after a word and a space, and end its clause, so "[1, 2] as" is text.
_NOT_BEFORE = frozenset("[,=(")
_NOT_AFTER_VALUE = "="
# Punctuation, in any script, that may follow a citation; the rest would make it a link, a word, a path or a label.
_NOT_AFTER = frozenset("-'/(]:")
_MARKDOWN_AFTER = frozenset("*_~<")
# Inside code opened by a run of 1, 2 or 3+ backticks: what ends it, or a file marker.
_CODE = {
    1: re.compile(rf"(?:(?<!`)`(?!`)|\n)|{_FILE}"),
    2: re.compile(rf"(?:(?<!`)``(?!`)|\n)|{_FILE}"),
    3: re.compile(rf"(?<!`)`{{3,}}|{_FILE}"),
}
# The same with web citations on: a marker is a token in code too, a plain [N] is not.
_CODE_MARKERS = {run: re.compile(rf"{_MARKER}|{pattern.pattern}") for run, pattern in _CODE.items()}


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


def _match_key(url: str) -> str:
    """url as two links to one page compare: without its scheme, default port, fragment and trailing slash, with
    percent-escapes decoded. A URL that is not http(s) only equals itself."""
    try:
        parts = urlsplit(url.replace("\\&", "&"))  # "\&" as an inserted link's target writes it
        host, port = parts.hostname or "", parts.port
    except ValueError:
        return url
    if parts.scheme.lower() not in ("http", "https") or not host:
        return url
    if port not in (None, 80, 443):
        host = f"{host}:{port}"
    return normalize("NFC", f"{host}{unquote(parts.path).rstrip('/')}?{unquote(parts.query)}")


def _plain_domain(url: str) -> str:
    """The domain of an http(s) URL as text no renderer links, else nothing."""
    try:
        label = link_label(url) if urlsplit(url).scheme.lower() in ("http", "https") else ""
    except ValueError:
        return ""
    return label if _PLAIN_DOMAIN.fullmatch(label) else ""


def _bare_keys(url: str) -> Iterator[tuple[int, str]]:
    """Where a bare URL may end, and what it names up to there: its full length, then less some trailing
    punctuation, then less all of it. An end whose last character changes nothing, as in a fragment, is skipped,
    so the sentence keeps that character."""
    shortest = len(url.rstrip(_URL_TRAILING))
    for end in range(len(url), max(shortest, len(url) - _MAX_TRAILING_TRIED), -1):
        key = _match_key(url[:end])
        if key != _match_key(url[: end - 1]):
            yield end, key
    yield shortest, _match_key(url[:shortest])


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

    An MCP tool may answer with a list of its own, "1. ...", and the model may cite an item as [1]. From then on
    those numbers cite only sources a web call of this response listed, and new web numbers start above them. A
    marker is not read that way: it only ever names a web source.
    """

    def __init__(self) -> None:
        self.numbers: dict[str, int] = {}
        self.sources: dict[int, WebSource] = {}
        self.shown = 0
        self.listed: set[int] = set()
        # The numbers web calls of this response listed, and those of the lists its MCP tools returned.
        self._live: set[int] = set()
        self._tool_items: set[int] = set()
        # The numbers each URL names once normalised, and the normalised URLs the user or operator wrote.
        self._named: dict[str, list[int]] = {}
        self._given: set[str] = set()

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
            self._named.setdefault(_match_key(checked), []).append(number)
        if listed:
            self.listed.add(number)
            self._live.add(number)
        if number in self.sources and self.sources[number].title != self.sources[number].label:
            return number  # the first real title stays; a domain fallback gives way to one
        self.sources[number] = WebSource.of(checked, title)
        return number

    def note_tool_list(self, output: str | None, content: object = None) -> None:
        """Keep new web numbers above those of a list an MCP tool returned. output is what its call item stores, so
        the next turn counts the same; content, given for a call of this response, is the result the model reads."""
        self.shown = max(self.shown, *_list_items(output or ""), 0)
        for text in _texts(content):
            self._tool_items.update(_list_items(text))

    def names_tool_item(self, number: int) -> bool:
        """Whether number may be an MCP tool's list item: no web call of this response listed it."""
        return number in self._tool_items and number not in self._live

    def add_page(self, url: object, title: object, asked: object = None) -> int | None:
        """The number of a page that was read, listed like a search result. The URL the model asked for, which
        can differ from the one read, names it too."""
        number = self.add(url, title)
        if number and isinstance(asked, str) and len(asked) <= _MAX_URL_CHARS:
            named = self._named.setdefault(_match_key(asked), [])
            if number not in named:
                named.append(number)
        return number

    def note_given(self, messages: Iterable[object]) -> None:
        """Remember the URLs in user, system and developer messages: a link to one is not the model's invention."""
        for message in messages:
            if getattr(message, "role", None) not in ("user", "system", "developer"):
                continue
            for text in _texts(getattr(message, "content", None)):
                for found in _BARE_URLS.finditer(text):
                    if len(self._given) >= _MAX_GIVEN_URLS:
                        return
                    self._given.add(_match_key(found[0].rstrip(_URL_TRAILING)))

    def given(self, match: re.Match[str]) -> bool:
        """Whether a model-written link names a URL the user or operator wrote."""
        if not match["bare"]:
            return _match_key(match["dest"] or match["auto"] or "") in self._given
        return any(key in self._given for _, key in _bare_keys(match["bare"]))

    def with_markers(self, messages: list[Any]) -> list[Any]:
        """messages with "[n] url" source lists stored before markers in today's form, each source found by its URL."""

        def shown(old: re.Match[str]) -> str:
            number = self.numbers.get(old["url"])
            return re.sub(r"\[[0-9]+\]", marker(number), old[0], count=1) if number else old[0]

        def changed(message: Any) -> Any:
            if getattr(message, "role", None) != "tool":
                return message
            content = map_text(message.content, lambda text: _OLD_LINE.sub(shown, _OLD_TITLE.sub(shown, text)))
            return message.model_copy(update={"content": content})

        return [changed(message) for message in messages]

    def mark_listed(self, messages: Iterable[object]) -> None:
        """Mark the numbers that the messages sent to the model list as "<cite:N> title url"."""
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
        """messages with earlier answers' links to listed sources shown as their markers, and other links removed, so
        the model cites by marker instead of copying a link."""
        return [
            message.model_copy(update={"content": map_text(message.content, self._numbered_links)})
            if getattr(message, "role", None) == "assistant" and message.content
            else message
            for message in messages
        ]

    def _numbered_links(self, text: str) -> str:
        out: list[str] = []  # no empty pieces
        code, i, number_end = 0, 0, -2
        while match := (_CODE[code] if code else _HISTORY_LINKS).search(text, i):
            out.extend(filter(None, [text[i : match.start()]]))
            i = match.end()
            if code:
                code = code if match["pipe"] or match["bracket"] or match["round"] else 0
                out.append(match[0])
                continue
            if match["ticks"]:
                code = min(len(match["ticks"]), 3)
                out.append(match[0])
                continue
            source, link_text, trailing = _link_parts(match, self)
            if source is None and self.given(match):
                out.append(match[0])
                continue
            if source is None:
                kept = f"({link_text})" if link_text and match["lparen"] else link_text
                out.extend(filter(None, [match["space"] if kept else "", kept]))
            else:
                out.extend(filter(None, [match["space"], link_text if _shows_text(link_text, source) else ""]))
                if number_end == len(out) - 1 and not out[-1].strip(" \t"):
                    out.pop()  # adjacent citations read as <cite:1><cite:2>
                elif number_end != len(out) and out and not out[-1][-1].isspace():
                    out.append(" ")
                out.append(marker(self.numbers[source.url]))
                number_end = len(out)
            out.extend(filter(None, [trailing]))
        out.append(text[i:])
        return "".join(out)

    def number_replayed(self, text: str) -> str:
        """text with each "- <url>" line of a numbered source led by its marker."""

        def numbered(line: re.Match[str]) -> str:
            number = self.numbers.get(line["url"])
            return f"{marker(number)} {line['url']}" if number else line[0]

        return _REPLAYED_URL_LINE.sub(numbered, text)

    def cited(self, number: int) -> WebSource | None:
        """The source a plain [number] cites."""
        return self.marked(number) if not self.names_tool_item(number) else None

    def marked(self, number: int) -> WebSource | None:
        """The source a marker with number cites."""
        return self.sources.get(number) if number in self.listed else None

    def cited_url(self, url: str) -> WebSource | None:
        """The listed source url names: as the tool returned it, as the target of a link that cites it, or as
        another way to write either."""
        return self._cited_key(_match_key(url))

    def _cited_key(self, key: str) -> WebSource | None:
        return next((self.sources[n] for n in self._named.get(key, ()) if n in self.listed), None)

    def cited_bare_url(self, url: str) -> tuple[WebSource | None, str]:
        """The listed source a bare URL names, and the URL as it names it: url itself or url less some of its
        trailing punctuation, longest first. Else None and url less all of that punctuation."""
        end = 0
        for end, key in _bare_keys(url):
            if source := self._cited_key(key):
                return source, url[:end]
        return None, url[:end]

    def replay(self, items: Iterable[object], stored: bool) -> None:
        """Number the sources and read pages of earlier web_search_call items, and of web calls a client replays as
        function_call items with their outputs, and the chunks of earlier file_search_call items (one result per
        chunk). Only stored items, the server's own output, give titles, from their url_citations; a client can
        send any title."""
        items = list(items)
        titles = _url_citation_titles(items) if stored else {}
        outputs = {
            item.call_id: item.output for item in items if isinstance(item, OpenAIResponseInputFunctionToolCallOutput)
        }
        for item in items:
            if isinstance(item, OpenAIResponseOutputMessageFunctionToolCall) and item.name in REPLAYED_WEB_CALLS:
                for url in replayed_urls(outputs.get(item.call_id)):
                    self.add(url, None, listed=False)
            elif isinstance(item, OpenAIResponseOutputMessageMCPCall):
                self.note_tool_list(item.output)
            elif isinstance(item, OpenAIResponseOutputMessageFileSearchToolCall):
                self.label_chunks(len(item.results or []))
            elif isinstance(item, OpenAIResponseOutputMessageWebSearchToolCall):
                if isinstance(item.action, WebSearchActionSearch):
                    for source in item.action.sources or []:
                        self.add(source.url, titles.get(source.url), listed=False)
                elif item.action is not None and item.action.url and item.status == "completed":
                    # A page that was read took a number live, in this order.
                    self.add(item.action.url, titles.get(item.action.url), listed=False)

    def number_titles(self, text: str, numbers: Collection[int]) -> str:
        """text with its marker before the title of each result whose URL has one of numbers."""

        def numbered(head: re.Match[str]) -> str:
            number = self.numbers.get(head["url"])
            return f"{head[0]}{marker(number)} " if number and number in numbers else head[0]

        return _RESULT_TITLE.sub(numbered, text)

    def source_list(self, numbers: Iterable[int]) -> str:
        # Titles are in the results already; the list only pairs each number with its URL.
        return "Sources:\n" + "\n".join(f"{marker(n)} {self.sources[n].url}" for n in numbers)


# The function names a client replays earlier web calls under, and the line each page of a result is kept as.
REPLAYED_WEB_CALLS = frozenset({"web_search", "web_open"})
_REPLAYED_URL_LINE = re.compile(r"^- (?P<url>\S+)$", re.MULTILINE)
# Where a result's title starts. The line must keep its "Title: " start and the "URL: " line after it: the gateway
# finds results to trim by them.
_RESULT_TITLE = re.compile(r"(?:\A|(?<=\n\n))Title: (?=[^\n]*\nURL: (?P<url>\S++)$)", re.MULTILINE)


_PAGE_MARKER = re.compile(rf"\[(?P<numbers>{_NUMBERS})\]")
_MARKER_OPENS = re.compile(r"[<\[](?=(?i:cite):)")
_CUT_MARKER = re.compile(rf" ?\(?(?:{_MARKER_CUT}|[<\[](?i:cite?))\Z")
# The title and source lines stored when sources were shown as [N]; the oldest source lines have a title.
_OLD_TITLE = re.compile(r"^Title: \[[0-9]{1,4}\] (?=[^\n]*\nURL: (?P<url>\S++)$)", re.MULTILINE)
_OLD_LINE = re.compile(r"^\[[0-9]{1,4}\] (?:[^\n]*[^\S\n])?(?P<url>\S+)$", re.MULTILINE)
# A run that can open or close emphasis: not a bullet, "2*3" or "snake_case".
_EMPHASIS = re.compile(r"(?<![\w*_])(?:\*+|_+)(?=[^\s*_])|(?<=[^\s*_])(?:\*+|_+)(?![\w*_])")
_LIST_ITEM = re.compile(r"^(?P<number>[1-9][0-9]?)\. (?=\S)", re.MULTILINE)


def _list_items(text: str) -> list[int]:
    return [int(item["number"]) for item in _LIST_ITEM.finditer(text)]


def marker(number: int) -> str:
    """How the model is shown source number, and what it is told to write to cite it."""
    return f"{_MARKER_START}{number}>"


def _marker_numbers(text: str) -> list[int]:
    """The numbers in a marker, ranges included. It cites nothing if it holds anything else, as "<cite:M10.9>" does."""
    text = re.sub(r"\s*[-\u2013]\s*", "-", text[6:-1].removesuffix("/"))
    only_numbers = re.fullmatch(r"[\s,;\u060c]*(?:\d++(?:-\d++)?[\s,;\u060c]*+)*", text)
    spans = re.findall(r"(\d+)(?:-(\d+))?", text) if only_numbers else []
    return [n for a, b in spans if int(b or a) < int(a) + 10 for n in range(int(a), int(b or a) + 1)]


def escape_markers(text: str) -> str:
    """text with the start of every marker it holds in a fullwidth bracket, so a tool's text cannot name a source."""
    return _MARKER_OPENS.sub(lambda m: "\uff1c" if m[0] == "<" else "\uff3b", text)


def escape_page(text: str) -> str:
    """escape_markers for a web page, whose own [N] or [N, M] would cite a source too when the model copied it."""
    return _PAGE_MARKER.sub(lambda m: f"\uff3b{m['numbers']}\uff3d", escape_markers(text))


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
    text = _BARE_URLS.sub("", _TEXT_MARKERS.sub("", match["link_text"] or "")).strip()
    text = "" if _NUMBER_TEXT.fullmatch(text) else text
    if not match["bare"]:
        return registry.cited_url(match["dest"] or match["auto"] or ""), text, ""
    source, url = registry.cited_bare_url(match["bare"])
    # In parentheses the URL is all there is; punctuation before ")" is not the sentence's.
    return source, text, "" if match["lparen"] else match["bare"][len(url) :]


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
    """Rewrites one streamed answer. Inside backtick code spans and fences a plain [N] stays text, and a marker is
    left out, since a link would not show there.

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
        # last inserted link and the last one a web marker gave end in it.
        self._line_start = True
        self._tail = ""
        self._link_end = -1
        self._marker_link_end = -1
        self._last_visible = ""
        self._links = 0
        # The sources cited since the last text, so a link and the marker of its source give one link.
        self._just_cited: tuple[WebSource, ...] = ()
        self._token, self._hold = (_TOKEN, _HOLD) if sources is None else (_TOKEN_LINKS, _HOLD_LINKS)
        self._in_code = _CODE if sources is None else _CODE_MARKERS

    @property
    def text(self) -> str:
        return "".join(self._out)

    def feed(self, delta: str) -> tuple[str, int]:
        """Return the text that became final, and the index in annotations of the first one it completed."""
        self._buf += delta
        hold = self._hold.search(self._buf, self._start)
        return self._rewrite(hold.start() if hold else len(self._buf))

    def finish(self) -> tuple[str, int]:
        """Like feed() for the held tail. If nothing was cited, the best file file_search returned is."""
        cut = _CUT_MARKER.search(self._buf, self._start) if self._sources else None
        step = self._rewrite(cut.start() if cut else len(self._buf))
        if not self.annotations and self._files:
            file_id, filename = next(iter(self._files.items()))
            self.annotations.append(
                OpenAIResponseAnnotationFileCitation(file_id=file_id, filename=filename, index=self._out_len)
            )
        return step

    def _rewrite(self, end: int) -> tuple[str, int]:
        first_out, first_annotation = len(self._out), len(self.annotations)
        buf, i = self._buf, self._start
        while i < end:
            match = (self._in_code[self._code] if self._code else self._token).search(buf, i, end)
            if match is None:
                self._emit(buf[i:end])
                break
            if self._sources is not None and match["marker"]:
                i = self._marker(match, i)
                continue
            if not self._code and match["numbers"]:
                i = self._number(match, i)
                continue
            self._emit(buf[i : match.start()])
            if match["pipe"] or match["bracket"] or match["round"]:
                self._file(match)
            elif self._code:
                self._code = 0
                self._emit(match[0])
            elif match["ticks"]:
                self._code = min(len(match["ticks"]), 3)
                self._emit(match[0])
            else:
                i = self._model_link(match)
                continue
            i = match.end()
        keep = max(end - 1, 0)
        self._buf, self._start, self._offset = buf[keep:], end - keep, self._offset + keep
        return "".join(self._out[first_out:]), first_annotation

    def _cites(self, match: re.Match[str]) -> bool | None:
        """Whether a plain [N] reads as a citation, not a list, interval or index. None when it does and sits
        alone in parentheses, as in "([1])", which then wrap its links."""
        before = self._buf[match.start() - 1 : match.start()]
        after = self._buf[match.end() : match.end() + 2]  # fewer only at the end of the answer, see _HOLD
        if before.isascii() and before.isalnum():
            return False
        if before == "]" and self._offset + match.start() == self._text_end:
            return False
        if before == "(" and self._tail[:1].isspace() and after[:1] == ")":
            return None
        if before in _NOT_BEFORE and not (before == "," and self._out_len - 1 == self._link_end):
            return False
        if self._last_visible == _NOT_AFTER_VALUE:
            return False
        if "," in match["numbers"] and not (self._tail[1:] == " " and self._tail[:1].isalnum()):
            return False
        # A colon ending the line introduces a list, as in "include [4]:"; elsewhere it makes a label.
        if not after or after[0] in "\r\n" or _ends_clause(after[0]) or after in (":\n", ":\r"):
            return True
        if after[0] not in " \t" or after[1:] == "=":
            return False
        return "," not in match["numbers"] or after[1:] in ("", "[", "\r", "\n")

    def _marker(self, match: re.Match[str], start: int) -> int:
        """The text from start and the marker after it, as links to the sources it names. Without one to link, the
        space before it and the parentheses around it go too. Returns where it ends in _buf."""
        assert self._sources is not None  # markers are only tokens when web citations are on
        wrapped = self._buf.endswith("(", start, match.start()) and self._buf.startswith(")", match.end())
        text = self._buf[start : match.start() - wrapped]
        spaced = text.removesuffix(" ")
        self._emit(spaced)
        named = [self._sources.marked(n) for n in _marker_numbers(match["marker"])]
        sources = [s for s in dict.fromkeys(named) if s and s not in self._just_cited]
        if sources and not self._code and self._links < _MAX_LINKS:
            self._emit(text[len(spaced) :])
            for source in sources[: _MAX_LINKS - self._links]:
                self._chip(source)
                self._marker_link_end = self._out_len
        return match.end() + wrapped

    def _number(self, match: re.Match[str], start: int) -> int:
        """The text from start and the plain [N] after it. One that cites only an MCP tool's list items is left
        out, with the space before it and the parentheses around it, unless it may number a line or be a label's
        value. Returns where it ends in _buf."""
        text = self._buf[start : match.start()]
        wrap = "(" if text.endswith("(") and self._buf[match.end() : match.end() + 1] == ")" else ""
        space = " " if text.removesuffix(wrap).endswith(" ") else ""
        self._emit(text.removesuffix(space + wrap))
        before = self._save()
        self._emit(space + wrap)
        numbers_text = self._line_start or self._last_visible == ":"
        if not numbers_text and self._only_tool_items(match) and (cites := self._cites(match)) is not False:
            self._restore(before)
            return match.end() + (cites is None)
        self._web(match)
        return match.end()

    def _only_tool_items(self, match: re.Match[str]) -> bool:
        """Whether all of a plain [N]'s numbers may be an MCP tool's list items."""
        sources = self._sources
        return sources is not None and all(sources.names_tool_item(int(n)) for n in match["numbers"].split(","))

    def _web(self, match: re.Match[str], linked: WebSource | None = None) -> None:
        """A plain [N]; linked is a source the link just before it cites already."""
        numbers = [int(n) for n in match["numbers"].split(",")]
        if self._sources is not None:
            numbers = [n for n in numbers if not self._sources.names_tool_item(n)] or numbers
        sources = [s for n in numbers if self._sources and (s := self._sources.cited(n))]
        cites = self._cites(match)
        complete = len(sources) == len(numbers)
        sources = [s for s in sources if s != linked]
        if cites is False or not complete or self._links + len(sources) > _MAX_LINKS:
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
            self._marker_link_end = self._out_len

    def _cite(self, source: WebSource, link: str | None = None) -> None:
        link = link or f"([{source.label}]({source.target}))"
        self.annotations.append(
            OpenAIResponseAnnotationCitation(
                start_index=self._out_len,
                end_index=self._out_len + len(link),
                url=source.url,
                title=source.title,
            )
        )
        cited = (*self._just_cited, source)
        self._emit(link)
        self._just_cited = cited
        self._link_end = self._out_len
        self._links += 1

    def _model_link(self, match: re.Match[str]) -> int:
        """A link the model wrote becomes a citation if its URL is a listed source, else its text alone. Text
        that is only a URL or the source's domain is dropped. Returns where the link ends in _buf, past the
        markers after it when one of them cites its source again."""
        assert self._sources is not None  # links are only tokens when web citations are on
        source, text, trailing = _link_parts(match, self._sources)
        end = match.start("after") if match["after"] else match.end()
        if source is None and self._sources.given(match):
            self._emit(self._buf[match.start() : end])  # the user's or operator's own URL: the link stays as written
            return end
        if source is None or self._links >= _MAX_LINKS:
            if not text and self._after_label():
                # "Source: <url>" would be left as "Source:"; the domain stays, as text.
                text = _plain_domain((match["dest"] or match["auto"] or match["bare"] or "").rstrip(_URL_TRAILING))
            kept = f"({text})" if text and match["lparen"] else text
            self._emit(f"{match['space'] or ''}{kept}" if kept else "")
            self._emit(trailing)
            return end
        shown = _shows_text(text, source)
        if self._marker_link_end == self._out_len and getattr(self.annotations[-1], "url", None) == source.url:
            # "[1] <url>", as in a list of sources: the link just inserted for the marker is enough.
            kept = f"({text})" if match["lparen"] else text
            self._emit(f"{match['space'] or ''}{kept}" if shown else "")
            self._emit(trailing)
            return end
        before = self._save()
        self._emit(match["space"] or "")
        if shown:
            self._emit(text)
        self._chip(source)
        self._emit(trailing)
        if not match["after"] or trailing.strip("*_") or not self._cited_again(source, match):
            return end
        # One link for the source: after the closers when its text stays, so "**Name** (link)" keeps its bold.
        self._restore(before)
        self._emit(match["space"] or "")
        if shown:
            self._emit(f"{text}{match['closers']} ")
            self._cite(source)
        else:
            self._chip(source)
            self._emit(trailing + match["closers"])
        for marker in _MARKERS.finditer(self._buf, match.start("cited"), match.end()):
            if not self._only_tool_items(marker) or self._cites(marker) is False:
                self._web(marker, linked=source)
        return match.end()

    def _cited_again(self, source: WebSource, match: re.Match[str]) -> bool:
        """Whether a marker after a link, as it would be read once the link is out, cites the link's source."""
        assert self._sources is not None
        saved = self._save()
        self._emit(self._buf[match.start("closers") : match.start("cited")])
        try:
            for marker in _MARKERS.finditer(self._buf, match.start("cited"), match.end()):
                if not self._cites(marker):
                    return False
                cited = [self._sources.cited(int(n)) for n in marker["numbers"].split(",")]
                if source in cited and all(cited):
                    return True
            return False
        finally:
            self._restore(saved)

    def _chip(self, source: WebSource) -> None:
        # A space after an emphasis opener would leave its asterisks as text.
        last = self._out[-1][-1] if self._out else " "
        if not last.isspace() and category(last) != "Ps" and not (last in "*_" and self._opens_emphasis()):
            self._emit(" ")
        self._cite(source)

    def _opens_emphasis(self) -> bool:
        """Whether the run of "*" or "_" that ends the output opens emphasis: no earlier run on its line opened it."""
        line = "".join(self._out).rsplit("\n", 1)[-1]
        before = line.rstrip(line[-1])
        return _EMPHASIS.findall(before + " ").count(line[len(before) :]) % 2 == 0

    def _save(self) -> tuple[Any, ...]:
        return (
            len(self._out),
            len(self.annotations),
            self._out_len,
            self._tail,
            self._last_visible,
            self._line_start,
            self._link_end,
            self._marker_link_end,
            self._links,
            self._text_end,
            self._just_cited,
        )

    def _restore(self, saved: tuple[Any, ...]) -> None:
        """Undo output of the current _rewrite call since saved, which has not been returned yet."""
        out, annotations, *state = saved
        del self._out[out:], self.annotations[annotations:]
        (
            self._out_len,
            self._tail,
            self._last_visible,
            self._line_start,
            self._link_end,
            self._marker_link_end,
            self._links,
            self._text_end,
            self._just_cited,
        ) = state

    def _after_label(self) -> bool:
        """Whether the output ends in a label ("Source:") or a list marker, which a removed link would leave
        with nothing after it."""
        tail = ""
        for piece in reversed(self._out):
            tail = piece + tail
            if len(tail) >= 16:
                break
        whole_line = len(tail) < 16 or "\n" in tail[-16:]
        line = tail[-16:].rsplit("\n", 1)[-1].strip()
        if whole_line and _LIST_MARKER.fullmatch(line):
            return True
        return line.strip("*_").endswith((":", "\uff1a"))

    def _file(self, match: re.Match[str]) -> None:
        file_id = match["pipe"] or match["bracket"] or match["round"]
        filename = self._files.get(file_id)
        if filename is None:
            self._emit(match[0])
            return
        self.annotations.append(
            OpenAIResponseAnnotationFileCitation(file_id=file_id, filename=filename, index=self._out_len)
        )

    def _emit(self, text: str) -> None:
        if text:
            self._out.append(text)
            self._out_len += len(text)
            self._tail = (self._tail + text)[-2:]
            if text.strip(" \t*_"):  # a source is still just cited past the end of its bold or italics
                self._just_cited = ()
            if visible := text.rstrip():
                self._last_visible = visible[-1]
            line = text.rsplit("\n", 1)
            self._line_start = (len(line) == 2 or self._line_start) and (not line[-1] or line[-1].isspace())
