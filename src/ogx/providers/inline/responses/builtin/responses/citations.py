# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Citations in Responses answers.

web_search results and the pages the model reads are numbered across the conversation. The model sees each number as
a marker, `<cite:N>`, in the result's title line and in a list of `<cite:N> url` lines after the results. It cites by
writing the marker, and CitationRewriter replaces each one with ` ([domain](url))` and a url_citation spanning that
link. Nothing else in an answer looks like a marker, so no text around it, in any language, decides what it means.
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
    OpenAIResponseOutputMessageFunctionToolCall,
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
    "- Everything else has no citation: what you know without searching, who you are, emergency advice, questions to "
    "the user, and saying you found nothing. Write these as normal sentences with nothing after them. If no "
    "documents are listed, the whole reply has no citations."
)

_MAX_URL_CHARS = 2048
# Past this many links an answer gets no more of them, so a long URL cited many times stays cheap.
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
# How a source is named to the model, and what it writes to cite one. Every number in a marker cites, in any script's
# digits and however they are separated, and a marker is never shown, even when it names no source.
_MARKER_START = "<cite:"
_ANY_MARKER = r"<(?i:cite):[^<>()\[\]`\n]{0,40}>"
_MARKER = rf"(?P<marker>{_ANY_MARKER})"
# A tail that may still become a marker, and one whose closing parenthesis is not here yet.
_MARKER_CUT = r"<(?i:cite):[^<>()\[\]`\n]{0,40}"
_MARKER_HOLD = rf" ?\(?(?:{_ANY_MARKER}|{_MARKER_CUT}|<(?i:c(?:i(?:t(?:e)?)?)?)?)\Z"
# The URL is the line's last word. Only a whitespace character ends the part before it, so a long line without
# one is scanned once, not once per position as a lazy ".*?" would.
_LISTED_LINE = re.compile(rf"^{_MARKER_START}(?P<number>\d{{1,4}})> (?:[^\n]*[^\S\n])?(?P<url>\S+)$", re.MULTILINE)
_FILE_ID = r"file-[A-Za-z0-9_-]{1,64}"
# A file marker <|id|>, [id] or (id), with the space before it and any parentheses around it. It counts in code too.
_FILE = (
    rf" ?(?P<paren>\()?(?:<\|(?P<pipe>{_FILE_ID})\|>|\[(?P<bracket>{_FILE_ID})\]|\((?P<round>{_FILE_ID})\))(?(paren)\))"
)
# Outside code: a backtick run that opens code, or a file marker.
_TOKEN = re.compile(rf"(?P<ticks>(?<!`)`+)|{_FILE}")
_FILE_PREFIX = r"(?:f(?:i(?:l(?:e(?:-[A-Za-z0-9_-]{0,64})?)?)?)?)?"
# A tail that more text could still turn into a token. It is held back until that is settled.
_HOLD = re.compile(
    r"(?<!`)`{1,2}\Z"
    rf"| ?(?:\(?(?:<(?:\|{_FILE_PREFIX}(?:\|>?)?)?|\[{_FILE_PREFIX}\]?|\({_FILE_PREFIX}\)?))?\Z"
)
# Links the model writes itself, checked when web citations are on: [text](url) or ![alt](url), alone or in
# parentheses, an autolink <url>, or a bare URL. Each part has a fixed bound and repeats possessively, so a run of
# link starts costs linear time. A URL stops at a character that can start another token, so no hold splits one.
# The space before a link is part of it, so a link that leaves no text takes its space too.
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
    rf"(?P<space> )?(?P<lparen>\()?(?:(?P<bang>!)?\[(?P<link_text>{_LINK_TEXT}|\[[0-9]{{1,4}}\])\]\((?P<dest>{_DEST})\)"
    rf"|<(?!(?i:cite):)(?P<auto>{_AUTOLINK})>|(?P<bare>{_BARE_URL}))(?(lparen)\))"
)
_TOKEN_LINKS = re.compile(rf"(?P<ticks>(?<!`)`+)|{_MARKER}|{_FILE}|{_MODEL_LINK}")
_HOLD_LINKS = re.compile(
    rf"{_MARKER_HOLD}|{_HOLD.pattern}"
    rf"| ?\(?!?(?:\[(?:{_LINK_TEXT}|\[(?:[0-9]{{1,4}}\]?)?)(?:\](?:\({_DEST_START}\)?)?)?)?\Z"
    rf"| ?\(?(?i:h(?:t(?:t(?:p(?:s?(?::(?:/(?:/{_BARE_URL_START}\)?)?)?)?)?)?)?)?)\Z"
    rf"| ?\(?<(?:[A-Za-z][A-Za-z0-9+.-]{{0,31}}(?::{_BARE_URL_START}>?)?|/(?:/{_BARE_URL_START}>?)?)?\Z"
)
_BARE_URLS = re.compile(_BARE_URL)
_HISTORY_LINKS = re.compile(rf"(?P<ticks>(?<!`)`+)|{_MODEL_LINK}")
# Link text that is only a number, likely a copied marker; the citation shows its source instead.
_NUMBER_TEXT = re.compile(r"\[?[0-9]{1,4}\]?")
_MARKERS = re.compile(rf" ?{_ANY_MARKER}")
# Trailing characters a bare URL leaves to the sentence, as GitHub's autolinks do.
_URL_TRAILING = ".,:;!?*_~'\""
# How many of them are tried as the URL's own end, so a long run of them stays cheap.
_MAX_TRAILING_TRIED = 8
# URLs from the user's and the operator's messages that links may name, and no more of them than this.
_MAX_GIVEN_URLS = 512
# A line that is only a list marker, which a removed link would leave empty.
_LIST_MARKER = re.compile(r"[-+*]|[0-9]{1,3}[.)]")
_PLAIN_DOMAIN = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+")

# Inside code opened by a run of 1, 2 or 3+ backticks: what ends it, or a file marker.
_CODE = {
    1: re.compile(rf"(?:(?<!`)`(?!`)|\n)|{_FILE}"),
    2: re.compile(rf"(?:(?<!`)``(?!`)|\n)|{_FILE}"),
    3: re.compile(rf"(?<!`)`{{3,}}|{_FILE}"),
}
# The same with web citations on: a web marker is a token in code too.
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

    Only numbers listed to the model in this request are cited; the rest only keep the count.
    """

    def __init__(self) -> None:
        self.numbers: dict[str, int] = {}
        self.sources: dict[int, WebSource] = {}
        self.listed: set[int] = set()
        # The numbers each URL names once normalised, and the normalised URLs the user or operator wrote.
        self._named: dict[str, list[int]] = {}
        self._given: set[str] = set()

    def add(self, url: object, title: object, listed: bool = True) -> int | None:
        """The number of url, which a search of this request lists to the model unless listed is False."""
        if (checked := valid_url(url)) is None:
            return None
        number = self.numbers.get(checked)
        if number is None:
            number = self.numbers[checked] = len(self.numbers) + 1
            self._named.setdefault(_match_key(checked), []).append(number)
        if listed:
            self.listed.add(number)
        if number in self.sources and self.sources[number].title != self.sources[number].label:
            return number  # the first real title stays; a domain fallback gives way to one
        self.sources[number] = WebSource.of(checked, title)
        return number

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
        """messages with the source lists of tool messages stored before markers, "[n] url", in today's form. Each
        source is found by its URL, since it may have had another number then."""

        def title(head: re.Match[str]) -> str:
            number = self.numbers.get(head["url"])
            return f"Title: {marker(number)} " if number else head[0]

        def line(found: re.Match[str]) -> str:
            number = self.numbers.get(found["url"])
            return f"{marker(number)} {found['url']}" if number else found[0]

        return [
            message.model_copy(
                update={"content": map_text(message.content, lambda t: _OLD_LINE.sub(line, _OLD_TITLE.sub(title, t)))}
            )
            if getattr(message, "role", None) == "tool"
            else message
            for message in messages
        ]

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
        the model cites by number instead of copying a link."""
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
        function_call items with their outputs. Only stored items, the server's own output, give titles, from their url_citations; a client can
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


# The same title line and source line before AVEYCAAP-846 gave sources a marker; the oldest have a title in the latter.
_OLD_TITLE = re.compile(r"^Title: \[[0-9]{1,4}\] (?=[^\n]*\nURL: (?P<url>\S++)$)", re.MULTILINE)
_OLD_LINE = re.compile(r"^\[[0-9]{1,4}\] (?:[^\n]*[^\S\n])?(?P<url>\S+)$", re.MULTILINE)
_MARKER_OPENS = re.compile(r"<(?=(?i:cite):)")
_CUT_MARKER = re.compile(rf" ?\(?{_MARKER_CUT}\Z")
# A run that can open or close emphasis: not a bullet, "2*3" or "snake_case".
_EMPHASIS = re.compile(r"(?<![\w*_])(?:\*+|_+)(?=[^\s*_])|(?<=[^\s*_])(?:\*+|_+)(?![\w*_])")


def marker(number: int) -> str:
    """How the model is shown source number, and what it writes to cite it."""
    return f"{_MARKER_START}{number}>"


def escape_markers(text: str) -> str:
    """text with the start of every marker it holds in a fullwidth bracket, so page text cannot name a source."""
    return _MARKER_OPENS.sub("\uff1c", text)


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
    text = _BARE_URLS.sub("", _MARKERS.sub("", match["link_text"] or "")).strip()
    text = "" if _NUMBER_TEXT.fullmatch(text) else text
    if not match["bare"]:
        return registry.cited_url(match["dest"] or match["auto"] or ""), text, ""
    source, url = registry.cited_bare_url(match["bare"])
    # In parentheses the URL is all there is; punctuation before ")" is not the sentence's.
    return source, text, "" if match["lparen"] else match["bare"][len(url) :]


def _shows_text(text: str, source: WebSource) -> bool:
    """Whether a link's text stays before its citation: not when only the domain the citation shows."""
    return text.lower().removeprefix("www.") not in ("", source.label)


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
    """Rewrites one streamed answer. In code, web markers are left out, since a link would not show there.

    files maps the file ids file_search returned in this response to their filenames, best first. sources is
    None when web citations are off.
    """

    def __init__(self, files: Mapping[str, str], sources: CitationRegistry | None = None) -> None:
        self._files = files
        self._sources = sources
        self.annotations: list[Annotation] = []
        self._out: list[str] = []
        self._out_len = 0
        # Raw text not yet rewritten starts at _start in _buf, after one character of context.
        self._buf = ""
        self._start = 0
        # The length of the backtick run that opened the code we are in (3 for any fence), else 0.
        self._code = 0
        # The sources cited since the last text, so a link and the marker of its source give one link.
        self._just_cited: list[WebSource] = []
        self._links = 0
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
            groups = match.groupdict()
            if groups.get("marker"):
                i = self._marker(match, i)
                continue
            self._emit(buf[i : match.start()])
            i = match.end()
            if match["pipe"] or match["bracket"] or match["round"]:
                self._file(match)
            elif self._code:
                self._code = 0
                self._emit(match[0])
            elif match["ticks"]:
                self._code = min(len(match["ticks"]), 3)
                self._emit(match[0])
            else:
                self._model_link(match)
        keep = max(end - 1, 0)
        self._buf, self._start = buf[keep:], end - keep
        return "".join(self._out[first_out:]), first_annotation

    def _marker(self, match: re.Match[str], start: int) -> int:
        """The text from start and the marker after it, as links to the sources it names. Without one to link, the
        space before it and the parentheses around it go too. Returns where it ends in _buf."""
        assert self._sources is not None  # markers are only tokens when web citations are on
        text = self._buf[start : match.start()]
        wrapped = text.endswith("(") and self._buf[match.end() : match.end() + 1] == ")"
        text = text.removesuffix("(") if wrapped else text
        spaced = text.removesuffix(" ")
        self._emit(spaced)
        named = [self._sources.cited(int(n)) for n in re.findall(r"\d{1,9}", match["marker"])]
        sources = [s for s in dict.fromkeys(named) if s and s not in self._just_cited]
        if sources and not self._code and self._links < _MAX_LINKS:
            self._emit(text[len(spaced) :])
            for source in sources:
                self._chip(source)
        return match.end() + wrapped

    def _chip(self, source: WebSource) -> None:
        """A link to source in parentheses, after a space. Past the limit nothing is added."""
        if self._links >= _MAX_LINKS:
            return
        # A space after an emphasis opener would leave its asterisks as text.
        if (
            self._out
            and not self._out[-1][-1].isspace()
            and category(self._out[-1][-1]) != "Ps"
            and not self._opens_emphasis()
        ):
            self._emit(" ")
        link = f"([{source.label}]({source.target}))"
        self.annotations.append(
            OpenAIResponseAnnotationCitation(
                start_index=self._out_len,
                end_index=self._out_len + len(link),
                url=source.url,
                title=source.title,
            )
        )
        cited = [*self._just_cited, source]
        self._emit(link)
        self._just_cited = cited
        self._links += 1

    def _model_link(self, match: re.Match[str]) -> None:
        """A link the model wrote becomes a citation if its URL is a listed source, else its text alone. Text
        that is only a URL or the source's domain is dropped."""
        assert self._sources is not None  # links are only tokens when web citations are on
        source, text, trailing = _link_parts(match, self._sources)
        space = match["space"] or ""
        if source is None and self._sources.given(match):
            self._emit(match[0])  # the user's or operator's own URL: the link stays as written
            return
        if source is None or self._links >= _MAX_LINKS:
            if not text and self._after_label():
                # "Source: <url>" would be left as "Source:"; the domain stays, as text.
                text = _plain_domain((match["dest"] or match["auto"] or match["bare"] or "").rstrip(_URL_TRAILING))
            kept = f"({text})" if text and match["lparen"] else text
            self._emit(f"{space}{kept}" if kept else "")
        else:
            cited = source in self._just_cited
            shown = _shows_text(text, source)
            if shown or not cited:
                self._emit(space + (text if shown else ""))
            if not cited:
                self._chip(source)
        self._emit(trailing)

    def _opens_emphasis(self) -> bool:
        """Whether the output ends in a run of "*" or "_" that opens emphasis: one no earlier run on its line opened."""
        if self._out[-1][-1] not in "*_":
            return False
        line = "".join(self._out).rsplit("\n", 1)[-1]
        before = line.rstrip(line[-1])
        return _EMPHASIS.findall(before + " ").count(line[len(before) :]) % 2 == 0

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
            if text.strip(" \t*_"):  # a source is still just cited past the end of its bold or italics
                self._just_cited = []
