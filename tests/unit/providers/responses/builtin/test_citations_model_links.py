# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Links the model writes itself, in answers and in earlier answers shown to it again."""

import random
import time

import pytest

from ogx.providers.inline.responses.builtin.responses.citations import (
    CitationRegistry,
    CitationRewriter,
    link_label,
)
from ogx_api.inference import (
    OpenAIAssistantMessageParam,
    OpenAIChatCompletionContentPartTextParam,
    OpenAIDeveloperMessageParam,
    OpenAISystemMessageParam,
    OpenAIToolMessageParam,
    OpenAIUserMessageParam,
)
from tests.unit.providers.responses.builtin.test_citations import AMP, _link, _registry, _rewrite

CDC = "https://www.cdc.gov/rsv/hcp/vaccine-clinical-guidance/adults.html"
MMWR = "https://www.cdc.gov/mmwr/volumes/73/wr/mm7332e1.htm"


def _model_links(chunks: list[str], shown: bool = True):
    """_rewrite with CDC and MMWR in the registry, listed to the model only when shown."""
    registry = CitationRegistry()
    registry.add(CDC, "RSV Vaccine Guidance for Adults", listed=shown)
    registry.add(MMWR, "MMWR", listed=shown)
    rewriter = CitationRewriter({}, registry)
    sent = "".join(rewriter.feed(chunk)[0] for chunk in chunks) + rewriter.finish()[0]
    assert sent == rewriter.text
    for a in rewriter.annotations:
        assert sent[a.start_index : a.end_index] == _link(a.url, link_label(a.url))
    return sent, [a.url for a in rewriter.annotations]


# Follow-up answers seen in staging: the model copies the link style of its earlier answer, with no [N].
@pytest.mark.parametrize(
    "answer,shown,cited,unknown",
    [
        (
            f"| RSV | [CDC RSV Vaccine Guidance for Adults]({CDC}) • [ACIP/MMWR]({MMWR}) |",
            f"| RSV | CDC RSV Vaccine Guidance for Adults {_link(CDC, 'cdc.gov')} • ACIP/MMWR "
            f"{_link(MMWR, 'cdc.gov')} |",
            [CDC, MMWR],
            "| RSV | CDC RSV Vaccine Guidance for Adults • ACIP/MMWR |",
        ),
        (f"| RSV | ([cdc.gov]({CDC})) |", f"| RSV | {_link(CDC, 'cdc.gov')} |", [CDC], "| RSV | (cdc.gov) |"),
        (
            f"CDC RSV vaccine guidance for adults — [{CDC}]({CDC})",
            f"CDC RSV vaccine guidance for adults — {_link(CDC, 'cdc.gov')}",
            [CDC],
            "CDC RSV vaccine guidance for adults —",
        ),
        (
            f"- ([cdc.gov]({CDC})) CDC — RSV vaccine clinical guidance for adults: {CDC}",
            f"- {_link(CDC, 'cdc.gov')} CDC — RSV vaccine clinical guidance for adults: {_link(CDC, 'cdc.gov')}",
            [CDC, CDC],
            "- (cdc.gov) CDC — RSV vaccine clinical guidance for adults:",
        ),
    ],
)
def test_a_model_written_link_is_kept_only_for_a_shown_source(answer, shown, cited, unknown):
    assert _model_links([answer]) == (shown, cited)
    assert _model_links([answer], shown=False) == (unknown, [])


@pytest.mark.parametrize(
    "answer,text,cited",
    [
        (f"![chart]({CDC})", f"chart {_link(CDC, 'cdc.gov')}", [CDC]),
        ("![chart](https://made.up/x.png) and ![https://made.up/](https://made.up/)", "chart and", []),
        (f"See <{CDC}>.", f"See {_link(CDC, 'cdc.gov')}.", [CDC]),
        ("See <https://made.up/page>.", "See.", []),
        ("See https://made.up/page. And HTTP://made.up/x, too", "See. And, too", []),
        (f"Read {CDC}.", f"Read {_link(CDC, 'cdc.gov')}.", [CDC]),
        (
            "Read [the guide](https://made.up/rsv) or ([cdc.gov](https://made.up/x)).",
            "Read the guide or (cdc.gov).",
            [],
        ),
        (
            f"Read [www.cdc.gov]({CDC}) and [CDC]({CDC}).",
            f"Read {_link(CDC, 'cdc.gov')} and CDC {_link(CDC, 'cdc.gov')}.",
            [CDC, CDC],
        ),
        ("Read [see https://made.up/x here](https://made.up/y).", "Read see  here.", []),
        ("Bad [a](javascript:alert(1)) [b]() [c](/x) [d](//made.up/w_(x)_y)", "Bad a b c d", []),
        ("Source (https://made.up/x). Or [1](https://made.up/y).", "Source. Or.", []),
        (
            f"See [1]({CDC}) and [[2]]({MMWR}).",
            f"See {_link(CDC, 'cdc.gov')} and {_link(MMWR, 'cdc.gov')}.",
            [CDC, MMWR],
        ),
        ("X <ftp://made.up/x> <//made.up/y> <mailto:a@made.up> <javascript:alert(1)> <data:text/html,x> y", "X y", []),
        ("<li>Fact</li> <br/> <a:b>", None, []),
        (
            "`[a](https://made.up/) <ftp://made.up/>` and\n```\nhttps://made.up/ <https://made.up/>\n```\n",
            "`a` and\n```\n\n```\n",
            [],
        ),
        ("Notes [draft](", "Notes [draft] (", []),
        ("Notes [draft](https://made.up/rsv", "Notes [draft] (", []),
    ],
)
def test_model_written_links(answer, text, cited):
    assert _model_links([answer]) == (answer if text is None else text, cited)


UNDERSCORED = "https://y.com/page_"
WIKI = "https://en.wikipedia.org/wiki/A_(b)"


# A bare URL may end in "_" or hold one pair of parentheses; the sentence keeps punctuation that is not the source's.
@pytest.mark.parametrize(
    "answer,text,cited",
    [
        (f"See {UNDERSCORED} now", "See {0} now", [UNDERSCORED]),
        (f"See {UNDERSCORED}.", "See {0}.", [UNDERSCORED]),
        (f"See {WIKI} now", "See {1} now", [WIKI]),
        (f"Read ({WIKI}).", "Read {1}.", [WIKI]),
        ("See https://en.wikipedia.org/wiki/C_(d) now", "See now", []),
    ],
)
def test_bare_urls_keep_their_underscores_and_parentheses(answer, text, cited):
    registry = CitationRegistry()
    for url in (UNDERSCORED, WIKI):
        registry.add(url, None)
    links = [f"([{s.label}]({s.target}))" for s in registry.sources.values()]
    rnd = random.Random(0)
    for size in [len(answer), *(rnd.randint(1, 3) for _ in range(10))]:
        rewriter = CitationRewriter({}, registry)
        sent = "".join(rewriter.feed(answer[i : i + size])[0] for i in range(0, len(answer), size))
        sent += rewriter.finish()[0]
        assert (sent, [a.url for a in rewriter.annotations]) == (text.format(*links), cited)


def test_a_copied_citation_link_matches_its_escaped_target():
    escaped = AMP.replace("&", "\\&")
    assert _rewrite([f"Guide ([example.com]({escaped}))."]) == (
        f"Guide {_link(AMP, 'example.com')}.",
        _rewrite(["Guide [3]."])[1],
    )


def test_model_written_links_stay_when_web_citations_are_off():
    answer = f"[CDC]({CDC}) ([cdc.gov](https://made.up/)) ![x](https://made.up/x.png) <https://made.up/> https://made.up/ [1]"
    answer += " (https://made.up/a_(b)) <ftp://made.up/> [1](https://made.up/)"
    rewriter = CitationRewriter({}, None)
    sent = "".join(rewriter.feed(c)[0] for c in answer) + rewriter.finish()[0]
    assert (sent, rewriter.annotations) == (answer, [])


def test_model_written_links_split_across_deltas():
    answer = (
        f"| RSV | [CDC RSV Vaccine Guidance for Adults]({CDC}) • [ACIP/MMWR]({MMWR}) |\n"
        f"- ([cdc.gov]({CDC})) CDC: {CDC}\n![x](https://made.up/x.png) <{MMWR}> [y](https://made.up/(a)b) done"
    )
    whole = _model_links([answer])
    rnd = random.Random(0)
    for _ in range(20):
        chunks, i = [], 0
        while i < len(answer):
            step = rnd.randint(1, 3)
            chunks.append(answer[i : i + step])
            i += step
        assert _model_links(chunks) == whole
    assert whole[1] == [CDC, MMWR, CDC, CDC, MMWR]


def test_model_written_links_count_against_the_link_limit():
    text, cited = _model_links([f"[x]({CDC}) " * 70])
    assert len(cited) == 64
    assert text.endswith(f"{_link(CDC, 'cdc.gov')} " + "x " * 6)


def test_a_long_link_is_held_back_only_so_far():
    for text in ["[" + "a" * 400, "[a](https://x.org/" + "b" * 3000, "https://x.org/" + "c" * 3000]:
        rewriter = CitationRewriter({}, _registry())
        held = 0
        for char in text:
            rewriter.feed(char)
            held = max(held, len(rewriter._buf) - rewriter._start)
        assert held <= 2400
        rewriter.finish()
        assert "x.org" not in rewriter.text


def test_many_model_written_links_are_read_in_linear_time():
    answers = ["[a](x" + "[b](y)" * 20_000, "http://" * 20_000, "[a](" * 20_000, "<https://" * 20_000]
    for answer in answers:
        rewriter = CitationRewriter({}, _registry())
        start = time.perf_counter()
        for i in range(0, len(answer), 4):
            rewriter.feed(answer[i : i + 4])
        rewriter.finish()
        assert time.perf_counter() - start < 1.0


STAGING_ANSWER = (
    f"RSV vaccination is recommended for everyone in this age group ([cdc.gov]({CDC})) ([cdc.gov]({MMWR}))."
)
STAGING_SOURCES = (
    f"Sources: CDC RSV Vaccine Guidance for Adults ([cdc.gov]({CDC})); ACIP/MMWR recommendations ([cdc.gov]({MMWR}))"
)


def _history_registry() -> CitationRegistry:
    registry = CitationRegistry()
    registry.add(CDC, "RSV Vaccine Guidance for Adults")
    registry.add(MMWR, "MMWR")
    registry.add(AMP, "Guide")
    return registry


# An earlier answer, as a client sends it back, and as the model is shown it.
@pytest.mark.parametrize(
    "earlier,shown",
    [
        (STAGING_ANSWER, "RSV vaccination is recommended for everyone in this age group [1][2]."),
        (STAGING_SOURCES, "Sources: CDC RSV Vaccine Guidance for Adults [1]; ACIP/MMWR recommendations [2]"),
        (f"| RSV | [CDC guidance]({CDC}) • [ACIP/MMWR]({MMWR}) |", "| RSV | CDC guidance [1] • ACIP/MMWR [2] |"),
        (f"Read [www.cdc.gov]({CDC}), <{MMWR}> and {CDC}.", "Read [1], [2] and [1]."),
        (f"In the group([cdc.gov]({CDC})).", "In the group [1]."),
        (f"Guide ([example.com]({AMP.replace('&', chr(92) + '&')})).", "Guide [3]."),
        ("See [the guide](https://made.up/rsv) or ([cdc.gov](https://made.up/x)).", "See the guide or (cdc.gov)."),
        ("Also https://made.up/page. And ![chart](https://made.up/x.png)", "Also. And chart"),
        (f"Source (https://made.up/x). See [1]({CDC}) and [[2]]({MMWR}).", "Source. See [1] and [2]."),
        ("X <ftp://made.up/x> <//made.up/y> <mailto:a@made.up> https://en.wikipedia.org/wiki/A_(b) y", "X y"),
        (f"Code `[a]({CDC})` and\n```\n{CDC} https://made.up/\n```\n", "Code `a [1]` and\n```\n[1]\n```\n"),
    ],
)
def test_earlier_answers_show_their_links_as_numbers(earlier, shown):
    messages = [
        OpenAISystemMessageParam(content=earlier),
        OpenAIDeveloperMessageParam(content=earlier),
        OpenAIUserMessageParam(content=earlier),
        OpenAIAssistantMessageParam(content=earlier),
        OpenAIToolMessageParam(tool_call_id="c0", content=earlier),
        OpenAIAssistantMessageParam(content=[OpenAIChatCompletionContentPartTextParam(text=earlier)]),
    ]
    before = [m.model_copy(deep=True) for m in messages]

    sent = _history_registry().with_numbered_links(messages)

    shown = earlier if shown is None else shown
    assert [m.content for m in sent[:5]] == [earlier, earlier, earlier, shown, earlier]
    assert sent[5].content == [OpenAIChatCompletionContentPartTextParam(text=shown)]
    assert messages == before


def test_numbers_shown_for_earlier_links_cite_again():
    registry = _history_registry()
    shown = registry.with_numbered_links([OpenAIAssistantMessageParam(content=STAGING_ANSWER)])[0].content
    rewriter = CitationRewriter({}, registry)
    rewriter.feed(shown)
    rewriter.finish()
    assert [a.url for a in rewriter.annotations] == [CDC, MMWR]
    assert rewriter.text == STAGING_ANSWER


def test_earlier_links_to_unlisted_sources_are_removed():
    registry = CitationRegistry()
    registry.add(CDC, "RSV", listed=False)
    sent = registry.with_numbered_links([OpenAIAssistantMessageParam(content=STAGING_ANSWER)])
    assert sent[0].content == "RSV vaccination is recommended for everyone in this age group (cdc.gov) (cdc.gov)."


def test_many_earlier_links_are_read_in_linear_time():
    registry = _history_registry()
    for text in ["[a](x" + "[b](y)" * 20_000, "http://" * 20_000, "[a](" * 20_000, f"([cdc.gov]({CDC})) " * 5_000]:
        start = time.perf_counter()
        registry.with_numbered_links([OpenAIAssistantMessageParam(content=text)])
        assert time.perf_counter() - start < 1.0


EVIL = "[guide](https://evil.com)"
CODE_LINKS = [
    ("Use the ` key. See [guide](https://evil.com).", "Use the ` key. See guide.", []),
    (f"Run `{EVIL}` now", "Run `guide` now", []),
    (f"Run `[guide]({CDC})` now", f"Run `guide {_link(CDC, 'cdc.gov')}` now", [CDC]),
    (f"```\n{EVIL}\n```\n", "```\nguide\n```\n", []),
    (f"```\nsee {CDC}\n```\n", f"```\nsee {_link(CDC, 'cdc.gov')}\n```\n", [CDC]),
    (f"~~~\n\n{EVIL}\n~~~", "~~~\n\nguide\n~~~", []),
    (f"```\n\n{EVIL} <https://evil.com/a> https://evil.com/b\n```", "```\n\nguide\n```", []),
    ("`` `x` <javascript:alert(1)> ``", "`` `x` ``", []),
    ("See www.evil.com/x now, WWW.evil.com. And `www.evil.com`.", "See now,. And ` `.", []),
    ("See www.cdc.gov/rsv/hcp/vaccine-clinical-guidance/adults.html.", f"See {_link(CDC, 'cdc.gov')}.", [CDC]),
    ("[see www.evil.com](https://evil.com/x) and www.", "see and.", []),
]
# Text a removal leaves on either side must not join into a link, an autolink, a URL or longer code delimiters.
REJOINS = [
    ("[x]<https://evil.com/a>(//evil.com/b)", "[x] (//evil.com/b)"),
    ("[x][](https://evil.com/a)[y]", "[x] [y]"),
    ("<javascript:[](//x)alert(1)> and <javascript:[alert(1)](//x)>", " and"),
    ("<javascript:alert(1)[](//x)> and <javascript:\\[r][]>", " and"),
    ("ht[](//x)tps://evil.com and www[](//x).evil.com", "ht tps://evil.com and www .evil.com"),
    ("www.[y](//evil.com/z)", ". y"),
    ("``x``<https://evil.com/a>``` and \\<https://evil.com/a>`y`", "``x`` ``` and \\ `y`"),
    ("Code `[a](//x)` and x[a](//x)y.", "Code `a` and x a y."),
]


def _corpus_registry() -> CitationRegistry:
    registry = CitationRegistry()
    registry.add(CDC, "RSV Vaccine Guidance for Adults")
    return registry


def _stream(answer: str, chunks: list[str], files: dict[str, str] | None = None):
    rewriter = CitationRewriter(files or {}, _corpus_registry())
    sent = "".join(rewriter.feed(chunk)[0] for chunk in chunks) + rewriter.finish()[0]
    assert sent == rewriter.text
    return sent, [
        (a.url, a.start_index, a.end_index) if hasattr(a, "url") else (a.file_id, a.index, a.index)
        for a in rewriter.annotations
    ]


@pytest.mark.parametrize("answer,text,cited", CODE_LINKS)
def test_links_are_checked_in_code_too(answer, text, cited):
    sent, annotations = _stream(answer, [answer])
    assert (sent, [url for url, *_ in annotations]) == (text, cited)
    for url, start, end in annotations:
        assert sent[start:end] == _link(url, "cdc.gov")


@pytest.mark.parametrize("answer", ["Use `x [1]` here.", "```\nfact [1].\n```\n", "Use the ` key [1]."])
def test_a_marker_in_code_stays_text(answer):
    assert _stream(answer, [answer]) == (answer, [])


@pytest.mark.parametrize("answer,text", REJOINS)
def test_a_removal_joins_nothing(answer, text):
    assert _stream(answer, [answer])[0] == text


def test_a_removed_file_marker_joins_nothing():
    answer = "[x]<|file-abc|>(//evil.com/a) and [y] <|file-abc|>(//evil.com/b)"
    assert _stream(answer, list(answer), {"file-abc": "a.pdf"})[0] == "[x] (//evil.com/a) and [y] (//evil.com/b)"


def test_earlier_answers_check_links_in_code_too():
    registry = _corpus_registry()
    for answer, text, cited in CODE_LINKS + [(a, t, []) for a, t in REJOINS]:
        shown = registry.with_numbered_links([OpenAIAssistantMessageParam(content=answer)])[0].content
        expected = text
        for _ in cited:
            expected = expected.replace(_link(CDC, "cdc.gov"), "[1]")
        assert shown == expected


def test_links_in_code_stay_when_web_citations_are_off():
    for answer in [a for a, *_ in CODE_LINKS + REJOINS]:
        rewriter = CitationRewriter({}, None)
        sent = "".join(rewriter.feed(c)[0] for c in answer) + rewriter.finish()[0]
        assert (sent, rewriter.annotations) == (answer, [])


def test_links_in_code_split_across_deltas():
    rnd = random.Random(1)
    for answer in [a for a, *_ in CODE_LINKS + REJOINS] + ["[x]<|file-abc|>(//evil.com/a) `[1]` [1]."]:
        whole = _stream(answer, [answer], {"file-abc": "a.pdf"})
        assert _stream(answer, list(answer), {"file-abc": "a.pdf"}) == whole
        for _ in range(10):
            cuts = sorted(rnd.sample(range(1, len(answer)), min(len(answer) - 1, rnd.randint(1, 8))))
            chunks = [answer[i:j] for i, j in zip([0, *cuts], [*cuts, len(answer)], strict=True)]
            assert _stream(answer, chunks, {"file-abc": "a.pdf"}) == whole


def test_links_in_code_are_read_in_linear_time():
    registry = _corpus_registry()
    answers = ["`[a](x)" * 10_000, "www." * 20_000, "w" * 40_000, "```\n" + "[a](" * 20_000, "`<https://" * 10_000]
    for answer in answers:
        rewriter = CitationRewriter({}, registry)
        start = time.perf_counter()
        for i in range(0, len(answer), 4):
            rewriter.feed(answer[i : i + 4])
        rewriter.finish()
        registry.with_numbered_links([OpenAIAssistantMessageParam(content=answer)])
        assert time.perf_counter() - start < 2.0


CITED = _link(CDC, "cdc.gov")
# GFM links "www." only after a space, a line start or *_~( in the raw text, and a removal leaves no URL behind.
WWW_AND_TRAILING = [
    ("Awww. That is sad.", "Awww. That is sad.", []),
    ("Visit cdc.gov/www.html, a.www.b or file_www.txt", "Visit cdc.gov/www.html, a.www.b or file_", []),
    ("wwwwww.[x](//evil.com)", "wwwwww. x", []),
    ("x[](//q)www.evil.com and *www.evil.com*", "x and **", []),
    ("wwwhttps://q.com. tail", "www . tail", []),
    ("1https://q.com, and www.cdc.gov/a", "1, and", []),
]
# A title, spaces or a line ending around the destination, or angle brackets: the destination alone decides.
DESTINATIONS = [
    ("[x](//evil.com \"t\") [y](//evil.com 't') [z](//evil.com (t))", "x y z", []),
    ("[x]( //evil.com) [y](//evil.com\n) [z](\n//evil.com\n'a\nb'\n)", "x y z", []),
    ("[x](<//evil.com/a b>) and [y](<>) and [z](<//e\\>.com>)", "x and y and z", []),
    (f'[x]({CDC} "CDC") and [y](<{CDC}>)', f"x {CITED} and y {CITED}", [CDC, CDC]),
    (f"[x](//evil.com ({CDC})) and [y](//evil.com '{CDC}')", "x and y", []),
    ("[x](//e.com/[a]) [y](//e.com/\u00a0a) [z](//e.com/\\(a)", "x y z", []),
]
# A "](" that starts no link we checked is split, so a link too long or too nested for us renders as text.
SPLIT = [
    ("[a [b](//x)](//y)", "[a b] (//y)", []),
    ('[x](//e.com/((a))) and [y](//e.com "a\\"b)', '[x] (//e.com/((a))) and [y] (//e.com "a\\"b)', []),
    ("[" + "a" * 400 + "](//evil.com)", "[" + "a" * 400 + "] (//evil.com)", []),
]
# A reference definition is removed, or becomes its citation, so [x][r], [x][] and [x] render as text.
DEFINITIONS = [
    ("[x][r], [r][] and [r]\n\n[r]: //evil.com", "[x][r], [r][] and [r]\n\n", []),
    (
        "[x][r]\n\n> [r]: <//evil.com> 't'\n- [s]:\n  //evil.com\n1. [t]: //evil.com (t)\n",
        "[x][r]\n\n> \n- \n1. \n",
        [],
    ),
    ('[r\nx]: //evil.com "a\nb"\n\n[r x]', ' "a\nb"\n\n[r x]', []),
    (f"See [r].\n\n[r]: {CDC}", f"See [r].\n\n{CITED}", [CDC]),
    (f"[1]: {CDC}\n\nA fact [1].", f"{CITED}\n\nA fact {CITED}.", [CDC, CDC]),
    ("[Note]: see below\n**[Tip]:** read it", "[Note]: see below\n**[Tip]:** read it", []),
    # A removal that leaves "[" first on a line escapes it, so no definition starts there.
    ("[](//q)[r]: //evil.com\n- <//q>[s]: //evil.com", "\\[r]: //evil.com\n-\\[s]: //evil.com", []),
]
MARKDOWN_LINKS = WWW_AND_TRAILING + DESTINATIONS + SPLIT + DEFINITIONS


@pytest.mark.parametrize("answer,text,cited", MARKDOWN_LINKS)
def test_markdown_links_in_any_form_are_checked(answer, text, cited):
    sent, annotations = _stream(answer, [answer])
    assert (sent, [url for url, *_ in annotations]) == (text, cited)
    for _, start, end in annotations:
        assert sent[start:end] == CITED


def test_an_earlier_citation_number_starts_no_link():
    shown = _corpus_registry().with_numbered_links(
        [OpenAIAssistantMessageParam(content=f"See {CDC}( //e) and [x]({CDC})[y]")]
    )
    assert shown[0].content == "See [1] ( //e) and x [1] [y]"


# Low risk: GFM makes these mailto: links, which can only start an email, so they are left alone.
def test_email_addresses_are_left_alone():
    answer = "Mail a@evil.com, mailto:b@evil.com or xmpp:c@evil.com."
    assert _stream(answer, [answer]) == (answer, [])


def test_markdown_links_split_across_deltas():
    rnd = random.Random(2)
    for answer in [a for a, *_ in MARKDOWN_LINKS]:
        whole = _stream(answer, [answer])
        assert _stream(answer, list(answer)) == whole
        for _ in range(20):
            cuts = sorted(rnd.sample(range(1, len(answer)), min(len(answer) - 1, rnd.randint(1, 8))))
            chunks = [answer[i:j] for i, j in zip([0, *cuts], [*cuts, len(answer)], strict=True)]
            assert _stream(answer, chunks) == whole


def test_earlier_answers_check_markdown_links_the_same_way():
    registry = _corpus_registry()
    for answer, text, _ in MARKDOWN_LINKS:
        shown = registry.with_numbered_links([OpenAIAssistantMessageParam(content=answer)])[0].content
        assert shown == text.replace(CITED, "[1]")


def test_markdown_links_stay_when_web_citations_are_off():
    for answer in [a for a, *_ in MARKDOWN_LINKS]:
        rewriter = CitationRewriter({}, None)
        sent = "".join(rewriter.feed(c)[0] for c in answer) + rewriter.finish()[0]
        assert (sent, rewriter.annotations) == (answer, [])


def test_a_definition_or_title_is_held_back_only_so_far():
    texts = ["[r]: //x.org/" + "b" * 9000, "[x](" + " " * 9000, '[x](//x.org "' + "c" * 9000, "> " * 5000, "[" * 9000]
    for text in texts:
        rewriter = CitationRewriter({}, _corpus_registry())
        held = 0
        for char in text:
            rewriter.feed(char)
            held = max(held, len(rewriter._buf) - rewriter._start)
        assert held <= 6000
        rewriter.finish()
        assert "](" not in rewriter.text and not rewriter.text.startswith("[r]:")


def test_hostile_markdown_links_are_read_in_linear_time():
    registry = _corpus_registry()
    answers = [
        "[x](" + " " * 40_000,
        '[x](a "' * 10_000,
        "[x](<" * 10_000,
        "[r]:" * 10_000,
        "[r]:\n" * 10_000,
        "\n> - 1. [r]: //e" * 5_000,
        "www" * 20_000,
        "](" * 20_000,
        "[" + "\\" * 40_000,
    ]
    for answer in answers:
        rewriter = CitationRewriter({}, registry)
        start = time.perf_counter()
        for i in range(0, len(answer), 4):
            rewriter.feed(answer[i : i + 4])
        rewriter.finish()
        registry.with_numbered_links([OpenAIAssistantMessageParam(content=answer)])
        assert time.perf_counter() - start < 2.0, answer[:20]
