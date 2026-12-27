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
            "- (cdc.gov) CDC — RSV vaccine clinical guidance for adults: cdc.gov",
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
            f"See [1]({CDC}) and [<cite:2>]({MMWR}).",
            f"See {_link(CDC, 'cdc.gov')} and {_link(MMWR, 'cdc.gov')}.",
            [CDC, MMWR],
        ),
        ("X <ftp://made.up/x> <//made.up/y> <mailto:a@made.up> <javascript:alert(1)> <data:text/html,x> y", "X y", []),
        ("<li>Fact</li> <br/> <a:b>", None, []),
        ("`[a](https://made.up/) <ftp://made.up/>` and\n```\nhttps://made.up/ <https://made.up/>\n```\n", None, []),
        ("Notes [draft](", "Notes [draft](", []),
        ("Notes [draft](https://made.up/rsv", "Notes [draft](", []),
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
        _rewrite(["Guide <cite:3>."])[1],
    )


def test_model_written_links_stay_when_web_citations_are_off():
    answer = f"[CDC]({CDC}) ([cdc.gov](https://made.up/)) ![x](https://made.up/x.png) <https://made.up/> https://made.up/ <cite:1>"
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
    text, cited = _model_links([f"[x]({CDC}). " * 70])
    assert len(cited) == 64
    assert text.endswith(f"{_link(CDC, 'cdc.gov')}. " + "x. " * 6)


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


GINA = "https://ginasthma.org/2026-gina-strategy-report-executive-summary-published/"
SITE3 = "https://www.nhlbi.nih.gov/health/asthma"


def _gina(chunks: list[str]):
    """_rewrite with seven listed sources, source 3 at SITE3 and source 7 at GINA, as in the staging answer."""
    registry = CitationRegistry()
    for n in range(1, 7):
        registry.add(SITE3 if n == 3 else f"https://site{n}.example.com/", f"Source {n}")
    registry.add(GINA, "GINA 2026 Executive Summary")
    rewriter = CitationRewriter({}, registry)
    sent = "".join(rewriter.feed(chunk)[0] for chunk in chunks) + rewriter.finish()[0]
    assert sent == rewriter.text
    for a in rewriter.annotations:
        assert sent[a.start_index : a.end_index] == _link(a.url, link_label(a.url))
    return sent, [a.url for a in rewriter.annotations]


G = _link(GINA, "ginasthma.org")
S3 = _link(SITE3, "nhlbi.nih.gov")


# A link and the number of the same source give one citation; an emphasis pair stays bold around a lone citation.
@pytest.mark.parametrize(
    "answer,text,cited",
    [
        (f"**{GINA}** <cite:7>", f"**{G}**", [GINA]),
        (f"**[{GINA}]({GINA})** <cite:7>", f"**{G}**", [GINA]),
        (f"**<{GINA}>** <cite:7>", f"**{G}**", [GINA]),
        (f"**[GINA 2026 Executive Summary]({GINA})** <cite:7>", f"**GINA 2026 Executive Summary {G}**", [GINA]),
        (f"- **Executive summary:** {GINA} <cite:7>", f"- **Executive summary:** {G}", [GINA]),
        ("**GINA 2026 Executive Summary** <cite:7>", f"**GINA 2026 Executive Summary** {G}", [GINA]),
        (f"**{GINA}**", f"**{G}**", [GINA]),
        (f"*[ginasthma.org]({GINA})*", f"*{G}*", [GINA]),
        (f"**{GINA}** <cite:3>", f"**{G}** {S3}", [GINA, SITE3]),
        (f"**[GINA]({GINA})** <cite:7><cite:3> next.", f"**GINA {G}** {S3} next.", [GINA, SITE3]),
        (f"**{GINA}** <cite:3><cite:7>.", f"**{G}** {S3}.", [GINA, SITE3]),
        (f"See {GINA} <cite:7> and more.", f"See {G} and more.", [GINA]),
        (f"See {GINA}. <cite:7>", f"See {G}. {G}", [GINA, GINA]),
        (f"See {GINA} <cite:7>-x", f"See {G}-x", [GINA]),
        (f"See [GINA]({GINA}) [7](https://made.up/)", f"See GINA {G}", [GINA]),
    ],
)
def test_a_link_cited_again_by_its_number_gives_one_citation(answer, text, cited):
    assert _gina([answer]) == (text, cited)


@pytest.mark.parametrize(
    "answer",
    [
        f"**{GINA}** <cite:7>",
        f"**[GINA 2026 Executive Summary]({GINA})** <cite:7>",
        f"**{GINA}** <cite:7><cite:3> next.",
    ],
)
def test_a_link_cited_again_gives_one_citation_at_any_split(answer):
    whole = _gina([answer])
    for i in range(1, len(answer)):
        assert _gina([answer[:i], answer[i:]]) == whole
    assert _gina(list(answer)) == whole


def test_a_number_dropped_after_its_link_does_not_count_against_the_link_limit():
    text, cited = _gina(["Fact <cite:1>. " * 63 + f"[GINA]({GINA}) <cite:7> <cite:3>."])
    assert cited == ["https://site1.example.com/"] * 63 + [GINA]
    assert text.endswith(f"GINA {G}.")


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
        (STAGING_ANSWER, "RSV vaccination is recommended for everyone in this age group <cite:1><cite:2>."),
        (STAGING_SOURCES, "Sources: CDC RSV Vaccine Guidance for Adults <cite:1>; ACIP/MMWR recommendations <cite:2>"),
        (
            f"| RSV | [CDC guidance]({CDC}) • [ACIP/MMWR]({MMWR}) |",
            "| RSV | CDC guidance <cite:1> • ACIP/MMWR <cite:2> |",
        ),
        (f"Read [www.cdc.gov]({CDC}), <{MMWR}> and {CDC}.", "Read <cite:1>, <cite:2> and <cite:1>."),
        (f"In the group([cdc.gov]({CDC})).", "In the group <cite:1>."),
        (f"Guide ([example.com]({AMP.replace('&', chr(92) + '&')})).", "Guide <cite:3>."),
        ("See [the guide](https://made.up/rsv) or ([cdc.gov](https://made.up/x)).", "See the guide or (cdc.gov)."),
        ("Also https://made.up/page. And ![chart](https://made.up/x.png)", "Also. And chart"),
        (f"Source (https://made.up/x). See [1]({CDC}) and [<cite:2>]({MMWR}).", "Source. See <cite:1> and <cite:2>."),
        ("X <ftp://made.up/x> <//made.up/y> <mailto:a@made.up> https://en.wikipedia.org/wiki/A_(b) y", "X y"),
        (f"Code `[a]({CDC})` and\n```\n{CDC} https://made.up/\n```\n", None),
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
