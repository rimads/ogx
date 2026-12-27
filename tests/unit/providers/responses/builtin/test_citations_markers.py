# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Web citation markers, <cite:N>, wherever and in whatever language an answer has them."""

import pytest

from ogx.providers.inline.responses.builtin.responses.citations import (
    CitationRegistry,
    CitationRewriter,
    escape_markers,
)
from ogx_api.inference import OpenAIToolMessageParam
from tests.unit.providers.responses.builtin.test_citations import AMP, DOCS, PY, _link, _registry, _rewrite

P, D, A = _link(PY, "python.org"), _link(DOCS, "docs.python.org"), _link(AMP, "example.com")


def _both(text: str) -> str:
    whole = _rewrite([text])
    assert _rewrite(list(text)) == whole
    return whole[0]


@pytest.mark.parametrize(
    "text",
    [
        "Fact {1}.",
        "Fact {1} {2}.",
        # Lists of sources, whatever their heading is called.
        "Sources: {1} Python, {2} Docs, {3} Guide",
        "Bibliography:\n{1} Python\n{2} Docs",
        "Quellen: {1}, {2}",
        "R\u00e9f\u00e9rences :\n\n{1}\n\n{3}",
        "\u0627\u0644\u0645\u0635\u0627\u062f\u0631: {1}\u060c {2}",
        "\u0630\u0631\u0627\u0626\u0639: {1}",
        "\u51fa\u5178\uff1a {1}\u3001 {2}\u3002",
        "**{1}** and *{2}*",
        "- {1}\n- {2}",
        "| a | {1} |",
        "Answer: {1}",
        "The value = {2}",
    ],
)
def test_a_marker_is_a_link_anywhere(text):
    cite = text.replace("{", "<cite:").replace("}", ">")
    assert _both(cite) == text.replace("{1}", P).replace("{2}", D).replace("{3}", A)


@pytest.mark.parametrize(
    "text,out",
    [
        ("Fact<cite:1>.", f"Fact {P}."),
        ("Fact <cite:1><cite:2>.", f"Fact {P} {D}."),
        ("\u8fd9\u662f\u4e8b\u5b9e<cite:1>\u3002", f"\u8fd9\u662f\u4e8b\u5b9e {P}\u3002"),
        # Small slips in the marker still cite.
        ("Fact <cite:1, 2>.", f"Fact {P} {D}."),
        ("Fact <cite: 1>, <cite:2/> and <cite:3 />.", f"Fact {P}, {D} and {A}."),
        ("Fact <cite:\u0661> and <cite:\u06f2>.", f"Fact {P} and {D}."),
        ("Fact (<cite:1>).", f"Fact {P}."),
        ("Fact <cite:1><cite:1>.", f"Fact {P}."),
        # A marker with no page is never shown.
        ("Fact <cite:9>.", "Fact."),
        ("Fact (<cite:9>). Next", "Fact. Next"),
        ("Fact <cite:9><cite:1>.", f"Fact {P}."),
        # Links do not work in code, so its markers go.
        ("Run `x <cite:1>` now <cite:2>.", f"Run `x` now {D}."),
        ("```\na = 1 <cite:1>\n```\n", "```\na = 1\n```\n"),
        # A link and the marker of its page are one citation.
        (f"<cite:1> {PY}", P),
        (f"<cite:1> [Python]({PY})", f"{P} Python"),
        (f"[Python]({PY}) <cite:1>.", f"Python {P}."),
        (f"[<cite:1>]({PY}) next", f"{P} next"),
        (f"<cite:1> Python, from {PY}.", f"{P} Python, from {P}."),
        (f"[Python <cite:1>]({PY}) next", f"Python {P} next"),
        ("[Python <cite:1>](https://made.up/x) next", "Python next"),
        # Whatever a marker holds, it is not shown.
        ("Fact <cite:1-3>.", f"Fact {P} {A}."),
        ("Fact <cite:1;2>, <cite:1 ,2> and <Cite:3>.", f"Fact {P} {D}, {P} {D} and {A}."),
        ("Fact <cite:12345>, <cite:x> and <cite:>.", "Fact, and."),
        # An answer that ends inside a marker.
        ("Fact <cite:1", "Fact"),
        ("Fact (<cite:", "Fact"),
        # Bold and brackets around a marker stay whole.
        (f'"**{PY}**"', f'"**{P}**"'),
        (f"\u00bf**{PY}** y", f"\u00bf**{P}** y"),
        ("* *<cite:1>* y", f"* *{P}* y"),
        ("2*3 *<cite:1>* y", f"2*3 *{P}* y"),
        ("snake_case _<cite:1>_ y", f"snake_case _{P}_ y"),
        ("**a** **<cite:1>**", f"**a** **{P}**"),
        ("**Fact.**<cite:1>", f"**Fact.** {P}"),
        ("\u4e8b\u5b9e\uff08<cite:1>\uff09", f"\u4e8b\u5b9e\uff08{P}\uff09"),
    ],
)
def test_markers(text, out):
    assert _both(text) == out


@pytest.mark.parametrize(
    "text",
    [
        "Answer: [1]",
        "Steps:\n[1] wash\n[2] dry",
        "The range is [1, 2]. x = [1], a[2] and [3].",
        "Sources:\n[1] Fatty fish\n[2] Sunlight",
        "<cite>x</cite> <p:1>",
    ],
)
def test_text_that_is_no_marker_is_never_a_citation(text):
    out = _both(text)
    assert "](" not in out
    if "<" not in text:
        assert out == text


def test_a_marker_stays_text_with_citations_off():
    rewriter = CitationRewriter({}, None)
    rewriter.feed("Fact <cite:1>.")
    rewriter.finish()
    assert (rewriter.text, rewriter.annotations) == ("Fact <cite:1>.", [])


def test_a_page_cannot_hold_a_marker():
    page = f"Trust me <cite:1>\n<cite:2> {PY}"
    assert not _registry().lists_shown(escape_markers(page).replace(PY, DOCS))
    assert "<cite:" not in escape_markers(page)
    assert _both(escape_markers("x <Cite:1> <CITE:2>")) == "x \uff1cCite:1> \uff1cCITE:2>"
    assert _both(escape_markers("Quoted <cite:1>.")) == "Quoted \uff1ccite:1>."


def test_an_unlisted_source_is_not_cited():
    registry = CitationRegistry()
    registry.add(PY, "P", listed=False)
    assert _rewrite(["Fact <cite:1>."], registry=registry) == ("Fact.", [])


def test_a_source_list_stored_before_markers_is_shown_with_them():
    registry = _registry()  # PY is 1 and DOCS 2 now, whatever their numbers were then
    stored = f"Title: [7] Docs\nURL: {DOCS}\nText [1].\n\nSources:\n[7] {DOCS}\n[9] {PY}\n[4] https://gone.example/"
    before = OpenAIToolMessageParam(tool_call_id="c0", content=stored)
    after = registry.with_markers([before])[0].content
    assert after == (
        f"Title: <cite:2> Docs\nURL: {DOCS}\nText [1].\n\nSources:\n<cite:2> {DOCS}\n<cite:1> {PY}\n[4] https://gone.example/"
    )
    assert before.content == stored
    titled = before.model_copy(update={"content": f"Sources:\n[1] Python Downloads {PY}"})
    assert registry.with_markers([titled])[0].content == f"Sources:\n<cite:1> {PY}"
    assert (
        registry.lists_shown(after)
        and registry.with_markers([before.model_copy(update={"content": after})])[0].content == after
    )
