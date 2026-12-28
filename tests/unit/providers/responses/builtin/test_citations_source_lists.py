# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Numbers after a colon or at the start of a line, as in a list of sources."""

import pytest

from ogx.providers.inline.responses.builtin.responses.citations import CitationRegistry, CitationRewriter
from ogx_api import TextContentItem

NHS = "https://www.nhs.uk/gout"
WHO = "https://www.who.int/gout"
P = f"([nhs.uk]({NHS}))"
Q = f"([who.int]({WHO}))"


def _registry() -> CitationRegistry:
    registry = CitationRegistry()
    for url in (NHS, WHO):
        registry.add(url, "Gout")
    return registry


def _rewrite(text: str, registry: CitationRegistry | None = None) -> str:
    """text rewritten whole, after checking that one character at a time gives the same."""
    results = []
    for chunks in ([text], list(text)):
        rewriter = CitationRewriter({}, registry or _registry())
        for chunk in chunks:
            rewriter.feed(chunk)
        rewriter.finish()
        results.append((rewriter.text, rewriter.annotations))
    assert results[0] == results[1]
    out, annotations = results[0]
    assert [out[a.start_index : a.end_index] for a in annotations] == [P if a.url == NHS else Q for a in annotations]
    return out


@pytest.mark.parametrize(
    "text,out",
    [
        ("Sources: [1] NHS, [2] WHO", f"Sources: {P} NHS, {Q} WHO"),
        ("Sources: [1], [2].", f"Sources: {P}, {Q}."),
        ("Sources: [1][2]", f"Sources: {P} {Q}"),
        ("Sources:[1] NHS", f"Sources: {P} NHS"),
        ("References:\n[1] NHS\n[2] WHO", f"References:\n{P} NHS\n{Q} WHO"),
        ("References:\r\n\r\n  [1] NHS\r\n\r\n  [2] WHO", f"References:\r\n\r\n  {P} NHS\r\n\r\n  {Q} WHO"),
        ("[1] NHS", f"{P} NHS"),
        ("المصادر: [1] NHS", f"المصادر: {P} NHS"),
        # Known ambiguity: a label's value, or a step's own number, that is also a source's number.
        ("Answer: [1]", f"Answer: {P}"),
        ("Steps:\n[1] wash\n[2] dry", f"Steps:\n{P} wash\n{Q} dry"),
    ],
)
def test_a_number_after_a_colon_or_at_a_line_start_cites(text, out):
    assert _rewrite(text) == out


@pytest.mark.parametrize(
    "text",
    [
        "Sources: [7] Lost",
        "Steps:\n[7] wash",
        "x = [1]",
        "x =\n[1]",
        "Range: [1, 2]",
        "[1, 2] at the start",
        "[1]: a label",
        "[1] = 2",
        "`Sources: [1]`",
        "```\n[1] NHS\n```",
    ],
)
def test_other_numbers_there_stay_text(text):
    assert _rewrite(text) == text


@pytest.mark.parametrize("text", ["Steps:\n[1] wash\n[2] dry", "Answer: [1]", "Sources: [1] NHS"])
def test_a_tool_lists_numbers_there_stay_text(text):
    registry = CitationRegistry()
    registry.add(NHS, "Gout", listed=False)
    registry.note_tool_list("1. a\n2. b", [TextContentItem(text="1. a\n2. b")])
    assert _rewrite(text, registry) == text


@pytest.mark.parametrize(
    "text,out",
    [
        (f"[1] {NHS}\n[2] {WHO}", f"{P}\n{Q}"),
        (f"Sources: [1] {NHS}, [2] <{WHO}>.", f"Sources: {P}, {Q}."),
        (f"[1] [Gout page]({NHS})", f"{P} Gout page"),
        (f"[1] ([Gout page]({NHS})) and more", f"{P} (Gout page) and more"),
        (f"[1] [nhs.uk]({NHS})", P),
        # Another source's link, or text between, keeps both.
        (f"[1] {WHO}", f"{P} {Q}"),
        (f"[1] Gout. Retrieved from {NHS} today", f"{P} Gout. Retrieved from {P} today"),
        (f"{NHS} {NHS}", f"{P} {P}"),
    ],
)
def test_a_link_right_after_its_own_number_is_not_repeated(text, out):
    assert _rewrite(text) == out
