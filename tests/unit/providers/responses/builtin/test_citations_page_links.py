# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Links to pages the model read and to URLs the user wrote, and what a removed link leaves behind."""

import pytest

from ogx.providers.inline.responses.builtin.responses.citations import CitationRegistry, CitationRewriter
from ogx_api.inference import OpenAIAssistantMessageParam, OpenAISystemMessageParam, OpenAIUserMessageParam
from ogx_api.openai_responses import (
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseMessage,
    OpenAIResponseOutputMessageWebSearchToolCall,
    WebSearchActionFind,
    WebSearchActionOpenPage,
)
from ogx_api.responses.models import CreateResponseRequest
from ogx_api.tools import ToolInvocationResult
from tests.unit.providers.responses.builtin.test_citations import (
    MODEL,
    _answer,
    _cited,
    _link,
    _offer_web_search,
    _sent,
    _stored,
)
from tests.unit.providers.responses.builtin.test_citations_replay import (
    SITES,
    _listed,
    _run_web,
    _tool_messages,
    _web_call,
)

EN_PAGE = "https://en.wikipedia.org/wiki/Influenza_vaccine?oldid=1390276964"
AR_PAGE = "https://ar.wikipedia.org/wiki/\u0625\u0646\u0641\u0644\u0648\u0646\u0632\u0627?oldid=77904331"
AR_PAGE_READ = "https://ar.wikipedia.org/wiki/%D8%A5%D9%86%D9%81%D9%84%D9%88%D9%86%D8%B2%D8%A7?oldid=77904331"  # as the tool has it
AR_SOURCE = "\u0627\u0644\u0645\u0635\u062f\u0631:"
MADE_UP = "https://made.up/page"


def _text(result) -> str:
    return next(item for item in result.output if isinstance(item, OpenAIResponseMessage)).content[0].text


async def _run_reads(impl, inference_api, question: str, reads: list[tuple[dict, str | None, str]], answer: str):
    """Ask question; the model makes each read (its arguments, the URL the tool read or None if it failed, the
    page's title), then answers."""
    _offer_web_search(impl)
    outcomes = iter(reads)

    async def invoke_tool(tool_name, kwargs):
        arguments, read, title = next(outcomes)
        assert kwargs["url"] == arguments["url"]
        if read is None:
            return ToolInvocationResult(content="The page could not be read.", error_code=1, error_message="refused")
        action = (
            WebSearchActionFind(url=read, pattern="x") if "query" in arguments else WebSearchActionOpenPage(url=read)
        )
        return ToolInvocationResult(
            content="Five to ten percent of children vaccinated get a fever.",
            metadata={"action": action, "sources": [{"url": read, "title": title}]},
        )

    impl.tool_runtime_api.invoke_tool.side_effect = invoke_tool
    inference_api.openai_chat_completion.side_effect = [
        *(_web_call(f"call_{i}", arguments) for i, (arguments, _, _) in enumerate(reads)),
        _answer(answer),
    ]
    return await impl.create_openai_response(
        CreateResponseRequest(
            input=question,
            model=MODEL,
            tools=[OpenAIResponseInputToolWebSearch(type="web_search")],
            metadata={"avey_citations": "numbered"},
        )
    )


async def test_a_page_the_user_named_and_the_model_opened_is_cited(openai_responses_impl, mock_inference_api):
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        f"Use ONLY this page: {EN_PAGE}\n\nCite the URL.",
        [({"url": EN_PAGE}, EN_PAGE, "Influenza vaccine")],
        f"Five to ten percent.\n\nSource: {EN_PAGE}",
    )

    assert _listed(_tool_messages(mock_inference_api)[0]) == {1: EN_PAGE}
    assert _text(result) == f"Five to ten percent.\n\nSource: {_link(EN_PAGE, 'en.wikipedia.org')}"
    assert _cited(result) == [(EN_PAGE, "Influenza vaccine")]


async def test_an_arabic_page_is_cited_however_its_address_is_written(openai_responses_impl, mock_inference_api):
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        f"\u0627\u0633\u062a\u062e\u062f\u0645 \u0647\u0630\u0647 \u0627\u0644\u0635\u0641\u062d\u0629 \u0641\u0642\u0637: {AR_PAGE}",
        [({"url": AR_PAGE}, AR_PAGE_READ, "\u0625\u0646\u0641\u0644\u0648\u0646\u0632\u0627")],
        f"\u064a\u0648\u0645\u064a\u0646.\n\n{AR_SOURCE} {AR_PAGE}",
    )

    assert _text(result) == f"\u064a\u0648\u0645\u064a\u0646.\n\n{AR_SOURCE} {_link(AR_PAGE_READ, 'ar.wikipedia.org')}"
    assert _cited(result) == [(AR_PAGE_READ, "\u0625\u0646\u0641\u0644\u0648\u0646\u0632\u0627")]


async def test_a_page_read_under_another_address_is_cited_by_the_one_asked_for(
    openai_responses_impl, mock_inference_api
):
    asked, read = "http://site1.example/old", "https://site1.example/new"
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        "question",
        [({"url": asked}, read, "New")],
        f"Moved, see [the page]({asked}) or {read}.",
    )

    link = _link(read, "site1.example")
    assert _text(result) == f"Moved, see the page {link} or {link}."
    assert _cited(result) == [(read, "New"), (read, "New")]


async def test_finding_in_an_opened_page_keeps_its_number(openai_responses_impl, mock_inference_api):
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        f"Read {EN_PAGE}",
        [({"url": EN_PAGE}, EN_PAGE, "Influenza vaccine"), ({"url": EN_PAGE, "query": "fever"}, EN_PAGE, "")],
        f"Fever <cite:1>. Source: {EN_PAGE}",
    )

    assert [_listed(text) for text in _tool_messages(mock_inference_api)] == [{1: EN_PAGE}, {1: EN_PAGE}]
    assert _cited(result) == [(EN_PAGE, "Influenza vaccine")] * 2
    calls = [i for i in result.output if isinstance(i, OpenAIResponseOutputMessageWebSearchToolCall)]
    assert [type(call.action) for call in calls] == [WebSearchActionOpenPage, WebSearchActionFind]


async def test_a_page_opened_after_a_search_keeps_the_search_number(openai_responses_impl, mock_inference_api):
    result = await _run_web(
        openai_responses_impl,
        mock_inference_api,
        [{"query": "q"}, {"url": SITES[1]}],
        f"Read {SITES[1]} and <cite:2>.",
        [[(SITES[0], "One"), (SITES[1], "Two")]],
    )

    assert [_listed(text) for text in _tool_messages(mock_inference_api)] == [
        {1: SITES[0], 2: SITES[1]},
        {2: SITES[1]},
    ]
    assert _cited(result) == [(SITES[1], "Two")] * 2


async def test_a_url_the_model_made_up_is_still_removed(openai_responses_impl, mock_inference_api):
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        f"Read {EN_PAGE}",
        [({"url": EN_PAGE}, EN_PAGE, "Influenza vaccine")],
        f"See {MADE_UP} and [this]({MADE_UP}). Source: {EN_PAGE}",
    )

    assert _text(result) == f"See and this. Source: {_link(EN_PAGE, 'en.wikipedia.org')}"
    assert [url for url, _ in _cited(result)] == [EN_PAGE]


@pytest.mark.parametrize("named", [True, False], ids=["user_named_it", "model_picked_it"])
async def test_a_page_that_could_not_be_read_is_no_source(openai_responses_impl, mock_inference_api, named):
    result = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        f"Read {EN_PAGE}" if named else "question",
        [({"url": EN_PAGE}, None, "")],
        f"I could not read it. Source: {EN_PAGE}",
    )

    assert _listed(_tool_messages(mock_inference_api)[0]) == {}
    assert _cited(result) == []
    # The user's own URL stays as written; one the model picked leaves only its domain.
    assert _text(result) == f"I could not read it. Source: {EN_PAGE if named else 'en.wikipedia.org'}"


async def test_a_page_read_in_an_earlier_turn_is_still_cited(
    openai_responses_impl, mock_inference_api, mock_responses_store
):
    question = f"Read {EN_PAGE}"
    turn1 = await _run_reads(
        openai_responses_impl,
        mock_inference_api,
        question,
        [({"url": EN_PAGE}, EN_PAGE, "Influenza vaccine")],
        "Fever <cite:1>.",
    )
    assert _cited(turn1) == [(EN_PAGE, "Influenza vaccine")]

    chain = [OpenAIResponseMessage(role="user", content=question)]
    mock_responses_store.get_response_object.return_value = _stored(turn1, chain, _sent(mock_inference_api))
    _run = _run_web(
        openai_responses_impl,
        mock_inference_api,
        [{"query": "q"}],
        f"Again <cite:1>, also <cite:2>. Source: {EN_PAGE}",
        [[(SITES[0], "One")]],
    )
    turn2 = await _with_previous(_run, openai_responses_impl, mock_inference_api, turn1.id)

    # The search numbers after the page read, as it would have in turn one.
    assert _listed(_tool_messages(mock_inference_api)[-1]) == {2: SITES[0]}
    assert _cited(turn2) == [(EN_PAGE, "Influenza vaccine"), (SITES[0], "One"), (EN_PAGE, "Influenza vaccine")]


async def _with_previous(run, impl, inference_api, previous_response_id: str):
    """Run a prepared _run_web as a follow-up to an earlier response."""
    create = impl.create_openai_response

    async def follow_up(request):
        return await create(request.model_copy(update={"previous_response_id": previous_response_id}))

    impl.create_openai_response = follow_up
    try:
        return await run
    finally:
        impl.create_openai_response = create


def _rewritten(answer: str, registry: CitationRegistry, size: int | None = None) -> tuple[str, list[str]]:
    rewriter = CitationRewriter({}, registry)
    size = size or len(answer)
    sent = "".join(rewriter.feed(answer[i : i + size])[0] for i in range(0, len(answer), size)) + rewriter.finish()[0]
    assert sent == rewriter.text
    return sent, [a.url for a in rewriter.annotations]


@pytest.mark.parametrize(
    "written",
    [
        EN_PAGE,
        EN_PAGE.replace("https://", "http://"),
        EN_PAGE.replace("en.wikipedia.org", "EN.Wikipedia.org"),
        EN_PAGE.replace("?", "/?"),
        EN_PAGE + "#Side_effects",
        EN_PAGE.replace("Influenza_vaccine", "Influenza%5Fvaccine"),
        EN_PAGE.replace("en.wikipedia.org", "en.wikipedia.org:443"),
    ],
)
def test_a_source_is_matched_however_its_url_is_written(written):
    registry = CitationRegistry()
    registry.add_page(EN_PAGE, "Influenza vaccine")
    link = _link(EN_PAGE, "en.wikipedia.org")
    for size in (None, 1, 3):
        assert _rewritten(f"Source: {written}.", registry, size) == (f"Source: {link}.", [EN_PAGE])
        assert _rewritten(f"Is it {written}?", registry, size) == (f"Is it {link}?", [EN_PAGE])
        assert _rewritten(f"See [the page]({written}).", registry, size) == (f"See the page {link}.", [EN_PAGE])


@pytest.mark.parametrize(
    "written",
    [
        EN_PAGE.replace("1390276964", "1"),  # another revision
        EN_PAGE.split("?")[0],
        EN_PAGE.replace("en.", "de."),
        EN_PAGE.replace("Influenza_vaccine", "influenza_vaccine"),
        EN_PAGE.replace("en.wikipedia.org", "en.wikipedia.org:8443"),
        EN_PAGE.replace("https://", "ftp://"),
    ],
)
def test_another_page_is_not_matched(written):
    registry = CitationRegistry()
    registry.add_page(EN_PAGE, "Influenza vaccine")
    assert _rewritten(f"See [the page]({written}).", registry) == ("See the page.", [])


def _given(*messages) -> CitationRegistry:
    registry = CitationRegistry()
    registry.note_given(messages)
    return registry


@pytest.mark.parametrize(
    "answer",
    [
        f"You sent {EN_PAGE}.",
        f"You sent [this page]({EN_PAGE}) and <{EN_PAGE}>.",
        f"Its section ({EN_PAGE}#Side_effects), as asked.",
        f"\u0627\u0644\u0631\u0627\u0628\u0637: {AR_PAGE_READ}",
    ],
)
def test_a_link_to_a_url_the_user_wrote_stays_as_written(answer):
    registry = _given(
        OpenAISystemMessageParam(content="Help page: https://help.example/start."),
        OpenAIUserMessageParam(content=f"Compare ({EN_PAGE}), [ar]({AR_PAGE}) and https://b.example/x."),
    )
    for size in (None, 1, 3):
        assert _rewritten(answer, registry, size) == (answer, [])
    assert _rewritten("Start at https://help.example/start.", registry) == ("Start at https://help.example/start.", [])


def test_a_url_only_an_earlier_answer_wrote_is_not_the_users():
    registry = _given(
        OpenAIUserMessageParam(content="question"), OpenAIAssistantMessageParam(content=f"See {MADE_UP}.")
    )
    assert _rewritten(f"As I said, see {MADE_UP}.", registry) == ("As I said, see.", [])


def test_an_earlier_answer_keeps_its_link_to_a_url_the_user_wrote():
    registry = _given(OpenAIUserMessageParam(content=f"Read {EN_PAGE}"))
    registry.add(SITES[0], "One")
    earlier = OpenAIAssistantMessageParam(content=f"From [your page]({EN_PAGE}), [made up]({MADE_UP}) and {SITES[0]}.")

    shown = registry.with_numbered_links([earlier])[0].content
    assert shown == f"From [your page]({EN_PAGE}), made up and <cite:1>."


# A removed link leaves no empty label or list item: its domain stays as text. Elsewhere it leaves nothing.
@pytest.mark.parametrize(
    "answer,text",
    [
        (f"Fact.\n\nSource: {MADE_UP}", "Fact.\n\nSource: made.up"),
        (f"**Source:** {MADE_UP}.", "**Source:** made.up."),
        (f"{AR_SOURCE} {MADE_UP}", f"{AR_SOURCE} made.up"),
        (f"Source: <{MADE_UP}>", "Source: made.up"),
        (f"Source: ({MADE_UP})", "Source: (made.up)"),
        (f"Source: [{MADE_UP}]({MADE_UP})", "Source: made.up"),
        (
            f"Sources:\n- {MADE_UP}\n- https://www.other.example/a\n1. {MADE_UP}",
            "Sources:\n- made.up\n- other.example\n1. made.up",
        ),
        ("Source: <javascript:alert(1)>", "Source:"),
        (f"Source: [the guide]({MADE_UP})", "Source: the guide"),
        (f"See {MADE_UP} now, or ({MADE_UP}).\n{MADE_UP}", "See now, or.\n"),
        (f"Ratio 3-{MADE_UP}", "Ratio 3-"),
    ],
)
def test_a_removed_link_leaves_no_empty_label(answer, text):
    for size in (None, 1, 3):
        assert _rewritten(answer, CitationRegistry(), size) == (text, [])
