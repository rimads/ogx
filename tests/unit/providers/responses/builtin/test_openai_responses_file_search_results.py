# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""What a caller and the model see of a file_search: the names of the files found, and a search that failed."""

import pytest

from ogx.core.access_control.access_control import AccessDeniedError
from ogx_api.common.errors import VectorStoreNotFoundError
from ogx_api.openai_responses import (
    OpenAIResponseInputToolFileSearch,
    OpenAIResponseObject,
    OpenAIResponseOutputMessageFileSearchToolCall,
)
from ogx_api.responses.models import CreateResponseRequest, ResponseItemInclude
from ogx_api.vector_io import VectorStoreContent, VectorStoreSearchResponse, VectorStoreSearchResponsePage
from tests.unit.providers.responses.builtin.test_openai_responses_helpers import fake_stream

SEARCH_FAILED = (
    "Failed to search the files because of an error. This does not mean that the files hold no matching content."
)


def _result(file_id="file-abc123", filename="climate.pdf", attributes=None) -> VectorStoreSearchResponse:
    return VectorStoreSearchResponse(
        file_id=file_id,
        filename=filename,
        score=0.9,
        attributes=attributes,
        content=[VectorStoreContent(type="text", text="Greenhouse gases trap heat.")],
    )


def _serve(mock_vector_io_api, stores: dict[str, list[VectorStoreSearchResponse] | Exception]) -> None:
    async def search(vector_store_id, request):
        outcome = stores[vector_store_id]
        if isinstance(outcome, Exception):
            raise outcome
        return VectorStoreSearchResponsePage(search_query=[request.query], has_more=False, data=outcome)

    mock_vector_io_api.openai_search_vector_store.side_effect = search


@pytest.fixture(params=[False, True], ids=["not_streamed", "streamed"])
def ask(request, openai_responses_impl, mock_inference_api, mock_vector_io_api):
    """Run a response that searches the given stores. Returns it, its file_search_call and what the model was told."""

    async def _ask(
        stores: dict[str, list[VectorStoreSearchResponse] | Exception], **tool_options
    ) -> tuple[OpenAIResponseObject, OpenAIResponseOutputMessageFileSearchToolCall, str]:
        _serve(mock_vector_io_api, stores)
        mock_inference_api.openai_chat_completion.side_effect = [
            fake_stream("file_search_tool_call_completion.yaml"),
            fake_stream(),
        ]
        response = await openai_responses_impl.create_openai_response(
            CreateResponseRequest(
                input="What is global warming?",
                model="ollama/llama3.2:3b",
                tools=[OpenAIResponseInputToolFileSearch(vector_store_ids=list(stores), **tool_options)],
                include=[ResponseItemInclude.file_search_call_results],
                stream=request.param,
            )
        )
        if request.param:
            events = [event async for event in response]
            response = events[-1].response
            done = [event.item for event in events if event.type == "response.output_item.done"]
            assert done[0] == response.output[0]

        call = response.output[0]
        assert isinstance(call, OpenAIResponseOutputMessageFileSearchToolCall)
        tool_message = mock_inference_api.openai_chat_completion.call_args_list[1].args[0].messages[-1]
        assert tool_message.role == "tool"
        content = tool_message.content
        return response, call, content if isinstance(content, str) else "\n".join(part.text for part in content)

    return _ask


@pytest.mark.parametrize(
    "result, filename",
    [
        (_result(), "climate.pdf"),
        (_result(filename="", attributes={"filename": "climate.pdf"}), "climate.pdf"),
        (_result(filename=""), "unknown"),
    ],
    ids=["named", "named_in_attributes", "no_name_known"],
)
async def test_results_hold_the_name_of_the_file(ask, result, filename):
    _, call, _ = await ask({"vs_1": [result]})

    assert call.status == "completed"
    assert [(r.file_id, r.filename) for r in call.results] == [("file-abc123", filename)]


@pytest.mark.parametrize(
    "error",
    [
        VectorStoreNotFoundError("vs_1"),
        AccessDeniedError("read", None, None),
        ConnectionError("Cannot connect to host vectors.internal.example:5432"),
    ],
    ids=["missing", "not_allowed", "broken"],
)
async def test_search_fails_when_every_store_fails(ask, error):
    response, call, told = await ask({"vs_1": error, "vs_2": ConnectionError("vectors.internal.example timed out")})

    assert response.status == "completed"
    assert call.status == "failed"
    assert call.results is None
    # The same words whatever the cause, so they cannot tell a missing store from someone else's.
    assert told == SEARCH_FAILED
    assert "vectors.internal.example" not in response.model_dump_json()


async def test_search_completes_when_only_some_stores_fail(ask):
    _, call, told = await ask({"vs_1": ConnectionError("unreachable"), "vs_2": [_result()]})

    assert call.status == "completed"
    assert [r.file_id for r in call.results] == ["file-abc123"]
    assert "found 1 chunks" in told


@pytest.mark.parametrize(
    "stores",
    [{"vs_1": []}, {"vs_1": ConnectionError("unreachable"), "vs_2": []}, {}],
    ids=["empty_store", "empty_and_broken_store", "no_store"],
)
async def test_search_that_finds_nothing_completes(ask, stores):
    _, call, told = await ask(stores)

    assert call.status == "completed"
    assert call.results == []
    assert "found 0 chunks" in told


@pytest.mark.parametrize(
    "options, searched_with", [({"max_num_results": None}, 10), ({}, 10), ({"max_num_results": 3}, 3)]
)
async def test_search_takes_the_default_number_of_results_for_a_null_one(
    ask, mock_vector_io_api, options, searched_with
):
    _, call, _ = await ask({"vs_1": [_result()]}, **options)

    assert call.status == "completed"
    assert [r.file_id for r in call.results] == ["file-abc123"]
    request = mock_vector_io_api.openai_search_vector_store.call_args.kwargs["request"]
    assert request.max_num_results == searched_with
