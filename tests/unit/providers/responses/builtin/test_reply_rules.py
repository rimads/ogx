# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import pytest
from opentelemetry import baggage
from opentelemetry import context as otel_context

from ogx.core.stack import replace_env_vars
from ogx.providers.inline.responses.builtin.config import BuiltinResponsesImplConfig
from ogx.providers.inline.responses.builtin.responses.citations import CITATION_INSTRUCTION
from ogx.providers.inline.responses.builtin.responses.reply_rules import (
    PRODUCT_BAGGAGE_KEY,
    REPLY_RULES,
    with_reply_rules,
)
from ogx_api import (
    OpenAIAssistantMessageParam,
    OpenAIChatCompletionContentPartTextParam,
    OpenAISystemMessageParam,
    OpenAIToolMessageParam,
    OpenAIUserMessageParam,
)
from ogx_api.responses.models import CreateResponseRequest
from tests.unit.providers.responses.builtin.test_citations import MODEL, _answer
from tests.unit.providers.responses.builtin.test_citations_replay import SITES, _run_web, _texts_of

_PERSISTENCE = {"responses": {"backend": "sql_default", "table_name": "responses"}}
_RAW = {"persistence": _PERSISTENCE, "reply_rules_products": ["${env.OGX_REPLY_RULES_PRODUCTS:=chat}"]}
# One line of the note, so it is also found in a repr.
_MARK = REPLY_RULES.splitlines()[0]


@pytest.fixture
def product():
    """Sets the caller's product as the gateway's baggage does."""
    tokens = []

    def set_product(name: str) -> None:
        tokens.append(otel_context.attach(baggage.set_baggage(PRODUCT_BAGGAGE_KEY, name)))

    yield set_product
    for token in reversed(tokens):
        otel_context.detach(token)


@pytest.fixture
def chat_rules(openai_responses_impl, product):
    openai_responses_impl.reply_rules_products = frozenset({"chat"})
    product("chat")
    return openai_responses_impl


def _ruled(inference_api) -> list[list[int]]:
    """For each inference call, the indexes of the messages that carry the reply rules."""
    return [
        [i for i, m in enumerate(c.args[0].messages) if _MARK in "\n".join(_texts_of(m.content or ""))]
        for c in inference_api.openai_chat_completion.call_args_list
    ]


async def _ask(impl, inference_api, **request):
    inference_api.openai_chat_completion.side_effect = [_answer("مرحبا")]
    return await impl.create_openai_response(CreateResponseRequest(input="ما هو السكري؟", model=MODEL, **request))


async def test_a_reply_without_tools_ends_with_the_rules(chat_rules, mock_inference_api):
    await _ask(chat_rules, mock_inference_api, instructions="Summary of the chat so far.")

    system, user = mock_inference_api.openai_chat_completion.call_args.args[0].messages
    assert system.content == "Summary of the chat so far."
    assert user.role == "user" and user.content == f"ما هو السكري؟\n\n{REPLY_RULES}"


async def test_each_call_of_a_tool_loop_ends_with_the_rules_once_after_the_citation_instruction(
    chat_rules, mock_inference_api
):
    await _run_web(
        chat_rules,
        mock_inference_api,
        [{"query": "a"}, {"query": "b"}],
        "Done [1].",
        [
            [(SITES[0], "One")],
            [(SITES[1], "Two")],
        ],
    )

    calls = mock_inference_api.openai_chat_completion.call_args_list
    assert len(calls) == 3
    for call, found in zip(calls, _ruled(mock_inference_api), strict=True):
        messages = call.args[0].messages
        assert found == [len(messages) - 1]
        assert _texts_of(messages[-1].content)[-1].count(REPLY_RULES) == 1
    assert [c.args[0].messages[-1].role for c in calls] == ["user", "tool", "tool"]
    assert _texts_of(calls[-1].args[0].messages[-1].content)[-1].endswith(f"{CITATION_INSTRUCTION}\n\n{REPLY_RULES}")


@pytest.mark.parametrize("name", ["api", "chatty", None])
async def test_another_product_gets_no_rules(openai_responses_impl, mock_inference_api, product, name):
    openai_responses_impl.reply_rules_products = frozenset({"chat"})
    if name:
        product(name)

    await _ask(openai_responses_impl, mock_inference_api)

    assert _ruled(mock_inference_api) == [[]]


async def test_no_products_configured_is_off(openai_responses_impl, mock_inference_api, product):
    product("chat")

    await _ask(openai_responses_impl, mock_inference_api)

    assert _ruled(mock_inference_api) == [[]]


async def test_the_rules_are_not_stored_or_returned(chat_rules, mock_inference_api, mock_responses_store):
    result = await _run_web(chat_rules, mock_inference_api, [{"query": "a"}], "Done.", [[(SITES[0], "One")]])

    assert _ruled(mock_inference_api) == [[0], [2]]
    assert mock_responses_store.mock_calls and _MARK not in repr(mock_responses_store.mock_calls)
    assert _MARK not in result.model_dump_json()


def test_the_rules_join_the_last_user_or_tool_message():
    system, user = OpenAISystemMessageParam(content="s"), OpenAIUserMessageParam(content="u")
    answer = OpenAIAssistantMessageParam(content="a")
    parts = OpenAIUserMessageParam(content=[OpenAIChatCompletionContentPartTextParam(text="p")])
    tool = OpenAIToolMessageParam(content="t", tool_call_id="c")

    assert with_reply_rules([system, user, answer])[1].content == f"u\n\n{REPLY_RULES}"
    assert with_reply_rules([user, tool])[1].content == f"t\n\n{REPLY_RULES}"
    assert [p.text for p in with_reply_rules([user, answer, parts])[2].content] == ["p", REPLY_RULES]
    assert with_reply_rules([system, answer]) == [system, answer]
    # Request-only: the messages given keep their content.
    assert (user.content, tool.content, len(parts.content)) == ("u", "t", 1)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, ["chat"]), ("chat,coder", ["chat", "coder"]), (" chat , ", ["chat"]), ("off", ["off"])],
)
def test_products_come_from_the_env_var(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("OGX_REPLY_RULES_PRODUCTS", raising=False)
    else:
        monkeypatch.setenv("OGX_REPLY_RULES_PRODUCTS", value)

    assert BuiltinResponsesImplConfig(**replace_env_vars(_RAW)).reply_rules_products == expected


@pytest.mark.parametrize("entries", [None, [""], [None], [","]])
def test_no_products_by_default_or_from_empty_entries(entries):
    config = BuiltinResponsesImplConfig(
        persistence=_PERSISTENCE, **({"reply_rules_products": entries} if entries else {})
    )

    assert config.reply_rules_products == []
