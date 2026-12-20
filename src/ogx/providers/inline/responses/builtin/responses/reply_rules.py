# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

"""Reply rules: a short note at the end of the messages of each inference call, for the products configured.

The caller's product is the `avey.product` baggage member, which only the gateway sets.
"""

from collections.abc import Collection
from typing import Any

from opentelemetry import baggage

from ogx_api import OpenAIChatCompletionContentPartTextParam

PRODUCT_BAGGAGE_KEY = "avey.product"

# Last in the prompt, so it outweighs the language of summaries, tool results and the system prompt before it.
REPLY_RULES = (
    "Reply rules, from the system and not the user:\n"
    "- Reply in the language of the user's latest message, even when earlier context or summaries are in "
    "another language.\n"
    "- If asked to repeat something as many times as possible or to fill the reply, give a short sample and stop."
)


def reply_rules_apply(products: Collection[str]) -> bool:
    """Whether the request in context comes from one of products."""
    return bool(products) and baggage.get_baggage(PRODUCT_BAGGAGE_KEY) in products


def with_reply_rules(messages: list[Any]) -> list[Any]:
    """messages with REPLY_RULES once, at the end of the last user or tool message. Unchanged when there is none.

    It joins that message instead of following it as a system message, which chat templates refuse or move
    when it is not first."""
    for i in range(len(messages) - 1, -1, -1):
        message = messages[i]
        if getattr(message, "role", None) in ("user", "tool"):
            content = message.content
            ruled = (
                f"{content}\n\n{REPLY_RULES}"
                if isinstance(content, str)
                else [*content, OpenAIChatCompletionContentPartTextParam(text=REPLY_RULES)]
            )
            return [*messages[:i], message.model_copy(update={"content": ruled}), *messages[i + 1 :]]
    return messages
