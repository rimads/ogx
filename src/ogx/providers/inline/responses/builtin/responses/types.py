# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from openai.types.chat import ChatCompletionToolParam
from pydantic import BaseModel, ConfigDict

from ogx_api import (
    InvalidParameterError,
    OpenAIAssistantMessageParam,
    OpenAIChatCompletionToolCall,
    OpenAIFinishReason,
    OpenAIMessageParam,
    OpenAIResponseFormatParam,
    OpenAIResponseInput,
    OpenAIResponseInputTool,
    OpenAIResponseInputToolChoice,
    OpenAIResponseInputToolFileSearch,
    OpenAIResponseInputToolFunction,
    OpenAIResponseInputToolMCP,
    OpenAIResponseInputToolNamespace,
    OpenAIResponseInputToolWebSearch,
    OpenAIResponseMCPApprovalRequest,
    OpenAIResponseMCPApprovalResponse,
    OpenAIResponseObject,
    OpenAIResponseObjectStream,
    OpenAIResponseOutput,
    OpenAIResponseOutputMessageMCPListTools,
    OpenAIResponseTool,
    OpenAIResponseToolMCP,
    OpenAITokenLogProb,
)

from .citations import Annotation, CitationRegistry


class AssistantMessageWithReasoning(OpenAIAssistantMessageParam):
    """Internal type for passing reasoning content between the Responses
    layer and providers. NOT part of the public API.

    The Responses layer creates this when converting input ReasoningItems
    to CC messages. Providers check isinstance(msg, AssistantMessageWithReasoning)
    and map reasoning_content to their own CC format (e.g. 'reasoning' for Ollama/vLLM).
    """

    reasoning_content: str | None = None


class ResolvedApproval(BaseModel):
    """An approval response paired with the approval request it answers."""

    request: OpenAIResponseMCPApprovalRequest
    response: OpenAIResponseMCPApprovalResponse


def _is_model_output(item: Any) -> bool:
    item_type = getattr(item, "type", None) or ""
    return item_type.endswith("_call") or (item_type == "message" and getattr(item, "role", None) == "assistant")


def resolve_approval_responses(
    new_input: list[OpenAIResponseInput],
    history: Sequence[Any],
    tools: Sequence[OpenAIResponseInputTool] | None,
) -> list[ResolvedApproval]:
    """Pair each approval response in new_input that is still to act on with its request from history.

    A response followed by model output in the same input was acted on in an earlier turn and is left out.
    """
    pending: dict[str, OpenAIResponseMCPApprovalResponse] = {}
    for index, item in enumerate(new_input):
        if isinstance(item, OpenAIResponseMCPApprovalResponse) and not any(
            _is_model_output(later) for later in new_input[index + 1 :]
        ):
            pending[item.approval_request_id] = item
    if not pending:
        return []
    requests = {item.id: item for item in history if isinstance(item, OpenAIResponseMCPApprovalRequest)}
    mcp_labels = {tool.server_label for tool in tools or [] if tool.type == "mcp"}
    resolved = []
    for request_id, response in pending.items():
        request = requests.get(request_id)
        if request is None:
            raise InvalidParameterError(
                "input",
                request_id,
                "No mcp_approval_request with this id was found for the mcp_approval_response.",
            )
        if response.approve and request.server_label not in mcp_labels:
            raise InvalidParameterError(
                "tools",
                request.server_label,
                "The approved call needs this MCP server in tools; send the same tools as the request "
                "that asked for approval.",
            )
        resolved.append(ResolvedApproval(request=request, response=response))
    return resolved


class ToolExecutionResult(BaseModel):
    """Result of streaming tool execution."""

    stream_event: OpenAIResponseObjectStream | None = None
    sequence_number: int
    final_output_message: OpenAIResponseOutput | None = None
    final_input_message: OpenAIMessageParam | None = None
    citation_files: dict[str, str] | None = None


@dataclass
class StreamedReasoning:
    """A reasoning item as it streams: its place in the output and the text so far."""

    item_id: str
    output_index: int
    text: list[str] = field(default_factory=list)


@dataclass
class ChatCompletionResult:
    """Result of processing streaming chat completion chunks."""

    response_id: str
    content: list[str]
    tool_calls: dict[int, OpenAIChatCompletionToolCall]
    created: int
    model: str
    finish_reason: OpenAIFinishReason
    message_item_id: str  # For streaming events
    tool_call_item_ids: dict[int, str]  # For streaming events
    content_part_emitted: bool  # Tracking state
    logprobs: list[OpenAITokenLogProb] | None = None
    service_tier: str | None = None  # The actual service tier used (may differ from input)
    reasoning_content: str | None = None
    # content after citation rewriting
    output_text: str = ""
    annotations: list[Annotation] = field(default_factory=list)
    # Argument events of server-side tool calls by tool call index, sent only if the call runs
    held_argument_events: dict[int, list[OpenAIResponseObjectStream]] = field(default_factory=dict)
    # Reasoning items in the order they were announced
    reasoning_items: list[StreamedReasoning] = field(default_factory=list)
    # The message's place in the output, None when it was never announced
    message_output_index: int | None = None
    # Places in the output of the function calls announced to the client, by tool call index
    function_call_output_indexes: dict[int, int] = field(default_factory=dict)

    @property
    def content_text(self) -> str:
        """Get joined content as string."""
        return "".join(self.content)

    @property
    def has_tool_calls(self) -> bool:
        """Check if there are any tool calls."""
        return bool(self.tool_calls)


class ToolContext(BaseModel):
    """Holds information about tools from this and (if relevant)
    previous response in order to facilitate reuse of previous
    listings where appropriate."""

    # tools argument passed into current request:
    current_tools: list[OpenAIResponseInputTool]
    # reconstructed map of tool -> mcp server from previous response:
    previous_tools: dict[str, OpenAIResponseInputToolMCP]
    # reusable mcp-list-tools objects from previous response:
    previous_tool_listings: list[OpenAIResponseOutputMessageMCPListTools]
    # tool arguments from current request that still need to be processed:
    tools_to_process: list[OpenAIResponseInputTool]

    def __init__(
        self,
        current_tools: list[OpenAIResponseInputTool] | None,
    ):
        super().__init__(
            current_tools=current_tools or [],
            previous_tools={},
            previous_tool_listings=[],
            tools_to_process=current_tools or [],
        )

    def recover_tools_from_previous_response(
        self,
        previous_response: OpenAIResponseObject,
    ):
        """Determine which mcp_list_tools objects from previous response we can reuse."""

        if self.current_tools and previous_response.tools:
            previous_tools_by_label: dict[str, OpenAIResponseToolMCP] = {}
            for tool in previous_response.tools:
                if isinstance(tool, OpenAIResponseToolMCP):
                    previous_tools_by_label[tool.server_label] = tool
            # collect tool definitions which are the same in current and previous requests:
            tools_to_process: list[OpenAIResponseInputTool] = []
            matched: dict[str, OpenAIResponseInputToolMCP] = {}
            # Mypy confuses OpenAIResponseInputTool (Input union) with OpenAIResponseTool (output union)
            # which differ only in MCP type (InputToolMCP vs ToolMCP). Code is correct.
            for tool in cast(list[OpenAIResponseInputTool], self.current_tools):  # type: ignore[assignment]
                if isinstance(tool, OpenAIResponseInputToolMCP) and tool.server_label in previous_tools_by_label:
                    previous_tool = previous_tools_by_label[tool.server_label]
                    if previous_tool.allowed_tools == tool.allowed_tools:
                        matched[tool.server_label] = tool
                    else:
                        tools_to_process.append(tool)  # type: ignore[arg-type]
                else:
                    tools_to_process.append(tool)  # type: ignore[arg-type]
            # tools that are not the same or were not previously defined need to be processed:
            self.tools_to_process = tools_to_process
            # for all matched definitions, get the mcp_list_tools objects from the previous output:
            self.previous_tool_listings = [
                obj for obj in previous_response.output if obj.type == "mcp_list_tools" and obj.server_label in matched
            ]
            # reconstruct the tool to server mappings that can be reused:
            for listing in self.previous_tool_listings:
                # listing is OpenAIResponseOutputMessageMCPListTools which has tools: list[MCPListToolsTool]
                definition = matched[listing.server_label]
                for mcp_tool in listing.tools:
                    # mcp_tool is MCPListToolsTool which has a name: str field
                    self.previous_tools[mcp_tool.name] = definition

    def available_tools(self) -> list[OpenAIResponseTool]:
        if not self.current_tools:
            return []

        def convert_tool(tool: OpenAIResponseInputTool) -> OpenAIResponseTool:
            if isinstance(tool, OpenAIResponseInputToolWebSearch):
                return tool
            if isinstance(tool, OpenAIResponseInputToolFileSearch):
                return tool
            if isinstance(tool, OpenAIResponseInputToolFunction):
                return tool
            if isinstance(tool, OpenAIResponseInputToolMCP):
                return OpenAIResponseToolMCP(
                    server_label=tool.server_label,
                    allowed_tools=tool.allowed_tools,
                )
            # Exhaustive check - all tool types should be handled above
            raise AssertionError(f"Unexpected tool type: {type(tool)}")

        # Namespaced tools are accepted on the wire but flattened to their
        # function tools here: the response tools echo only knows about
        # function tools (the model itself sees them under qualified names).
        flat_tools: list[OpenAIResponseInputTool] = []
        for tool in self.current_tools:
            if isinstance(tool, OpenAIResponseInputToolNamespace):
                flat_tools.extend(tool.tools)
            else:
                flat_tools.append(tool)

        return [convert_tool(tool) for tool in flat_tools]


class ChatCompletionContext(BaseModel):
    """Holds the accumulated state for a chat completion request within a response turn."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: str
    messages: list[OpenAIMessageParam]
    response_tools: list[OpenAIResponseInputTool] | None = None
    chat_tools: list[ChatCompletionToolParam] | None = None
    temperature: float | None
    top_p: float | None
    frequency_penalty: float | None = None
    response_format: OpenAIResponseFormatParam
    tool_context: ToolContext | None
    tool_choice: OpenAIResponseInputToolChoice | None = None
    extra_body: dict | None = None
    # Approval responses this request acts on before its first inference call
    resolved_approvals: list[ResolvedApproval] = []
    # None when web citations are off
    citations: CitationRegistry | None = None

    def __init__(
        self,
        model: str,
        messages: list[OpenAIMessageParam],
        response_tools: list[OpenAIResponseInputTool] | None,
        temperature: float | None,
        top_p: float | None,
        response_format: OpenAIResponseFormatParam,
        tool_context: ToolContext,
        tool_choice: OpenAIResponseInputToolChoice | None = None,
        frequency_penalty: float | None = None,
        extra_body: dict | None = None,
        citations: CitationRegistry | None = None,
        resolved_approvals: list[ResolvedApproval] | None = None,
    ):
        super().__init__(
            model=model,
            messages=messages,
            response_tools=response_tools,
            temperature=temperature,
            top_p=top_p,
            frequency_penalty=frequency_penalty,
            response_format=response_format,
            tool_context=tool_context,
            tool_choice=tool_choice,
            extra_body=extra_body,
            citations=citations,
            resolved_approvals=resolved_approvals or [],
        )

    def available_tools(self) -> list[OpenAIResponseTool]:
        if not self.tool_context:
            return []
        return self.tool_context.available_tools()
