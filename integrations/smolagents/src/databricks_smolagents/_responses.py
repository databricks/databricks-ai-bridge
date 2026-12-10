"""Map smolagents' Chat Completions-shaped requests to the OpenAI Responses API and back.

`DatabricksModel(api="responses")` uses these to call ``/ai-gateway/mlflow/v1/responses``, where GPT model services
accept function tools while reasoning is on.
"""

from __future__ import annotations

import json
from typing import Any

from smolagents.models import (
    ChatMessage,
    ChatMessageStreamDelta,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    ChatMessageToolCallStreamDelta,
    MessageRole,
)
from smolagents.monitoring import TokenUsage

__all__ = ["to_responses_kwargs", "from_response", "stream_deltas", "stop_at"]

_RENAMED = {"max_tokens": "max_output_tokens", "max_completion_tokens": "max_output_tokens"}
_DROPPED = ("stop", "stream_options", "n", "messages", "tools", "tool_choice", "response_format")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "".join(part.get("text") or "" for part in content or [] if isinstance(part, dict))


def _input_item(message: dict[str, Any]) -> dict[str, Any]:
    role = message.get("role", "user")
    content = message.get("content")
    if role != "user" or isinstance(content, str) or content is None:
        return {"role": role, "content": _text(content)}
    parts: list[dict[str, Any]] = []
    for part in content:
        if part.get("type") == "text":
            parts.append({"type": "input_text", "text": part.get("text") or ""})
        elif part.get("type") == "image_url":
            url = part.get("image_url")
            parts.append(
                {
                    "type": "input_image",
                    "image_url": url.get("url") if isinstance(url, dict) else url,
                }
            )
    return {"role": role, "content": parts}


def _tool(tool: dict[str, Any]) -> dict[str, Any]:
    function = tool.get("function", tool)
    out = {
        "type": "function",
        "name": function["name"],
        "parameters": function.get("parameters") or {},
    }
    if function.get("description"):
        out["description"] = function["description"]
    return out


def _tool_choice(choice: Any) -> Any:
    if isinstance(choice, dict) and "function" in choice:
        return {"type": "function", "name": choice["function"]["name"]}
    return choice


def to_responses_kwargs(completion_kwargs: dict[str, Any]) -> dict[str, Any]:
    """`responses.create` arguments for the kwargs smolagents builds for `chat.completions.create`."""
    kwargs = {key: value for key, value in completion_kwargs.items() if key not in _DROPPED}
    for old, new in _RENAMED.items():
        if old in kwargs:
            kwargs[new] = kwargs.pop(old)
    effort = kwargs.pop(
        "reasoning_effort", None
    )  # Chat Completions spelling; Responses takes `reasoning`
    if effort is not None and "reasoning" not in kwargs:
        kwargs["reasoning"] = {"effort": effort}
    kwargs["input"] = [_input_item(message) for message in completion_kwargs.get("messages") or []]
    if completion_kwargs.get("tools"):
        kwargs["tools"] = [_tool(tool) for tool in completion_kwargs["tools"]]
        if completion_kwargs.get("tool_choice") is not None:
            kwargs["tool_choice"] = _tool_choice(completion_kwargs["tool_choice"])
    response_format = completion_kwargs.get("response_format")
    if isinstance(response_format, dict) and response_format.get("type") == "json_schema":
        schema = response_format.get("json_schema") or {}
        kwargs["text"] = {
            "format": {
                "type": "json_schema",
                "name": schema.get("name", "output"),
                "schema": schema.get("schema", {}),
                "strict": schema.get("strict", False),
            }
        }
    elif isinstance(response_format, dict) and response_format.get("type") == "json_object":
        kwargs["text"] = {"format": {"type": "json_object"}}
    return kwargs


def _items(response: Any) -> list[Any]:
    return list(getattr(response, "output", None) or [])


def from_response(response: Any) -> ChatMessage:
    """A smolagents `ChatMessage` (text, tool calls, token usage) for a Responses API result."""
    if getattr(response, "status", None) == "failed":
        detail = getattr(response, "error", None)
        raise RuntimeError(f"Responses API call failed: {json.dumps(detail, default=str)[:500]}")
    texts, tool_calls = [], []
    for item in _items(response):
        kind = getattr(item, "type", None)
        if kind == "message":
            for part in getattr(item, "content", None) or []:
                if getattr(part, "type", None) == "output_text":
                    texts.append(part.text)
        elif kind == "function_call":
            tool_calls.append(
                ChatMessageToolCall(
                    id=item.call_id,
                    type="function",
                    function=ChatMessageToolCallFunction(name=item.name, arguments=item.arguments),
                )
            )
    usage = getattr(response, "usage", None)
    return ChatMessage(
        role=MessageRole.ASSISTANT,
        content="".join(texts) or None,
        tool_calls=tool_calls or None,
        raw=response,
        token_usage=TokenUsage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
        if usage
        else None,
    )


def stream_deltas(events: Any):
    """smolagents `ChatMessageStreamDelta`s for a stream of Responses API events."""
    for event in events:
        kind = getattr(event, "type", "")
        if kind == "response.output_text.delta":
            yield ChatMessageStreamDelta(content=event.delta)
        elif (
            kind == "response.output_item.added"
            and getattr(event.item, "type", None) == "function_call"
        ):
            yield ChatMessageStreamDelta(
                tool_calls=[
                    ChatMessageToolCallStreamDelta(
                        index=event.output_index,
                        id=event.item.call_id,
                        type="function",
                        function=ChatMessageToolCallFunction(name=event.item.name, arguments=""),
                    )
                ]
            )
        elif kind == "response.function_call_arguments.delta":
            yield ChatMessageStreamDelta(
                tool_calls=[
                    ChatMessageToolCallStreamDelta(
                        index=event.output_index,
                        function=ChatMessageToolCallFunction(name="", arguments=event.delta),
                    )
                ]
            )
        elif kind in (
            "response.completed",
            "response.incomplete",
        ):  # incomplete: e.g. hit max_output_tokens
            usage = getattr(event.response, "usage", None)
            if usage is not None:
                yield ChatMessageStreamDelta(
                    content="",
                    token_usage=TokenUsage(
                        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens
                    ),
                )
        elif kind in ("response.failed", "error"):
            detail = getattr(getattr(event, "response", None), "error", None) or getattr(
                event, "message", ""
            )
            raise RuntimeError(
                f"Responses API stream failed: {json.dumps(detail, default=str)[:500]}"
            )


def stop_at(deltas: Any, stop_sequences: list[str] | None):
    """Stream text up to the first stop sequence, as the non-streaming path trims it (the API has no ``stop``).

    Text that could be the start of a stop sequence split across deltas is held back until it is resolved; tool
    call and usage deltas pass through.
    """
    stops = [s for s in stop_sequences or [] if s]
    if not stops:
        yield from deltas
        return
    hold = max(len(s) for s in stops) - 1
    pending, stopped = "", False
    for delta in deltas:
        if not delta.content:
            yield delta
            continue
        if stopped:
            delta.content = ""
            if delta.tool_calls or delta.token_usage:
                yield delta
            continue
        pending += delta.content
        hits = [pending.find(s) for s in stops if s in pending]
        if hits:
            delta.content, pending, stopped = pending[: min(hits)], "", True
        else:
            cut = len(pending) - hold if hold else len(pending)
            delta.content, pending = pending[: max(cut, 0)], pending[max(cut, 0) :]
        if delta.content or delta.tool_calls or delta.token_usage:
            yield delta
    if pending and not stopped:
        yield ChatMessageStreamDelta(content=pending)
