"""Agent Framework messages as the role/content items Agent Bricks clients read.

``message_items(message)`` turns one ``Message`` into the items an invocation returns and the chat
app replays: reasoning (summary text only, never signatures), answer text, tool calls, and tool
results. Approval requests and responses are framework control state and produce no items.
"""

from __future__ import annotations

import json
from typing import Any

from agent_framework import Content, Message


def message_items(
    message: Message, tool_names: dict[str, str] | None = None
) -> list[dict[str, Any]]:
    """Client-facing items for ``message``: its reasoning first, then text and tools in order.

    A streamed reply stores its reasoning last (it arrives on the finishing chunk), but the chat
    app shows a reply the way the model wrote it: reasoning, answer text, then the tool calls. Text
    must come before a tool call, or the app closes the streamed reply at the tool call and shows
    the text again after it.

    ``tool_names`` maps call ids to tool names; pass one dict across a transcript so a tool result
    is labeled with the tool that produced it.
    """
    names = {} if tool_names is None else tool_names
    role = str(message.role or "assistant")
    items: list[dict[str, Any]] = [
        {"role": "assistant", "content": reasoning}
        for content in message.contents
        if content.type == "text_reasoning" and (reasoning := reasoning_parts(content))
    ]
    texts: list[str] = []

    def flush_text() -> None:
        if texts:
            items.append({"role": role, "content": "".join(texts)})
            texts.clear()

    for content in message.contents:
        if content.type == "text" and content.text:
            texts.append(content.text)
            continue
        if content.type in ("function_call", "function_result"):
            flush_text()
        if content.type == "function_call":
            names[str(content.call_id)] = content.name or ""
            items.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": content.name, "args": tool_arguments(content)}],
                }
            )
        elif content.type == "function_result":
            items.append(
                {
                    "role": "tool",
                    "name": names.get(str(content.call_id)),
                    "content": result_text(content),
                }
            )
    flush_text()
    return items


def reasoning_parts(content: Content) -> list[dict[str, Any]]:
    """Readable reasoning from a ``text_reasoning`` content, without signatures."""
    texts: list[str] = []
    if content.protected_data:
        try:
            details = json.loads(content.protected_data)
        except (TypeError, ValueError):
            details = []
        for detail in details if isinstance(details, list) else []:
            if isinstance(detail, dict) and detail.get("type") == "reasoning":
                texts.extend(
                    summary.get("text") or ""
                    for summary in detail.get("summary") or []
                    if isinstance(summary, dict)
                )
    elif content.text:
        texts.append(content.text)
    text = "".join(texts)
    if not text:
        return []
    return [{"type": "reasoning", "summary": [{"type": "summary_text", "text": text}]}]


def tool_arguments(content: Content) -> Any:
    try:
        return content.parse_arguments() or {}
    except Exception:  # noqa: BLE001 - show unparsable arguments as they are
        return {"arguments": content.arguments}


def result_text(content: Content) -> str:
    if content.items:
        return "\n".join(item.text or "" for item in content.items if item.type == "text")
    return "" if content.result is None else str(content.result)
