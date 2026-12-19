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
    """Client-facing items for ``message``, in order.

    ``tool_names`` maps call ids to tool names; pass one dict across a transcript so a tool result
    is labeled with the tool that produced it.
    """
    names = {} if tool_names is None else tool_names
    role = str(message.role or "assistant")
    items: list[dict[str, Any]] = []
    texts: list[str] = []
    for content in message.contents:
        if content.type == "text" and content.text:
            texts.append(content.text)
        elif content.type == "text_reasoning":
            if reasoning := reasoning_parts(content):
                items.append({"role": "assistant", "content": reasoning})
        elif content.type == "function_call":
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
    if texts:
        items.append({"role": role, "content": "".join(texts)})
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
