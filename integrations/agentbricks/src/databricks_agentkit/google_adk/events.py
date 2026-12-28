"""Translate ADK session events into Agent Bricks chat messages and approval contracts.

ADK pauses a tool that needs confirmation by recording an ``adk_request_confirmation`` function call
in the session, and resumes when the next user message answers it with a ``FunctionResponse``. These
helpers map that to the Agent Bricks contract the other templates use: an ``interrupt`` whose
``value.action_requests`` name each paused call by ``call_id``, resumed with
``resume.decisions[{"type": "approve" | "reject", "call_id": ...}]``. A rejection's optional
``message`` reaches the model through :func:`approval_plugin`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from typing import Any

from google.adk.events import Event
from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext
from google.genai import types

# ADK's name for the confirmation request it records when a gated tool is called.
CONFIRMATION_CALL = "adk_request_confirmation"


def chat_messages(event: Event) -> list[dict[str, Any]]:
    """The chat messages one complete ADK event contributes to the transcript.

    Text becomes a ``user`` or ``assistant`` message, a model function call an assistant message with
    ``tool_calls``, and a function response a ``tool`` message. Confirmation bookkeeping (the request,
    the decision, and the placeholder result of a paused call) is left out.
    """
    if event.partial or event.content is None or not event.content.parts:
        return []
    if event.actions and event.actions.requested_tool_confirmations:
        return []
    messages: list[dict[str, Any]] = []
    text = "".join(part.text for part in event.content.parts if part.text and not part.thought)
    if text:
        role = "user" if event.author == "user" else "assistant"
        messages.append({"role": role, "content": text})
    calls = [call for call in event.get_function_calls() if call.name != CONFIRMATION_CALL]
    if calls:
        messages.append(
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"name": call.name, "args": call.args or {}, "id": call.id} for call in calls
                ],
            }
        )
    for response in event.get_function_responses():
        if response.name == CONFIRMATION_CALL:
            continue
        messages.append(
            {
                "role": "tool",
                "name": response.name,
                "content": _tool_output(response.response),
            }
        )
    return messages


def pending_approvals(events: Iterable[Event]) -> list[dict[str, Any]]:
    """The paused tool calls in ``events`` that still need a human decision, oldest first.

    Each is ``{"name", "args", "call_id", "confirmation_id"}``: ``call_id`` is the model's tool call
    id (what clients decide on); ``confirmation_id`` is ADK's request id that the answer goes to.
    """
    events = list(events)
    answered = {
        response.id
        for event in events
        for response in event.get_function_responses()
        if response.name == CONFIRMATION_CALL
    }
    pending = []
    for event in events:
        for call in event.get_function_calls():
            if call.name != CONFIRMATION_CALL or call.id in answered:
                continue
            original = (call.args or {}).get("originalFunctionCall") or {}
            pending.append(
                {
                    "name": original.get("name"),
                    "args": original.get("args") or {},
                    "call_id": original.get("id"),
                    "confirmation_id": call.id,
                }
            )
    return pending


def approval_interrupt(pending: list[dict[str, Any]]) -> dict[str, Any]:
    """The Agent Bricks ``interrupt`` event for paused calls from :func:`pending_approvals`."""
    return {
        "type": "interrupt",
        "id": pending[0]["call_id"],
        "value": {
            "action_requests": [
                {"name": item["name"], "args": item["args"], "call_id": item["call_id"]}
                for item in pending
            ]
        },
    }


def approval_message(pending: list[dict[str, Any]], resume: dict[str, Any]) -> types.Content:
    """The ADK message that answers every paused call with the client's decisions.

    ``resume`` is ``{"decisions": [{"type": "approve" | "reject", "call_id": ...}]}`` with exactly one
    decision per paused call; a rejection may add a string ``message``. Raises ``ValueError`` before answering any call if the batch is invalid.
    """
    decisions = resume.get("decisions")
    if not isinstance(decisions, list) or not decisions or len(decisions) != len(pending):
        raise ValueError("Provide exactly one decision for each pending tool call.")
    by_call = {item["call_id"]: item for item in pending}
    seen: set[str] = set()
    parts = []
    for decision in decisions:
        if (
            not isinstance(decision, dict)
            or decision.get("type") not in ("approve", "reject")
            or ("message" in decision and not isinstance(decision["message"], str))
            or not isinstance(decision.get("call_id"), str)
            or decision.get("call_id") not in by_call
            or decision.get("call_id") in seen
        ):
            raise ValueError("Invalid approval decision or mismatched pending tool call.")
        seen.add(decision["call_id"])
        response: dict[str, Any] = {"confirmed": decision["type"] == "approve"}
        if decision["type"] == "reject" and decision.get("message"):
            # ADK keeps the payload on the ToolConfirmation; approval_plugin() hands it to the model.
            response["payload"] = {"message": decision["message"]}
        parts.append(
            types.Part(
                function_response=types.FunctionResponse(
                    id=by_call[decision["call_id"]]["confirmation_id"],
                    name=CONFIRMATION_CALL,
                    response=response,
                )
            )
        )
    return types.Content(role="user", parts=parts)


class ApprovalPlugin(BasePlugin):
    """An ADK plugin that adds a rejection's ``message`` to the rejected tool's result.

    ADK answers a rejected call with a fixed ``{"error": "This tool call is rejected."}``; this keeps
    the reason the client gave so the model sees it.
    """

    def __init__(self) -> None:
        super().__init__(name="agentbricks_approval")

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        confirmation = tool_context.tool_confirmation
        if confirmation is None or confirmation.confirmed:
            return None
        payload = confirmation.payload
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, str) or not message:
            return None
        base = result if isinstance(result, dict) else {"error": "This tool call is rejected."}
        return {**base, "message": message}


def approval_plugin() -> ApprovalPlugin:
    """The ADK plugin that passes rejection messages to the model; pass it in ``App(plugins=[...])``."""
    return ApprovalPlugin()


def _tool_output(response: Any) -> str:
    # ADK wraps a plain tool return value as {"result": value}.
    if isinstance(response, dict) and set(response) == {"result"}:
        response = response["result"]
    if isinstance(response, str):
        return response
    try:
        return json.dumps(response, default=str)
    except (TypeError, ValueError):
        return str(response)
