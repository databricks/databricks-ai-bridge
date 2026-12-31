"""Translate between Agent Bricks invocations and the framework-native agent entrypoint."""

from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from agent.agent import run_agent
from google.adk.events import Event

from databricks_agentkit import InvocationContext
from databricks_agentkit.google_adk import approval_interrupt, chat_messages, pending_approvals
from databricks_agentkit.runtime.auth import AuthError

_RECOVERY_INSTRUCTION = (
    "This is a recovery attempt after a previous worker stopped before completing this invocation. "
    "Continue the same task, but assume some tool calls or external side effects may already have "
    "completed or may still be in progress. Check current state before repeating side effects and "
    "avoid duplicate actions when possible."
)


def _payload(value: Any) -> dict[str, Any]:
    if isinstance(value, list):
        return {"messages": value}
    if not isinstance(value, dict):
        raise ValueError("input must be a message list or an object")
    return value


def _session_id(context: InvocationContext) -> str:
    value = context.session_id
    if not isinstance(value, str) or not value:
        raise ValueError("session_id must be provided as a top-level invocation field")
    return value


def _actor(payload: dict[str, Any], session_id: str) -> str:
    value = payload.get("actor") or session_id
    if not isinstance(value, str) or not value:
        raise ValueError("actor must be a non-empty string")
    return value


def _messages(payload: dict[str, Any], *, recovery: bool = False) -> list[Any]:
    if (resume := payload.get("resume")) is not None:
        if not isinstance(resume, dict):
            raise ValueError("resume must be an object")
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if recovery:
        # ADK takes one user message per turn; the instruction rides along as an extra text part.
        return [{"role": "developer", "content": _RECOVERY_INSTRUCTION}, *messages]
    return messages


async def invoke(value: Any, context: InvocationContext) -> dict:
    return await _invoke_agent(_payload(value), context)


async def recover(value: Any, context: InvocationContext) -> dict:
    return await _invoke_agent(_payload(value), context, recovery=True)


async def _invoke_agent(
    payload: dict[str, Any],
    context: InvocationContext,
    *,
    recovery: bool = False,
) -> dict:
    session_id = _session_id(context)
    actor = _actor(payload, session_id)
    auth = getattr(context, "request_auth", None)
    user_auth = auth is not None
    if user_auth and recovery:
        raise AuthError(
            "MCP_USER_AUTH_BACKGROUND_UNSUPPORTED",
            "Request-user invocations cannot be recovered in the background.",
            400,
        )
    if auth and payload.get("actor"):
        actor = auth.namespace("actor", actor)
    auth_kwargs = {"workspace_client_for": auth.client_for} if user_auth else {}
    model = payload.get("model")
    outputs = []
    events: list[Event] = []
    async with run_agent(
        _messages(payload, recovery=recovery),
        session_id=session_id,
        actor=actor,
        model=model if isinstance(model, str) else None,
        resume=payload.get("resume"),
        **auth_kwargs,
    ) as stream:
        async for event in _serialize_events(stream, events):
            await context.emit(event)
            if event.get("type") == "message":
                outputs.append(event["message"])

    # The session service has stored the pause before the client is told it can resume it.
    if pending := pending_approvals(events):
        event = approval_interrupt(pending)
        await context.emit(event)
        outputs.append(event)

    interrupted = bool(outputs and outputs[-1].get("type") == "interrupt")
    return {
        "output": outputs,
        "status": "interrupted" if interrupted else "completed",
    }


async def _serialize_events(
    stream: AsyncIterator[Event], seen: list[Event]
) -> AsyncGenerator[dict, None]:
    async for event in stream:
        if event.partial:
            # Streamed text chunks; the complete event that follows carries the whole message.
            text = "".join(
                part.text
                for part in (event.content.parts if event.content else None) or []
                if part.text and not part.thought
            )
            if text:
                yield {"type": "delta", "content": text, "id": event.id}
            continue
        seen.append(event)
        for message in chat_messages(event):
            yield {"type": "message", "message": message}
