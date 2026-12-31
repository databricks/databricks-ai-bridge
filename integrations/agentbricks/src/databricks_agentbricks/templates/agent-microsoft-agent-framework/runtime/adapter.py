"""Translate between Agent Bricks invocations and the framework-native agent entrypoint."""

from collections.abc import AsyncGenerator
from typing import Any

from agent.agent import approval_requests, run_agent
from agent.checkpoints import Checkpoints
from agent_framework import AgentResponse, AgentResponseUpdate, Content, ResponseStream

from databricks_agentkit import InvocationContext
from databricks_agentkit.microsoft_agent_framework import message_items
from databricks_agentkit.microsoft_agent_framework.messages import tool_arguments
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


def _agent_input(payload: dict[str, Any], *, recovery: bool = False) -> list[Any]:
    if (resume := payload.get("resume")) is not None:
        if not isinstance(resume, dict):
            raise ValueError("resume must be an object")
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    if recovery:
        return [{"role": "system", "content": _RECOVERY_INSTRUCTION}, *messages]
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
    checkpoints = Checkpoints(
        session_id, actor, context.invocation_id, context.attempt, context.emit
    )
    async with run_agent(
        _agent_input(payload, recovery=recovery),
        session_id=session_id,
        actor=actor,
        model=model if isinstance(model, str) else None,
        resume=payload.get("resume"),
        load_state=checkpoints.load,
        save_state=checkpoints.save,
        invocation_id=context.invocation_id,
        **auth_kwargs,
    ) as stream:
        async for event in _serialize_events(stream):
            await context.emit(event)
            if event.get("type") == "message":
                outputs.append(event["message"])
        response = await stream.get_final_response()

    # run_agent has persisted the pause before the client is told it can resume it.
    if requests := approval_requests(response):
        event = {
            "type": "interrupt",
            "id": _call_id(requests[0]),
            "value": _approval_value(requests),
        }
        await context.emit(event)
        outputs.append(event)

    interrupted = bool(outputs and outputs[-1].get("type") == "interrupt")
    return {
        "output": outputs,
        "status": "interrupted" if interrupted else "completed",
    }


async def _serialize_events(stream: ResponseStream) -> AsyncGenerator[dict, None]:
    """Stream answer text as deltas, and each finished message's items as message events."""
    tool_names: dict[str, str] = {}
    buffered: list[AgentResponseUpdate] = []

    def flush() -> list[dict]:
        if not buffered:
            return []
        messages = AgentResponse.from_updates(buffered).messages
        buffered.clear()
        return [
            {"type": "message", "message": item}
            for message in messages
            for item in message_items(message, tool_names)
        ]

    async for update in stream:
        if not update.contents:
            continue
        if buffered and (update.role, update.message_id) != (
            buffered[-1].role,
            buffered[-1].message_id,
        ):
            for event in flush():
                yield event
        buffered.append(update)
        if update.role in (None, "assistant"):
            for content in update.contents:
                if content.type == "text" and content.text:
                    yield {"type": "delta", "content": content.text, "id": update.message_id}
    for event in flush():
        yield event


def _call_id(request: Content) -> str | None:
    return request.function_call.call_id if request.function_call else request.id


def _approval_value(requests: list[Content]) -> dict:
    return {
        "action_requests": [
            {
                "name": request.function_call.name if request.function_call else None,
                "args": tool_arguments(request.function_call) if request.function_call else {},
                "call_id": _call_id(request),
            }
            for request in requests
        ]
    }
