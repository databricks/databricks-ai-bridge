"""Translate between Agent Bricks invocations and the framework-native agent entrypoint."""

import os
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from agent import agent as agent_module
from agent.agent import recovery_input, run_agent
from langchain.messages import AIMessageChunk
from langgraph.types import Command

from databricks_agentkit import InvocationContext
from databricks_agentkit.langgraph.messages import delta_contents, message_items
from databricks_agentkit.langgraph.responses import checkpointed_messages
from databricks_agentkit.langgraph.session_store import thread_config
from databricks_agentkit.runtime.auth import AuthError


def configure_caller_scope(app) -> None:
    """Require SDK support only for projects opting in to caller scoping."""
    value = os.getenv("AGENTBRICKS_LANGGRAPH_CALLER_SCOPE", "false").strip().lower()
    if value == "false":
        return
    if value != "true":
        raise ValueError("AGENTBRICKS_LANGGRAPH_CALLER_SCOPE must be true or false")
    if not hasattr(app, "enable_caller_scope") or not hasattr(app, "caller_scope"):
        raise RuntimeError(
            "Caller scope requires a databricks-agentbricks SDK with "
            "DurableAgentServer.enable_caller_scope(). Upgrade the SDK before enabling it."
        )
    app.enable_caller_scope()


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


def _invocation_actor(payload: dict[str, Any], context: InvocationContext, session_id: str) -> str:
    if getattr(context, "caller_scoped", False):
        if not context.caller_id:
            raise AuthError("CALLER_REQUIRED", "Missing saved Apps caller identity")
        return context.caller_id
    actor = _actor(payload, session_id)
    auth = getattr(context, "request_auth", None)
    return auth.namespace("actor", actor) if auth and payload.get("actor") else actor


def _agent_input(payload: dict[str, Any]) -> Any:
    if (resume := payload.get("resume")) is not None:
        return Command(resume=resume)
    messages = payload.get("messages") or []
    if not isinstance(messages, list):
        raise ValueError("messages must be a list")
    return {"messages": messages}


async def invoke(value: Any, context: InvocationContext) -> dict:
    payload = _payload(value)
    return await _invoke_agent(_agent_input(payload), payload, context)


async def recover(value: Any, context: InvocationContext) -> dict:
    payload = _payload(value)
    if getattr(context, "request_auth", None) is not None:
        raise AuthError(
            "MCP_USER_AUTH_BACKGROUND_UNSUPPORTED",
            "Request-user invocations cannot be recovered in the background.",
            400,
        )
    session_id = _session_id(context)
    actor = _invocation_actor(payload, context, session_id)
    agent_input = await recovery_input(
        _agent_input(payload),
        session_id=session_id,
        actor=actor,
        invocation_id=context.invocation_id,
    )
    return await _invoke_agent(agent_input, payload, context)


async def _invoke_agent(
    agent_input: Any,
    payload: dict[str, Any],
    context: InvocationContext,
) -> dict:
    session_id = _session_id(context)
    actor = _invocation_actor(payload, context, session_id)
    auth = getattr(context, "request_auth", None)
    user_auth = auth is not None
    run_kwargs = {"workspace_client_for": auth.client_for} if user_auth else {}
    model = payload.get("model")
    model = model if isinstance(model, str) else None
    outputs = []
    if agent_input is None:
        graph = await agent_module.create_agent_graph(actor, model, **run_kwargs)
        outputs = [
            {"type": "message", "message": item}
            for message in await checkpointed_messages(
                graph, thread_config(session_id, actor), context.invocation_id
            )
            for item in message_items(message)
        ]
        run_kwargs["graph"] = graph
    async for event in _serialize_events(
        run_agent(
            agent_input,
            session_id=session_id,
            actor=actor,
            model=model,
            invocation_id=context.invocation_id,
            **run_kwargs,
        )
    ):
        await context.emit(event)
        if event.get("type") in ("message", "interrupt"):
            outputs.append(event)

    interrupted = bool(outputs and outputs[-1].get("type") == "interrupt")
    return {
        "output": [event["message"] if event["type"] == "message" else event for event in outputs],
        "status": "interrupted" if interrupted else "completed",
    }


async def _serialize_events(async_stream: AsyncIterator[Any]) -> AsyncGenerator[dict, None]:
    async for mode, payload in async_stream:
        if mode == "updates":
            if interrupts := payload.get("__interrupt__"):
                for item in interrupts:
                    yield {"type": "interrupt", "id": item.id, "value": item.value}
                continue
            for node_data in payload.values():
                messages = node_data.get("messages", []) if isinstance(node_data, dict) else []
                for message in messages:
                    # Claude reasoning comes out as its own item, before the answer message.
                    for item in message_items(message):
                        yield {"type": "message", "message": item}
        elif mode == "messages":
            try:
                chunk = payload[0]
                if isinstance(chunk, AIMessageChunk):
                    for content in delta_contents(chunk.content):
                        yield {"type": "delta", "content": content, "id": chunk.id}
            except (KeyError, IndexError, TypeError):
                continue
