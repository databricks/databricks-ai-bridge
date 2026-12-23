"""Translate the managed invocation protocol to one Claude turn."""

import asyncio

from agent.agent import MODEL, run_agent
from databricks_agentkit import InvocationContext
from databricks_agentkit.claude import Conversation, turn_error
from databricks_agentkit.runtime.store import RuntimeStore


def _question(value) -> str:
    payload = {"messages": value} if isinstance(value, list) else value
    if not isinstance(payload, dict) or set(payload) - {"messages", "model", "resume"}:
        raise ValueError("Expected a messages array or an object containing messages.")
    if payload.get("resume") is not None or payload.get("model", MODEL) != MODEL:
        raise ValueError("Claude does not support approvals, resume or model overrides.")
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) != 1 or not isinstance(messages[0], dict):
        raise ValueError("Send one user message per invocation.")
    message = messages[0]
    text = message.get("content")
    if (
        set(message) != {"role", "content"}
        or message["role"] != "user"
        or not isinstance(text, str)
        or not text.strip()
        or len(text) > 16_384
    ):
        raise ValueError("Expected a nonempty user text message of at most 16384 characters.")
    return text


async def invoke(value, context: InvocationContext, *, runtime_store: RuntimeStore) -> dict:
    if context.is_recovery or not context.request_auth or not context.session_id:
        raise ValueError("Claude requires a new authenticated turn with a session_id.")
    question = _question(value)

    async def emit_delta(text):
        await context.emit({"type": "delta", "content": text})

    try:
        answer = await asyncio.wait_for(
            run_agent(
                question,
                conversation=Conversation(
                    session_id=context.session_id,
                    actor_id=context.request_auth.namespace("actor", "claude"),
                    invocation_id=context.request_auth.namespace("invocation", context.invocation_id),
                    runtime_store=runtime_store,
                ),
                workspace=context.request_auth.client_for("user"),
                on_delta=emit_delta,
            ),
            timeout=120,
        )
    except Exception as exc:
        raise turn_error(exc) from None
    message = {"role": "assistant", "content": answer}
    await context.emit({"type": "message", "message": message})
    return {"status": "completed", "output": [message]}


async def recover(value, context: InvocationContext) -> dict:
    raise RuntimeError("Claude turns cannot be replayed after an interruption.")
