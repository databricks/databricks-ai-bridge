"""Managed AgentKit adapter for the Pi RPC runtime."""

from __future__ import annotations

import asyncio
import re
from collections import OrderedDict
from itertools import islice
from typing import Any

from databricks.sdk.errors import NotFound

from databricks_agentkit import InvocationContext
from databricks_agentkit.pi._broker import GatewayError, complete
from databricks_agentkit.runtime.session_store_client import SessionStoreClient
from databricks_agentkit.runtime.store import RuntimeStore
from databricks_agentkit.runtime.tool_manifest import resolve_session_store
from databricks_agentkit.runtime.types import InvocationStatus

_HISTORY = 8
_local: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
_slots = asyncio.Semaphore(4)


async def _run(
    prompt: str, context: InvocationContext, model: str, runtime_store: RuntimeStore
) -> dict[str, Any]:
    auth = context.request_auth
    assert auth and context.session_id
    key = auth.namespace("pi", context.session_id)
    actor = auth.namespace("pi-actor", "")
    store = resolve_session_store()
    if store:
        client = SessionStoreClient().set_session_store(store)
        try:
            session = await asyncio.to_thread(client.get_session, session_id=key)
        except NotFound:
            session = await asyncio.to_thread(client.create_session, session_id=key, actor_id=actor)
        if session.actor_id != actor or session.session_id != key:
            raise RuntimeError("Session owner mismatch.")
        latest = await asyncio.to_thread(
            lambda: list(
                islice(client.list_items(session, order_by="create_time desc"), _HISTORY * 2)
            )
        )
        turns = [item.data for item in latest]
    else:
        turns = _local.get(key, [])

    # A cancelled thread may finish its append after the SDK call timed out. The Runtime Store
    # is the commit record, even if emit succeeded but the attempt subsequently lost ownership.
    history: list[dict[str, str]] = []
    for turn in turns:
        state = await runtime_store.get(auth.namespace("invocation", turn["invocation_id"]))
        if (
            state is not None
            and state.status == InvocationStatus.COMPLETED
            and state.session_id == context.session_id
            and state.attempt == turn["attempt"]
        ):
            if not isinstance(turn["user"], str) or not isinstance(turn["assistant"], str):
                raise ValueError("Invalid Pi history.")
            history[:0] = [
                {"role": "user", "content": turn["user"]},
                {"role": "assistant", "content": turn["assistant"]},
            ]
            if len(history) == _HISTORY * 2:
                break
    answer = await complete(prompt, context, model, auth.client_for("user"), history)
    message = {"role": "assistant", "content": answer}
    await context.emit({"type": "message", "message": message})
    turn = {
        "invocation_id": context.invocation_id,
        "attempt": context.attempt,
        "user": prompt,
        "assistant": answer,
    }
    if store:
        await asyncio.to_thread(client.append_items, session, items=[turn])
    else:
        _local[key] = [turn, *turns[: _HISTORY * 2 - 1]]
        _local.move_to_end(key)
        if len(_local) > 64:
            _local.popitem(last=False)
    return {"output": [message], "status": "completed"}


async def run_pi(
    value: Any, context: InvocationContext, *, model: str, runtime_store: RuntimeStore
) -> dict[str, Any]:
    """Execute one caller-scoped text turn on the application-selected AI Gateway model."""
    if context.is_recovery or not context.session_id or not context.request_auth:
        raise ValueError("Pi requires a new authenticated turn with a session ID.")
    if not re.fullmatch(r"[\w-]+\.[\w-]+\.[\w-]+", model, re.ASCII):
        raise ValueError("Configure a Databricks model service.")
    payload = {"messages": value} if isinstance(value, list) else value
    if (
        not isinstance(payload, dict)
        or set(payload) - {"messages", "model", "resume"}
        or payload.get("resume") is not None
        or payload.get("model", model) != model
    ):
        raise ValueError("Pi accepts text turns with the configured model and no approval resume.")
    messages = payload.get("messages")
    if (
        not isinstance(messages, list)
        or len(messages) != 1
        or not isinstance(messages[0], dict)
        or messages[0].get("role") != "user"
    ):
        raise ValueError("Pi requires one user message.")
    prompt = messages[0].get("content")
    if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 16384:
        raise ValueError("Pi requires 1–16384 characters of text.")
    if _slots.locked():
        raise RuntimeError("Pi is busy. Try again later.")
    async with _slots:
        try:
            return await asyncio.wait_for(_run(prompt, context, model, runtime_store), 120)
        except GatewayError:
            raise
        except asyncio.TimeoutError:
            raise GatewayError(504) from None
        except Exception:
            # SDK exceptions and Pi diagnostics may include credentials, prompts or tool output.
            raise RuntimeError(
                "Pi turn failed. Check the runtime installation, model and tool permissions."
            ) from None
