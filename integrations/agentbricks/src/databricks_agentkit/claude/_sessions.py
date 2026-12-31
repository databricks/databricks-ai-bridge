"""Bounded text history. Never persist SDK session files or tool control messages."""

from __future__ import annotations

import asyncio
from collections import deque
from functools import lru_cache
from itertools import islice

from databricks.sdk.errors import NotFound

from databricks_agentkit.runtime.session_store_client import Session, SessionStoreClient
from databricks_agentkit.runtime.store import RuntimeStore
from databricks_agentkit.runtime.tool_manifest import resolve_session_store
from databricks_agentkit.runtime.types import InvocationStatus

_HISTORY_TURNS = 8


@lru_cache(maxsize=128)
def _local_history(session_id: str) -> deque[dict[str, str]]:
    return deque(maxlen=_HISTORY_TURNS)


class Conversation:
    def __init__(
        self, *, session_id: str, actor_id: str, invocation_id: str, runtime_store: RuntimeStore
    ):
        self.invocation_id = invocation_id
        self.runtime_store = runtime_store
        self.session_id = session_id
        self.actor_id = actor_id
        self.store = resolve_session_store()
        self.session: Session | None = None

    async def history(self) -> list[dict[str, str]]:
        # A cancelled worker thread can still append. Only the Runtime Store commits a turn.
        history = []
        for item in await asyncio.to_thread(self._read):
            if not isinstance(item, dict) or not isinstance(item.get("invocation_id"), str):
                continue
            state = await self.runtime_store.get(item["invocation_id"])
            if (
                state
                and state.session_id == self.session_id
                and state.status == InvocationStatus.COMPLETED
            ):
                history.append({"user": item["user"], "assistant": item["assistant"]})
        return history

    def _read(self) -> list[dict[str, str]]:
        if not self.store:
            return list(_local_history(self.session_id))
        self.client = SessionStoreClient().set_session_store(self.store)
        try:
            session = self.client.get_session(session_id=self.session_id)
        except NotFound:
            session = self.client.create_session(session_id=self.session_id, actor_id=self.actor_id)
        if session.actor_id != self.actor_id or session.session_id != self.session_id:
            raise ValueError("Unexpected session owner.")
        self.session = session
        items = self.client.list_items(session, order_by="create_time desc")
        return list(reversed([item.data for item in islice(items, _HISTORY_TURNS)]))

    def append(self, question: str, answer: str) -> None:
        turn = {"invocation_id": self.invocation_id, "user": question, "assistant": answer}
        if not self.store:
            _local_history(self.session_id).append(turn)
        else:
            assert self.session is not None
            self.client.append_items(self.session, items=[turn])
