"""Conversation history for the agent, as an Agent Framework ``HistoryProvider``.

Agent Framework loads prior turns through a **history provider** (a ``ContextProvider`` with
``get_messages``/``save_messages``) attached to the agent; each ``agent.run(..., session=...)``
reads the session's history before the model call and appends the new messages after it.
``history_provider(session_id, actor)`` returns the provider for one conversation.

Default (no config): an in-process provider, kept per session id — multi-turn history works within
one running process but does NOT survive restarts or span replicas.

Durable (``AGENT_SESSION_STORE`` set, or a ``[session_store]`` binding in agent.toml): a
``DatabricksHistoryProvider`` that stores each ``Message.to_dict()`` as one item in the managed
Session Store over its REST API (no database connection), so the transcript is durable across
restarts and replicas. The agent code is identical either way.

Like the OpenAI adapter's session, this persists the transcript only. The template's harness keeps
paused approval state (the serialized ``AgentSession``) separately in a namespaced Session Store
session; those items never enter this transcript.
"""

from __future__ import annotations

import asyncio
import copy
from collections.abc import Sequence
from typing import Any, Optional

from agent_framework import HistoryProvider, Message

from databricks_agentkit.runtime.session_store_client import Session as _StoreSession
from databricks_agentkit.runtime.session_store_client import SessionStoreClient

SOURCE_ID = "databricks_history"
# Fetch items oldest-first so the transcript replays in write order.
_ORDER_BY = "create_time asc"

# One in-process transcript per session id, shared across requests: that's what makes multi-turn
# work without a store (the durable store needs no cache).
_local_transcripts: dict[str, list[dict[str, Any]]] = {}


def history_provider(
    session_id: str, actor: str | None = None, store: str | None = None
) -> HistoryProvider:
    """The history provider the agent persists the conversation to for ``session_id``.

    The store name resolves ``store`` arg → ``AGENT_SESSION_STORE`` env → the ``[session_store]``
    binding in agent.toml (`agentbricks sessions bind`) → none (in-process). ``actor`` (typically
    the signed-in user) is only recorded as the store session's creator; it defaults to
    ``session_id`` and is ignored in-process. It does not partition lookups: the transcript is
    found by ``session_id`` alone, so two actors passing the same id share one transcript. Callers
    that need per-user isolation must namespace ``session_id`` themselves.
    """
    from databricks_agentkit.runtime.tool_manifest import resolve_session_store

    store = resolve_session_store(store)
    if store:
        return DatabricksHistoryProvider(session_id, store, actor_id=actor or session_id)
    return LocalHistoryProvider(session_id)


class LocalHistoryProvider(HistoryProvider):
    """Process-local transcript for ``session_id`` (lost on restart)."""

    def __init__(self, session_id: str) -> None:
        super().__init__(SOURCE_ID)
        self.session_id = session_id

    async def get_messages(
        self, session_id: str | None, *, state: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[Message]:
        items = _local_transcripts.get(self.session_id, [])
        return [Message.from_dict(copy.deepcopy(item)) for item in items]

    async def save_messages(
        self,
        session_id: str | None,
        messages: Sequence[Message],
        *,
        state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        _local_transcripts.setdefault(self.session_id, []).extend(
            message.to_dict() for message in messages
        )


class DatabricksHistoryProvider(HistoryProvider):
    """An Agent Framework ``HistoryProvider`` over the Databricks Session Store REST API.

    Each message is stored as one Session Store item whose ``data`` is ``Message.to_dict()`` (opaque
    JSON to the store) and replayed in write order. The store session is created on first write
    (get-or-create) and looked up by ``session_id`` alone; ``actor_id`` is only set on creation.
    """

    def __init__(
        self,
        session_id: str,
        session_store_name: str,
        *,
        actor_id: str,
        client: Optional[SessionStoreClient] = None,
        workspace_client: Optional[Any] = None,
    ) -> None:
        if not session_store_name:
            raise ValueError("session_store_name is required")
        super().__init__(SOURCE_ID)
        self.session_id = session_id
        self._actor_id = actor_id
        self._client = (client or SessionStoreClient(workspace_client)).set_session_store(
            session_store_name
        )
        self._session: _StoreSession | None = None

    async def get_messages(
        self, session_id: str | None, *, state: dict[str, Any] | None = None, **kwargs: Any
    ) -> list[Message]:
        return [Message.from_dict(item) for item in await asyncio.to_thread(self.read_items)]

    async def save_messages(
        self,
        session_id: str | None,
        messages: Sequence[Message],
        *,
        state: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        items = [message.to_dict() for message in messages]
        if items:
            await asyncio.to_thread(
                lambda: self._client.append_items(self._resolve(create=True), items=items)
            )

    def read_items(self) -> list[dict[str, Any]]:
        """The stored ``Message.to_dict()`` items, oldest first (none before the first write)."""
        session = self._resolve(create=False)
        if session is None:
            return []
        return [
            item.data
            for item in self._client.list_items(session, order_by=_ORDER_BY)
            if isinstance(item.data, dict) and item.data.get("type") == "message"
        ]

    def _resolve(self, *, create: bool) -> Any:
        if self._session is not None:
            return self._session
        from databricks.sdk.errors import AlreadyExists, NotFound, ResourceAlreadyExists

        try:
            self._session = self._client.get_session(session_id=self.session_id)
        except NotFound:
            if not create:
                return None
            try:
                self._session = self._client.create_session(
                    actor_id=self._actor_id,
                    session_id=self.session_id,
                    metadata={"client": "agentbricks-microsoft-agent-framework"},
                )
            except (AlreadyExists, ResourceAlreadyExists):
                self._session = self._client.get_session(session_id=self.session_id)
        return self._session
