"""Conversation sessions for an ADK agent.

ADK persists a conversation through a **session service**: ``Runner`` reads the session's events
before each turn and appends every new event (user input, model reply, tool call and result, tool
confirmation request) through ``append_event``. ``session_service()`` returns the service to hand to
``Runner(session_service=...)``.

Default (no config): one process-wide ``InMemorySessionService`` - multi-turn history and paused
approvals survive within a single running process, not across restarts or replicas.

Durable (``AGENT_SESSION_STORE`` set or a ``[session_store]`` binding): ``DatabricksSessionService``.
Each ADK ``Event`` is stored as one Session Store item (its JSON), so the transcript and any pending
tool confirmation survive restarts and replicas. The session is rebuilt by replaying its events and
their ``state_delta``.

Scope note: session state lives in its session. ADK's ``app:`` and ``user:`` state prefixes are kept as
plain keys of that session, not shared across sessions; ``temp:`` keys are dropped before storage, as
ADK's own services do.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Callable
from typing import Any, TypeVar

from google.adk.events import Event, EventActions
from google.adk.sessions import BaseSessionService, InMemorySessionService, Session, State
from google.adk.sessions.base_session_service import GetSessionConfig, ListSessionsResponse

from databricks_agentkit.runtime.session_store_client import Session as _StoreSession
from databricks_agentkit.runtime.session_store_client import SessionStoreClient

_T = TypeVar("_T")

# Fetch items oldest-first so events replay in write order.
_ORDER_BY = "create_time asc"
_CLIENT_METADATA = {"client": "agentbricks-google-adk-agent"}

# Shared across requests: the in-memory service is what makes multi-turn work in one process.
_local_service: InMemorySessionService | None = None


def session_service(store: str | None = None) -> BaseSessionService:
    """The ADK session service for this agent.

    The store name resolves ``store`` arg -> ``AGENT_SESSION_STORE`` env -> the ``[session_store]``
    binding in agent.toml (`agentbricks sessions bind`) -> none (a process-wide in-memory service).
    Pass the signed-in user as ``Runner.run_async(user_id=...)``: it becomes the Session Store actor,
    so each user's sessions stay separate.
    """
    from databricks_agentkit.runtime.tool_manifest import resolve_session_store

    global _local_service
    store = resolve_session_store(store)
    if store:
        return DatabricksSessionService(store)
    if _local_service is None:
        _local_service = InMemorySessionService()
    return _local_service


class DatabricksSessionService(BaseSessionService):
    """An ADK ``BaseSessionService`` over the Databricks Session Store REST API.

    Session ids are Session Store session ids, and ``user_id`` is the store actor. ``app_name`` is not
    stored: one Session Store serves one agent. Partial (streaming) events are never stored.
    """

    def __init__(
        self,
        session_store_name: str,
        *,
        client: SessionStoreClient | None = None,
        workspace_client: Any | None = None,
    ) -> None:
        if not session_store_name:
            raise ValueError("session_store_name is required")
        self._store_name = session_store_name
        self._workspace_client = workspace_client
        self._client = (client or SessionStoreClient(workspace_client)).set_session_store(
            session_store_name
        )

    async def create_session(
        self,
        *,
        app_name: str,
        user_id: str,
        state: dict[str, Any] | None = None,
        session_id: str | None = None,
    ) -> Session:
        session_id = session_id or str(uuid.uuid4())

        def _create() -> None:
            stored = self._client.create_session(
                actor_id=user_id, session_id=session_id, metadata=_CLIENT_METADATA
            )
            # temp: keys stay on the live session only, as ADK's own services do.
            durable = {
                key: value
                for key, value in (state or {}).items()
                if not key.startswith(State.TEMP_PREFIX)
            }
            if durable:
                # Initial state is an event like any other, so replay restores it.
                initial = Event(
                    invocation_id="", author="user", actions=EventActions(state_delta=durable)
                )
                self._client.append_items(stored, items=[_dump(initial)])

        await _run_sync(_create)
        return Session(id=session_id, app_name=app_name, user_id=user_id, state=dict(state or {}))

    async def get_session(
        self,
        *,
        app_name: str,
        user_id: str,
        session_id: str,
        config: GetSessionConfig | None = None,
    ) -> Session | None:
        def _read() -> list[Any] | None:
            from databricks.sdk.errors import NotFound

            try:
                stored = self._client.get_session(session_id=session_id)
            except NotFound:
                return None
            if stored.actor_id != user_id:
                # Another user's session reads as missing, like InMemorySessionService.
                return None
            return [item.data for item in self._client.list_items(stored, order_by=_ORDER_BY)]

        items = await _run_sync(_read)
        if items is None:
            return None
        events = [event for data in items if (event := _load(data)) is not None]
        state: dict[str, Any] = {}
        for event in events:
            if event.actions and event.actions.state_delta:
                state.update(event.actions.state_delta)
        if config is not None:
            if config.after_timestamp is not None:
                events = [event for event in events if event.timestamp >= config.after_timestamp]
            if config.num_recent_events is not None:
                events = events[-config.num_recent_events :] if config.num_recent_events else []
        return Session(
            id=session_id,
            app_name=app_name,
            user_id=user_id,
            state=state,
            events=events,
            last_update_time=events[-1].timestamp if events else 0.0,
        )

    async def list_sessions(
        self, *, app_name: str, user_id: str | None = None
    ) -> ListSessionsResponse:
        import json

        def _list() -> list[Session]:
            listed = self._store().list(
                filter=f"actor_id = {json.dumps(user_id)}" if user_id else None,
                order_by="last_activity_time asc",
            )
            return [
                Session(id=stored.session_id, app_name=app_name, user_id=stored.actor_id)
                for stored in listed
            ]

        return ListSessionsResponse(sessions=await _run_sync(_list))

    async def delete_session(self, *, app_name: str, user_id: str, session_id: str) -> None:
        from databricks.sdk.errors import NotFound

        def _delete() -> None:
            try:
                stored = self._client.get_session(session_id=session_id)
                if stored.actor_id != user_id:
                    # Another user's session is left alone, like InMemorySessionService.
                    return
                self._store().get(session_id).delete(force=True)
            except NotFound:
                return

        await _run_sync(_delete)

    async def append_event(self, session: Session, event: Event) -> Event:
        if event.partial:
            return event
        # The base class applies temp: state to the live session and trims it from the event.
        event = await super().append_event(session, event)
        stored = _StoreSession(
            session_store_name=self._store_name, session_id=session.id, actor_id=session.user_id
        )
        await _run_sync(lambda: self._client.append_items(stored, items=[_dump(event)]))
        session.last_update_time = event.timestamp
        return event

    def _store(self) -> Any:
        """An id-only handle to the store, for the session operations the item client lacks."""
        from databricks_agentkit.client import AgentKitClient
        from databricks_agentkit.runtime.workspace import workspace_client
        from databricks_agentkit.session_store import SessionStore

        stores = AgentKitClient(self._workspace_client or workspace_client()).session_stores
        return SessionStore(name=self._store_name, _client=stores)


def _dump(event: Event) -> dict[str, Any]:
    return event.model_dump(mode="json", exclude_none=True, by_alias=True)


def _load(data: Any) -> Event | None:
    """The ADK event an item holds, or None for an item another client wrote."""
    from pydantic import ValidationError

    if not isinstance(data, dict):
        return None
    try:
        return Event.model_validate(data)
    except ValidationError:
        return None


async def _run_sync(fn: Callable[[], _T]) -> _T:
    return await asyncio.get_running_loop().run_in_executor(None, fn)
