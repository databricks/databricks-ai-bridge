"""`agentbricks deploy` reconciles declared stores in a workspace that has hit its store limit.

At the limit the create APIs fail with a limit error even for a store that already exists, so
reconcile has to look the declared store up instead of giving up, and say what to do when it
really does not exist.
"""

from __future__ import annotations

import pytest

from databricks_agentbricks.clients.conversation_store_client import (
    MemoryStoreClient,
    SessionStoreClient,
)
from databricks_agentbricks.errors import AgentCliError

_LIMIT = "Workspace has reached the maximum of 150 managed {kind} stores"


class _Provider:
    def __init__(self, api) -> None:
        self._api = api

    def get(self):
        return self._api


class _AtLimitApi:
    """Every create fails with the workspace's store-limit error; lookups serve `existing`."""

    def __init__(self, *, memory=(), sessions=(), code="BAD_REQUEST") -> None:
        self.memory = list(memory)
        self.sessions = set(sessions)
        self.code = code
        self.calls: list[str] = []

    def create_memory_store(self, display_name, retry_transient=False):
        self.calls.append("create_memory_store")
        raise AgentCliError(_LIMIT.format(kind="memory"), error_code=self.code)

    def list_memory_stores(self, page_size=None, page_token=None):
        self.calls.append("list_memory_stores")
        return {"managed_memory_stores": self.memory}

    def create_session_store(self, name, retry_transient=False):
        self.calls.append("create_session_store")
        raise AgentCliError(_LIMIT.format(kind="session"), error_code=self.code)

    def get_session_store(self, name):
        self.calls.append("get_session_store")
        if name not in self.sessions:
            raise AgentCliError(f"Session store {name} not found", error_code="NOT_FOUND")
        return {"name": name}


@pytest.mark.parametrize("code", ["BAD_REQUEST", "RESOURCE_EXHAUSTED"])
def test_memory_store_at_the_limit_reuses_the_declared_store(code):
    store = {"name": "memory-stores/abc", "display_name": "agent-memory"}
    api = _AtLimitApi(memory=[store], code=code)

    result = MemoryStoreClient(_Provider(api)).reconcile("agent-memory")

    assert (result.store_id, result.resource_name, result.created) == (
        "abc",
        "memory-stores/abc",
        False,
    )
    assert api.calls == ["create_memory_store", "list_memory_stores"]


def test_session_store_at_the_limit_reuses_the_declared_store():
    api = _AtLimitApi(sessions={"agent-sessions"})

    result = SessionStoreClient(_Provider(api)).reconcile("agent-sessions")

    assert (result.store_name, result.created) == ("agent-sessions", False)
    assert api.calls == ["create_session_store", "get_session_store"]


def test_new_memory_store_at_the_limit_says_how_to_get_unblocked():
    api = _AtLimitApi(memory=[{"name": "memory-stores/x", "display_name": "other"}])

    with pytest.raises(AgentCliError) as raised:
        MemoryStoreClient(_Provider(api)).reconcile("agent-memory")

    error = raised.value
    assert error.message == (
        "Can't create memory store 'agent-memory': the workspace has reached its limit of memory "
        "stores."
    )
    assert "agentbricks memory bind <store>" in error.hint
    assert "agentbricks memory stores list" in error.hint
    assert "agentbricks memory stores delete <name>" in error.hint
    assert _LIMIT.format(kind="memory") in error.hint


def test_new_session_store_at_the_limit_says_how_to_get_unblocked():
    api = _AtLimitApi()

    with pytest.raises(AgentCliError) as raised:
        SessionStoreClient(_Provider(api)).reconcile("agent-sessions")

    assert raised.value.message.startswith("Can't create session store 'agent-sessions'")
    assert "agentbricks sessions bind <store>" in raised.value.hint
    assert "agentbricks sessions stores delete <name>" in raised.value.hint


def test_other_create_errors_are_not_treated_as_the_limit():
    class _Broken(_AtLimitApi):
        def create_memory_store(self, display_name, retry_transient=False):
            raise AgentCliError("Invalid display name", error_code="INVALID_PARAMETER_VALUE")

    api = _Broken(memory=[{"name": "memory-stores/abc", "display_name": "agent-memory"}])

    with pytest.raises(AgentCliError, match="Invalid display name"):
        MemoryStoreClient(_Provider(api)).reconcile("agent-memory")
    assert "list_memory_stores" not in api.calls


def test_permission_hints_point_at_the_bind_commands_not_a_removed_flag():
    class _Denied(_AtLimitApi):
        def create_memory_store(self, display_name, retry_transient=False):
            raise AgentCliError("denied", error_code="PERMISSION_DENIED")

        def create_session_store(self, name, retry_transient=False):
            raise AgentCliError("denied", error_code="PERMISSION_DENIED")

    for client, command in [
        (MemoryStoreClient(_Provider(_Denied())), "agentbricks memory bind <store>"),
        (SessionStoreClient(_Provider(_Denied())), "agentbricks sessions bind <store>"),
    ]:
        with pytest.raises(AgentCliError) as raised:
            client.reconcile("agent-store")
        assert command in raised.value.hint
        assert "--no-create-stores" not in raised.value.hint
