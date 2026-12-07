"""DatabricksSessionStore (OpenAI Agents Session) over a fake Session Store REST API."""

import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("agents", reason="Requires databricks-agentbricks[openai]")

from databricks_agentkit.openai.sessions import DatabricksSessionStore
from databricks_agentkit.runtime.session_store_client import SessionStoreClient

_ITEMS = "/api/2.0/agents/session-stores/store-a/sessions/s-1/items"


class _FakeSessionStoreApi:
    """Keeps one session's items in memory and answers the Session Store item calls."""

    def __init__(self, items: list[Any], *, fail_appends: bool = False) -> None:
        self.items = list(items)
        self.fail_appends = fail_appends
        self.calls: list[tuple[str, str]] = []

    def do(self, method: str, path: str, query: Any = None, body: Any = None, **kwargs: Any) -> Any:
        if "data" in kwargs:  # a single-use JSON stream (session-item pop and append)
            body = json.loads(b"".join(kwargs["data"]))
        self.calls.append((method, path))
        if path.endswith("/sessions/s-1"):
            return {"session_id": "s-1", "actor_id": "actor"}
        if method == "GET" and path == _ITEMS:
            return {
                "session_items": [{"item_id": str(i), "data": d} for i, d in enumerate(self.items)]
            }
        if path == f"{_ITEMS}:append":
            if self.fail_appends:
                raise RuntimeError("503 Service Unavailable")
            self.items.extend(item["data"] for item in body["items"])
            return {}
        if path == f"{_ITEMS}:clear":
            self.items.clear()
            return {}
        if path == f"{_ITEMS}:pop":
            if not self.items:
                return {}
            return {"item": {"item_id": str(len(self.items) - 1), "data": self.items.pop()}}
        raise AssertionError(f"unexpected call {method} {path}")


def _store(api: _FakeSessionStoreApi) -> DatabricksSessionStore:
    client = SessionStoreClient(cast(Any, SimpleNamespace(api_client=api)))
    return DatabricksSessionStore("s-1", "store-a", actor_id="actor", client=client)


_HISTORY = [
    {"role": "user", "content": "one"},
    {"role": "assistant", "content": "two"},
    {"role": "user", "content": "three"},
]


@pytest.mark.asyncio
async def test_pop_item_removes_only_the_last_item_with_the_atomic_pop_call() -> None:
    api = _FakeSessionStoreApi(_HISTORY)

    popped = await _store(api).pop_item()

    assert popped == _HISTORY[-1]
    assert api.items == _HISTORY[:-1]
    assert ("POST", f"{_ITEMS}:pop") in api.calls
    assert ("POST", f"{_ITEMS}:clear") not in api.calls


@pytest.mark.asyncio
async def test_pop_item_keeps_the_history_when_appends_are_failing() -> None:
    api = _FakeSessionStoreApi(_HISTORY, fail_appends=True)

    await _store(api).pop_item()

    assert api.items == _HISTORY[:-1]


@pytest.mark.asyncio
async def test_pop_item_on_an_empty_session_returns_none() -> None:
    api = _FakeSessionStoreApi([])

    assert await _store(api).pop_item() is None
    assert api.items == []
