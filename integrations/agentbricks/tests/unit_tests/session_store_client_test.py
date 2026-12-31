"""SessionStoreClient builds Session Store requests and pages items through a scripted API client."""

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import pytest

from databricks_agentkit.runtime import session_store_client
from databricks_agentkit.runtime.session_store_client import (
    Session,
    SessionItem,
    SessionStoreClient,
)

_SESSIONS = "/api/2.0/agents/session-stores/store-a/sessions"


class _ScriptedApi:
    """Records each request and answers it with the next scripted response."""

    def __init__(self, *responses: Any) -> None:
        self.calls: list[tuple[str, str, Any, Any]] = []
        self._responses = list(responses)

    def do(self, method: str, path: str, query: Any = None, body: Any = None) -> Any:
        self.calls.append((method, path, query, body))
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _client(api: _ScriptedApi, store: str | None = "store-a") -> SessionStoreClient:
    client = SessionStoreClient(cast(Any, SimpleNamespace(api_client=api)))
    return client.set_session_store(store) if store else client


def _session(session_id: str = "s-1") -> Session:
    return Session("store-a", session_id, "actor")


def test_set_session_store_binds_the_store_and_returns_the_client() -> None:
    api = _ScriptedApi({"session_id": "s-1"}, {"session_id": "s-1"})
    client = SessionStoreClient(cast(Any, SimpleNamespace(api_client=api)))

    assert client.set_session_store("store-a") is client
    client.get_session(session_id="s-1")
    client.set_session_store("store-b").get_session(session_id="s-1")

    assert [path for _, path, _, _ in api.calls] == [
        "/api/2.0/agents/session-stores/store-a/sessions/s-1",
        "/api/2.0/agents/session-stores/store-b/sessions/s-1",
    ]


def test_set_session_store_rejects_an_empty_name() -> None:
    client = SessionStoreClient(cast(Any, SimpleNamespace(api_client=_ScriptedApi())))

    with pytest.raises(ValueError, match="session_store_name is required"):
        client.set_session_store("")


def test_the_default_workspace_client_supplies_the_api_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = _ScriptedApi({"session_id": "s-1"})
    monkeypatch.setattr(
        session_store_client, "default_workspace_client", lambda: SimpleNamespace(api_client=api)
    )

    SessionStoreClient().set_session_store("store-a").get_session(session_id="s-1")

    assert api.calls == [("GET", f"{_SESSIONS}/s-1", None, None)]


@pytest.mark.parametrize(
    "call",
    [
        lambda client: client.get_session(session_id="s-1"),
        lambda client: client.create_session(actor_id="actor"),
        lambda client: client.append_items(_session(), items=[{"k": 1}]),
        lambda client: list(client.list_items(_session())),
        lambda client: client.clear_items(_session()),
    ],
    ids=["get_session", "create_session", "append_items", "list_items", "clear_items"],
)
def test_every_call_before_set_session_store_is_refused_without_a_request(
    call: Callable[[SessionStoreClient], Any],
) -> None:
    api = _ScriptedApi()

    with pytest.raises(ValueError, match=r"call set_session_store\(\) before using the client"):
        call(_client(api, store=None))
    assert api.calls == []


def test_get_session_reads_every_field_of_the_response() -> None:
    api = _ScriptedApi(
        {
            "session_store_name": "store-b",
            "session_id": "s-1",
            "actor_id": "actor",
            "metadata": {"k": "v"},
        }
    )

    session = _client(api).get_session(session_id="s-1")

    assert session == Session("store-b", "s-1", "actor", {"k": "v"})
    assert api.calls == [("GET", f"{_SESSIONS}/s-1", None, None)]


def test_a_session_response_without_optional_fields_falls_back_to_the_bound_store_and_empty_values() -> (
    None
):
    session = _client(_ScriptedApi({"session_id": "s-1"})).get_session(session_id="s-1")

    assert session == Session("store-a", "s-1", "", {})


@pytest.mark.parametrize(
    ("session_id", "metadata", "query", "body"),
    [
        (None, None, None, {"actor_id": "actor"}),
        ("", {}, None, {"actor_id": "actor"}),
        ("s-1", None, {"session_id": "s-1"}, {"actor_id": "actor"}),
        (None, {"k": "v"}, None, {"actor_id": "actor", "metadata": {"k": "v"}}),
        ("s-1", {"k": "v"}, {"session_id": "s-1"}, {"actor_id": "actor", "metadata": {"k": "v"}}),
    ],
    ids=["defaults", "empty-values-omitted", "session-id", "metadata", "both"],
)
def test_create_session_sends_session_id_and_metadata_only_when_set(
    session_id: str | None, metadata: dict[str, str] | None, query: Any, body: Any
) -> None:
    api = _ScriptedApi({"session_id": "created", "actor_id": "actor"})

    session = _client(api).create_session(
        actor_id="actor", session_id=session_id, metadata=metadata
    )

    assert api.calls == [("POST", _SESSIONS, query, body)]
    assert session == Session("store-a", "created", "actor", {})


def test_append_items_wraps_each_item_as_data_in_one_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Appends skip the SDK's retry loop (session_item_post_once_test covers that path over HTTP).
    api = _ScriptedApi()
    sent: list[tuple[Any, str, Any]] = []
    monkeypatch.setattr(
        session_store_client,
        "post_once",
        lambda api_client, path, *, body: sent.append((api_client, path, body)) or {},
    )
    items = [{"k": 1}, "text", ["nested", {"é": "ünïcode"}]]

    _client(api).append_items(_session(), items=items)

    assert sent == [
        (api, f"{_SESSIONS}/s-1/items:append", {"items": [{"data": item} for item in items]})
    ]
    assert api.calls == []


def test_append_items_rejects_an_empty_batch_without_a_request() -> None:
    api = _ScriptedApi()

    with pytest.raises(ValueError, match="at least one item is required"):
        _client(api).append_items(_session(), items=[])
    assert api.calls == []


def test_clear_items_posts_an_empty_body_to_the_clear_path() -> None:
    api = _ScriptedApi({})

    _client(api).clear_items(_session("s-2"))

    assert api.calls == [("POST", f"{_SESSIONS}/s-2/items:clear", None, {})]


def test_list_items_follows_next_page_token_with_one_request_per_page() -> None:
    api = _ScriptedApi(
        {
            "session_items": [{"item_id": "1", "data": "a"}, {"item_id": "2", "data": "b"}],
            "next_page_token": "p2",
        },
        {"session_items": [{"item_id": "3", "data": "c"}], "next_page_token": "p3"},
        {"session_items": [{"item_id": "4", "data": "d"}], "next_page_token": ""},
    )

    items = list(_client(api).list_items(_session()))

    assert items == [
        SessionItem("1", "a"),
        SessionItem("2", "b"),
        SessionItem("3", "c"),
        SessionItem("4", "d"),
    ]
    path = f"{_SESSIONS}/s-1/items"
    assert api.calls == [
        ("GET", path, None, None),
        ("GET", path, {"page_token": "p2"}, None),
        ("GET", path, {"page_token": "p3"}, None),
    ]


def test_list_items_sends_order_by_on_every_page() -> None:
    api = _ScriptedApi({"session_items": [], "next_page_token": "p2"}, {"session_items": []})

    assert list(_client(api).list_items(_session(), order_by="create_time asc")) == []

    path = f"{_SESSIONS}/s-1/items"
    assert api.calls == [
        ("GET", path, {"order_by": "create_time asc"}, None),
        ("GET", path, {"order_by": "create_time asc", "page_token": "p2"}, None),
    ]


def test_list_items_skips_items_without_data_and_defaults_a_missing_item_id() -> None:
    api = _ScriptedApi(
        {"session_items": [{"item_id": "1"}, {"data": None}, {"item_id": "3", "data": 0}]}
    )

    assert list(_client(api).list_items(_session())) == [SessionItem("", None), SessionItem("3", 0)]


def test_list_items_of_a_response_without_items_yields_nothing() -> None:
    assert list(_client(_ScriptedApi({})).list_items(_session())) == []


def test_list_items_sends_no_request_until_iterated_and_stops_at_the_first_failed_page() -> None:
    api = _ScriptedApi(
        {"session_items": [{"item_id": "1", "data": "a"}], "next_page_token": "p2"},
        RuntimeError("page 2 failed"),
    )

    pages = _client(api).list_items(_session())
    assert api.calls == []

    assert next(pages) == SessionItem("1", "a")
    with pytest.raises(RuntimeError, match="page 2 failed"):
        next(pages)
    assert len(api.calls) == 2
