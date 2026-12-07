"""Session-item pop and append are sent once through the real SDK transport, even when the
response is lost after the server committed the request (the SDK would otherwise resend it)."""

from __future__ import annotations

import enum
import http.server
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

import pytest
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.config import Config
from databricks.sdk.errors import DatabricksError, TooManyRequests

from databricks_agentbricks.errors import AgentCliError
from databricks_agentkit._api_client import _AgentBricksApiClient
from databricks_agentkit.runtime import no_replay
from databricks_agentkit.runtime.session_store_client import Session, SessionStoreClient

_HTTP_TIMEOUT_S = 1
_ITEMS = "/api/2.0/agents/session-stores/store-a/sessions/s-1/items"


class _Store(http.server.BaseHTTPRequestHandler):
    """An in-memory session's items. ``faults`` scripts how the next requests' responses fail."""

    items: list[dict[str, Any]] = []
    faults: list[str] = []
    posts: list[tuple[str, Any]] = []
    content_lengths: list[str | None] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"null")
        type(self).posts.append((self.path, body))
        type(self).content_lengths.append(self.headers.get("Content-Length"))
        fault = type(self).faults.pop(0) if type(self).faults else "none"
        if fault == "quota":
            # A quota error on a non-429 status: the SDK maps it to a TooManyRequests subclass.
            self._reply(400, {"error_code": "RESOURCE_EXHAUSTED", "message": "quota"})
            return
        if fault.startswith("throttle"):
            # Rejected before any work: nothing is committed.
            retry_after = "1" if fault == "throttle-long" else "0"
            self._reply(429, {"error_code": "RESOURCE_EXHAUSTED", "message": "slow"}, retry_after)
            return
        result = self._commit(body)
        if fault == "timeout":
            time.sleep(_HTTP_TIMEOUT_S + 0.5)
        elif fault == "reset":
            self.close_connection = True  # the response never comes back
        elif fault == "unavailable":
            self._reply(503, {"error_code": "TEMPORARILY_UNAVAILABLE", "message": "busy"}, "0")
        elif fault == "unexpected":
            self._reply(500, {"error_code": "INTERNAL_ERROR", "message": "Unexpected error"})
        else:
            self._reply(200, result)

    def _commit(self, body: Any) -> dict[str, Any]:
        items = type(self).items
        if self.path.endswith(":pop"):
            return {"item": items.pop()} if items else {}
        appended = [{"item_id": f"i-{len(items) + n}", **i} for n, i in enumerate(body["items"])]
        items.extend(appended)
        return {"session_items": appended}

    def _reply(self, status: int, payload: Any, retry_after: str | None = None) -> None:
        data = json.dumps(payload).encode()
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if retry_after is not None:
                self.send_header("Retry-After", retry_after)
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the client already gave up on this response


def _serve(port: int = 0) -> http.server.ThreadingHTTPServer:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _workspace(port: int) -> WorkspaceClient:
    config = Config(
        host=f"http://127.0.0.1:{port}",
        token="tok",
        http_timeout_seconds=_HTTP_TIMEOUT_S,
        retry_timeout_seconds=30,
    )
    return WorkspaceClient(config=config)


@pytest.fixture(autouse=True)
def _fresh_store() -> None:
    _Store.items = [{"item_id": f"i-{n}", "data": name} for n, name in enumerate("abc")]
    _Store.faults = []
    _Store.posts = []
    _Store.content_lengths = []


@pytest.fixture
def workspace() -> Iterator[WorkspaceClient]:
    httpd = _serve()
    try:
        yield _workspace(httpd.server_address[1])
    finally:
        httpd.shutdown()
        httpd.server_close()


def _runtime_pop(w: WorkspaceClient) -> Any:
    return SessionStoreClient(w).set_session_store("store-a").pop_item(_SESSION)


def _runtime_append(w: WorkspaceClient) -> Any:
    return SessionStoreClient(w).set_session_store("store-a").append_items(_SESSION, items=[_NEW])


def _agentkit_pop(w: WorkspaceClient) -> Any:
    return _AgentBricksApiClient(workspace_client=w).pop_session_item("store-a", "s-1")


def _agentkit_append(w: WorkspaceClient) -> Any:
    return _AgentBricksApiClient(workspace_client=w).append_session_items("store-a", "s-1", [_NEW])


_SESSION = Session("store-a", "s-1", "actor")
_NEW = {"text": "d"}
_POPS = [_runtime_pop, _agentkit_pop]
_APPENDS = [_runtime_append, _agentkit_append]
_CLIENTS = ["runtime", "agentkit"]
# What each client raises when the response is lost: the SDK's error, or the CLI's wrapped one.
_RUNTIME_ERRORS = (requests.RequestException, DatabricksError)
_LOST_POPS = [(_runtime_pop, _RUNTIME_ERRORS), (_agentkit_pop, AgentCliError)]
_LOST_APPENDS = [(_runtime_append, _RUNTIME_ERRORS), (_agentkit_append, AgentCliError)]
_LOST_RESPONSES = ["timeout", "reset", "unavailable", "unexpected"]


def _data() -> list[Any]:
    return [item["data"] for item in _Store.items]


@pytest.mark.parametrize("fault", _LOST_RESPONSES)
@pytest.mark.parametrize(("pop", "error"), _LOST_POPS, ids=_CLIENTS)
def test_a_pop_whose_response_is_lost_is_sent_once_and_raises(
    workspace: WorkspaceClient, pop: Callable[[WorkspaceClient], Any], error: Any, fault: str
) -> None:
    _Store.faults = [fault]

    # The outcome is unknown to the caller, so it gets an error, never "the session is empty".
    with pytest.raises(error):
        pop(workspace)

    assert [path for path, _ in _Store.posts] == [f"{_ITEMS}:pop"]
    assert _data() == ["a", "b"]


@pytest.mark.parametrize("fault", _LOST_RESPONSES)
@pytest.mark.parametrize(("append", "error"), _LOST_APPENDS, ids=_CLIENTS)
def test_an_append_whose_response_is_lost_is_sent_once_and_raises(
    workspace: WorkspaceClient, append: Callable[[WorkspaceClient], Any], error: Any, fault: str
) -> None:
    _Store.faults = [fault]

    with pytest.raises(error):
        append(workspace)

    assert [path for path, _ in _Store.posts] == [f"{_ITEMS}:append"]
    assert _data() == ["a", "b", "c", _NEW]


@pytest.mark.parametrize("pop", _POPS, ids=_CLIENTS)
def test_a_pop_sends_a_sized_json_body_and_returns_the_last_item(
    workspace: WorkspaceClient, pop: Callable[[WorkspaceClient], Any]
) -> None:
    popped = pop(workspace)

    assert popped is not None
    data = popped.data if hasattr(popped, "data") else popped["item"]["data"]
    assert data == "c"
    assert _Store.posts == [(f"{_ITEMS}:pop", {})]
    assert _Store.content_lengths == ["2"]
    assert _data() == ["a", "b"]


@pytest.mark.parametrize("append", _APPENDS, ids=_CLIENTS)
def test_an_append_sends_its_items_as_json(
    workspace: WorkspaceClient, append: Callable[[WorkspaceClient], Any]
) -> None:
    append(workspace)

    assert _Store.posts == [(f"{_ITEMS}:append", {"items": [{"data": _NEW}]})]
    assert _data() == ["a", "b", "c", _NEW]


@pytest.mark.parametrize("pop", _POPS, ids=_CLIENTS)
def test_a_throttled_pop_is_resent_because_the_server_did_nothing(
    workspace: WorkspaceClient, pop: Callable[[WorkspaceClient], Any]
) -> None:
    _Store.faults = ["throttle"]

    pop(workspace)

    assert [path for path, _ in _Store.posts] == [f"{_ITEMS}:pop", f"{_ITEMS}:pop"]
    assert _data() == ["a", "b"]


def test_a_throttled_pop_raises_once_the_sdk_retry_budget_cannot_cover_the_wait(
    workspace: WorkspaceClient,
) -> None:
    workspace.api_client._api_client._retry_timeout_seconds = 0.5
    _Store.faults = ["throttle-long"]

    with pytest.raises(TooManyRequests):
        _runtime_pop(workspace)

    assert len(_Store.posts) == 1
    assert _data() == ["a", "b", "c"]


class _Kind(enum.Enum):
    NOTE = "note"


@pytest.mark.parametrize("client", ["runtime", "agentkit"])
def test_an_append_serializes_datetimes_and_enums_as_the_sdk_does(
    workspace: WorkspaceClient, client: str
) -> None:
    item = {"at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "kind": _Kind.NOTE}

    if client == "runtime":
        SessionStoreClient(workspace).set_session_store("store-a").append_items(
            _SESSION, items=[item]
        )
    else:
        _AgentBricksApiClient(workspace_client=workspace).append_session_items(
            "store-a", "s-1", [item]
        )

    sent = {"at": "2026-01-02T03:04:05+00:00", "kind": "note"}
    assert _Store.posts == [(f"{_ITEMS}:append", {"items": [{"data": sent}]})]


@pytest.mark.parametrize(("pop", "error"), _LOST_POPS, ids=_CLIENTS)
def test_a_quota_error_on_a_non_429_status_is_sent_once(
    workspace: WorkspaceClient, pop: Callable[[WorkspaceClient], Any], error: Any
) -> None:
    _Store.faults = ["quota"]

    with pytest.raises(error):
        pop(workspace)

    assert len(_Store.posts) == 1
    assert _data() == ["a", "b", "c"]


@pytest.mark.parametrize("append", _APPENDS, ids=_CLIENTS)
def test_an_append_whose_connection_is_refused_is_retried_and_applied_once(
    monkeypatch: pytest.MonkeyPatch, append: Callable[[WorkspaceClient], Any]
) -> None:
    # Build the client while the port is served (the SDK may read host metadata on creation), then
    # hold the port with a bound socket that isn't listening, so connecting to it is refused.
    first = _serve()
    port = first.server_address[1]
    workspace = _workspace(port)
    first.shutdown()
    first.server_close()
    reserved = socket.socket()
    reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    reserved.bind(("127.0.0.1", port))
    servers: list[http.server.ThreadingHTTPServer] = []

    def start_server_instead_of_sleeping(_: float) -> None:
        if not servers:
            reserved.close()
            servers.append(_serve(port))

    # Only post_without_replay's own wait starts the server; the SDK's retries don't.
    clock = SimpleNamespace(monotonic=time.monotonic, sleep=start_server_instead_of_sleeping)
    monkeypatch.setattr(no_replay, "time", clock)
    try:
        append(workspace)
    finally:
        reserved.close()
        for httpd in servers:
            httpd.shutdown()
            httpd.server_close()

    assert len(servers) == 1  # the first attempt was refused, then retried
    assert _Store.posts == [(f"{_ITEMS}:append", {"items": [{"data": _NEW}]})]
    assert _data() == ["a", "b", "c", _NEW]
