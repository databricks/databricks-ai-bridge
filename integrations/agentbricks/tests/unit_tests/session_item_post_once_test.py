"""Session-item appends and pops go through the real SDK transport to a local server that commits each
request before its response fails. The SDK's retry loop would resend such a request and apply it twice."""

from __future__ import annotations

import enum
import http.server
import inspect
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import Any

import pytest
import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.clock import Clock
from databricks.sdk.config import Config
from databricks.sdk.errors import DatabricksError

from databricks_agentbricks.errors import AgentCliError, set_output_mode, wrap_api_error
from databricks_agentkit._api_client import _AgentBricksApiClient
from databricks_agentkit.runtime.session_store_client import Session, SessionStoreClient

_HTTP_TIMEOUT_S = 1
_ITEMS = "/api/2.0/agents/session-stores/store-a/sessions/s-1/items"


class _Store(http.server.BaseHTTPRequestHandler):
    """One session's items in memory. ``faults`` scripts how the next responses fail."""

    items: list[dict[str, Any]] = []
    faults: list[str] = []
    posts: list[tuple[str, Any]] = []

    def log_message(self, format: str, *args: Any) -> None:
        pass

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"null")
        type(self).posts.append((self.path, body))
        fault = type(self).faults.pop(0) if type(self).faults else "none"
        if fault.startswith("throttle"):
            # Rejected before any work, so nothing is committed.
            retry_after = fault.partition(":")[2] or "0"
            self._reply(
                429, {"error_code": "REQUEST_LIMIT_EXCEEDED", "message": "slow"}, retry_after
            )
            return
        if fault == "not-found":
            self._reply(404, {"error_code": "NOT_FOUND", "message": "Session not found"})
            return
        result = self._commit(body)
        if fault == "timeout":
            time.sleep(_HTTP_TIMEOUT_S + 0.5)
        elif fault == "reset":
            self.close_connection = True  # committed, but no response is written
        elif fault == "unavailable":
            self._reply(503, {"error_code": "TEMPORARILY_UNAVAILABLE", "message": "busy"}, "0")
        elif fault == "grpc-unavailable":
            self._reply(503, {"error_code": "UNAVAILABLE", "message": "upstream unavailable"}, "0")
        elif fault == "grpc-unavailable-no-retry-after":
            self._reply(503, {"error_code": "UNAVAILABLE", "message": "upstream unavailable"})
        elif fault == "deadline":
            self._reply(504, {"error_code": "DEADLINE_EXCEEDED", "message": "deadline exceeded"})
        elif fault == "unexpected":
            self._reply(500, {"error_code": "INTERNAL_ERROR", "message": "Unexpected error"})
        elif fault == "internal":
            self._reply(500, {"error_code": "INTERNAL_ERROR", "message": "boom"})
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
            pass  # the client already stopped waiting for this response


@pytest.fixture(autouse=True)
def _fresh_store() -> None:
    _Store.items = [{"item_id": f"i-{n}", "data": name} for n, name in enumerate("abc")]
    _Store.faults = []
    _Store.posts = []


_RETRY_BUDGET_S = 30


class _Clock(Clock):
    """The SDK clock: sleeping advances time at once and runs ``on_sleep``."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.on_sleep: Callable[[], None] = lambda: None

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        self.on_sleep()


def _serve(port: int = 0) -> http.server.ThreadingHTTPServer:
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), _Store)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def _stop(httpd: http.server.ThreadingHTTPServer) -> None:
    httpd.shutdown()
    httpd.server_close()


def _workspace(port: int, clock: Clock | None = None) -> WorkspaceClient:
    config = Config(
        host=f"http://127.0.0.1:{port}",
        token="tok",
        http_timeout_seconds=_HTTP_TIMEOUT_S,
        retry_timeout_seconds=_RETRY_BUDGET_S,
        clock=clock,
    )
    return WorkspaceClient(config=config)


@pytest.fixture
def clock() -> _Clock:
    return _Clock()


@pytest.fixture
def workspace(clock: _Clock) -> Iterator[WorkspaceClient]:
    httpd = _serve()
    try:
        yield _workspace(httpd.server_address[1], clock)
    finally:
        _stop(httpd)


_SESSION = Session("store-a", "s-1", "actor")
_NEW = {"text": "d"}


def _runtime_append(w: WorkspaceClient, items: list[Any]) -> Any:
    return SessionStoreClient(w).set_session_store("store-a").append_items(_SESSION, items=items)


def _agentkit_append(w: WorkspaceClient, items: list[Any]) -> Any:
    return _AgentBricksApiClient(workspace_client=w).append_session_items("store-a", "s-1", items)


def _agentkit_append_new(w: WorkspaceClient) -> Any:
    return _agentkit_append(w, [_NEW])


def _runtime_pop(w: WorkspaceClient) -> Any:
    return SessionStoreClient(w).set_session_store("store-a").pop_item(_SESSION)


def _agentkit_pop(w: WorkspaceClient) -> Any:
    return _AgentBricksApiClient(workspace_client=w).pop_session_item("store-a", "s-1")


_CLIENTS = ["runtime", "agentkit"]
_APPENDS = [_runtime_append, _agentkit_append]
_LOST_RESPONSES = [
    "timeout",
    "reset",
    "unavailable",
    "grpc-unavailable-no-retry-after",
    "deadline",
    "unexpected",
    "internal",
]


def _data() -> list[Any]:
    return [item["data"] for item in _Store.items]


@pytest.mark.parametrize("fault", _LOST_RESPONSES)
@pytest.mark.parametrize("append", _APPENDS, ids=_CLIENTS)
def test_an_append_whose_response_is_lost_is_sent_once_and_raises(
    workspace: WorkspaceClient, append: Callable[[WorkspaceClient, list[Any]], Any], fault: str
) -> None:
    _Store.faults = [fault]

    with pytest.raises((requests.RequestException, DatabricksError, TimeoutError, AgentCliError)):
        append(workspace, [_NEW])

    assert [path for path, _ in _Store.posts] == [f"{_ITEMS}:append"]
    assert _data() == ["a", "b", "c", _NEW]


@pytest.mark.parametrize("append", _APPENDS, ids=_CLIENTS)
def test_a_throttled_append_is_resent_because_the_server_did_nothing(
    workspace: WorkspaceClient, append: Callable[[WorkspaceClient, list[Any]], Any]
) -> None:
    _Store.faults = ["throttle"]

    append(workspace, [_NEW])

    assert [path for path, _ in _Store.posts] == [f"{_ITEMS}:append", f"{_ITEMS}:append"]
    assert _data() == ["a", "b", "c", _NEW]


class _Kind(enum.Enum):
    NOTE = "note"


@pytest.mark.parametrize("append", _APPENDS, ids=_CLIENTS)
def test_an_append_sends_its_items_as_the_sdk_serializes_them(
    workspace: WorkspaceClient, append: Callable[[WorkspaceClient, list[Any]], Any]
) -> None:
    item = {"at": datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), "kind": _Kind.NOTE}

    append(workspace, [item])

    sent = {"at": "2026-01-02T03:04:05+00:00", "kind": "note"}
    assert _Store.posts == [(f"{_ITEMS}:append", {"items": [{"data": sent}]})]


# Before these calls were sent once, an error the SDK retries surfaced as the built-in TimeoutError
# once its retry budget ran out, and callers catch that. Sending once must not change the type.
@pytest.mark.parametrize("fault", ["reset", "unavailable", "unexpected"])
@pytest.mark.parametrize(
    "call",
    [lambda w: _runtime_append(w, [_NEW]), _runtime_pop],
    ids=["append", "pop"],
)
def test_a_lost_response_the_sdk_would_retry_still_raises_timeout_error(
    workspace: WorkspaceClient, call: Callable[[WorkspaceClient], Any], fault: str
) -> None:
    _Store.faults = [fault]

    with pytest.raises(TimeoutError) as raised:
        call(workspace)

    assert raised.value.__cause__ is not None
    assert len(_Store.posts) == 1


# Some of these reach post_once's caller as the SDK's own error, not a TimeoutError: the SDK does not
# retry a POST after a read timeout (0.172+) or a 503/504 without Retry-After.
@pytest.mark.parametrize(
    "fault",
    [
        "timeout",
        "reset",
        "unavailable",
        "grpc-unavailable",
        "grpc-unavailable-no-retry-after",
        "deadline",
        "unexpected",
        "internal",
    ],
)
@pytest.mark.parametrize("call", [_agentkit_append_new, _agentkit_pop], ids=["append", "pop"])
def test_the_agentkit_client_reports_the_service_error_and_warns_against_a_blind_rerun(
    workspace: WorkspaceClient, call: Callable[[WorkspaceClient], Any], fault: str
) -> None:
    _Store.faults = [fault]

    with pytest.raises(AgentCliError) as raised:
        call(workspace)

    error = raised.value
    assert "Timed out" not in error.message
    assert error.message.endswith("The request may have been applied, so it was not resent.")
    assert error.hint is not None
    assert "agentbricks sessions items list --store store-a --session-id s-1" in error.hint
    assert "re-running the command often succeeds" not in error.hint
    assert len(_Store.posts) == 1
    assert _data() != ["a", "b", "c"]  # the request committed


@pytest.mark.parametrize("call", [_agentkit_append_new, _agentkit_pop], ids=["append", "pop"])
def test_a_definite_service_error_keeps_the_agentkit_clients_usual_error(
    workspace: WorkspaceClient, call: Callable[[WorkspaceClient], Any]
) -> None:
    _Store.faults = ["not-found"]

    with pytest.raises(AgentCliError) as raised:
        call(workspace)

    cause = raised.value.__cause__
    assert isinstance(cause, DatabricksError)
    usual = wrap_api_error(cause)
    assert (raised.value.message, raised.value.error_code, raised.value.hint) == (
        usual.message,
        "NOT_FOUND",
        usual.hint,
    )
    assert "may have been applied" not in raised.value.message
    assert len(_Store.posts) == 1
    assert _data() == ["a", "b", "c"]


def test_the_may_have_applied_warning_is_kept_in_json_output(
    workspace: WorkspaceClient, capsys: pytest.CaptureFixture[str]
) -> None:
    _Store.faults = ["grpc-unavailable"]
    with pytest.raises(AgentCliError) as raised:
        _agentkit_pop(workspace)

    set_output_mode("json")
    try:
        raised.value.show()
    finally:
        set_output_mode("text")

    payload = json.loads(capsys.readouterr().err)["error"]
    assert payload["code"] == "UNAVAILABLE"
    assert "may have been applied" in payload["message"]
    assert "agentbricks sessions items list" in payload["hint"]


_CALLS = {
    "runtime-append": lambda w: _runtime_append(w, [_NEW]),
    "agentkit-append": lambda w: _agentkit_append(w, [_NEW]),
    "runtime-pop": _runtime_pop,
    "agentkit-pop": _agentkit_pop,
}


def _effect(name: str) -> list[Any]:
    return ["a", "b", "c", _NEW] if name.endswith("append") else ["a", "b"]


@pytest.mark.parametrize("name", list(_CALLS))
def test_a_throttle_longer_than_ten_seconds_is_waited_out_within_the_retry_budget(
    workspace: WorkspaceClient, clock: _Clock, name: str
) -> None:
    _Store.faults = ["throttle:25"]

    _CALLS[name](workspace)

    assert len(_Store.posts) == 2
    assert len(clock.sleeps) == 1 and 25 <= clock.sleeps[0] < 26
    assert _data() == _effect(name)


@pytest.mark.parametrize("name", list(_CALLS))
def test_a_throttle_longer_than_the_retry_budget_raises_without_waiting(
    workspace: WorkspaceClient, clock: _Clock, name: str
) -> None:
    _Store.faults = [f"throttle:{_RETRY_BUDGET_S + 1}"]

    with pytest.raises((TimeoutError, AgentCliError)) as raised:
        _CALLS[name](workspace)

    assert "may have been applied" not in str(raised.value)
    assert len(_Store.posts) == 1
    assert clock.sleeps == []
    assert _data() == ["a", "b", "c"]


def _refusing_port(clock: _Clock) -> tuple[WorkspaceClient, socket.socket, int]:
    # Build the client while the port is served (SDK 0.172+ reads host metadata in Config), then hold
    # the port with a bound socket that isn't listening, so connecting to it is refused.
    first = _serve()
    port = first.server_address[1]
    workspace = _workspace(port, clock)
    _stop(first)
    reserved = socket.socket()
    reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    reserved.bind(("127.0.0.1", port))
    return workspace, reserved, port


@pytest.mark.parametrize("name", list(_CALLS))
def test_a_refused_connection_is_retried_and_applied_once(clock: _Clock, name: str) -> None:
    workspace, reserved, port = _refusing_port(clock)
    servers: list[http.server.ThreadingHTTPServer] = []

    def start_serving() -> None:
        if not servers:
            reserved.close()
            servers.append(_serve(port))

    clock.on_sleep = start_serving
    try:
        _CALLS[name](workspace)
    finally:
        reserved.close()
        for httpd in servers:
            _stop(httpd)

    assert len(clock.sleeps) == 1  # refused once, then sent
    assert len(_Store.posts) == 1
    assert _data() == _effect(name)


@pytest.mark.parametrize("call", [_CALLS["runtime-append"], _runtime_pop], ids=["append", "pop"])
def test_a_connection_refused_for_the_whole_retry_budget_raises_timeout_error(
    clock: _Clock, call: Callable[[WorkspaceClient], Any]
) -> None:
    workspace, reserved, _ = _refusing_port(clock)
    try:
        with pytest.raises(TimeoutError) as raised:
            call(workspace)
    finally:
        reserved.close()

    assert isinstance(raised.value.__cause__, requests.ConnectionError)
    assert "may have been applied" not in str(raised.value)
    assert len(clock.sleeps) > 1
    assert sum(clock.sleeps) < _RETRY_BUDGET_S
    assert _Store.posts == []


def test_an_append_whose_credentials_timed_out_before_sending_is_retried(
    workspace: WorkspaceClient,
) -> None:
    transport = workspace.api_client._api_client
    if "_databricks_request_not_sent" not in inspect.getsource(type(transport)._authenticate):
        pytest.skip(
            "this SDK version does not mark a request whose credentials timed out as unsent"
        )
    headers = transport._header_factory
    assert headers is not None
    failures = [requests.ReadTimeout("token endpoint")]

    def header_factory() -> dict[str, str]:
        if failures:
            raise failures.pop()
        return headers()

    transport._header_factory = header_factory

    _runtime_append(workspace, [_NEW])

    assert len(_Store.posts) == 1
    assert _data() == ["a", "b", "c", _NEW]


@pytest.mark.parametrize("call", [_agentkit_append_new, _agentkit_pop], ids=["append", "pop"])
def test_a_never_sent_post_keeps_the_agentkit_clients_usual_error(
    clock: _Clock, call: Callable[[WorkspaceClient], Any]
) -> None:
    workspace, reserved, _ = _refusing_port(clock)
    try:
        with pytest.raises(AgentCliError) as raised:
            call(workspace)
    finally:
        reserved.close()

    cause = raised.value.__cause__
    assert isinstance(cause, TimeoutError)
    usual = wrap_api_error(cause)
    assert (raised.value.message, raised.value.hint) == (usual.message, usual.hint)
    assert "may have been applied" not in raised.value.message
    assert _Store.posts == []
