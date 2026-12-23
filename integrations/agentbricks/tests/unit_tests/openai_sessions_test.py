"""DatabricksSessionStore (OpenAI Agents Session) over a fake Session Store REST API.

The fake answers at the HTTP adapter, so every call runs through the SDK's real request path, including
its retry loop.
"""

import json
from typing import Any
from urllib.parse import urlsplit

import pytest
import requests
import requests.adapters
from databricks.sdk import WorkspaceClient
from databricks.sdk import config as sdk_config
from databricks.sdk.config import Config

pytest.importorskip("agents", reason="Requires databricks-agentbricks[openai]")

from databricks_agentkit.openai.sessions import DatabricksSessionStore
from databricks_agentkit.runtime.session_store_client import SessionStoreClient

_HOST = "https://workspace.test"
_ITEMS = "/api/2.0/agents/session-stores/store-a/sessions/s-1/items"


@pytest.fixture(autouse=True)
def _no_host_discovery(monkeypatch: pytest.MonkeyPatch) -> None:
    # Config() probes the host's discovery document with its own transport, which would reach the
    # network (and, on some SDK versions, retry an unreachable host for minutes).
    def _unreachable(*_args: Any, **_kwargs: Any) -> None:
        raise ConnectionError("host discovery is disabled in unit tests")

    monkeypatch.setattr(sdk_config, "get_host_metadata", _unreachable)


class _FakeSessionStoreApi(requests.adapters.BaseAdapter):
    """Keeps one session's items in memory and answers the Session Store item calls over HTTP."""

    def __init__(
        self,
        items: list[Any],
        *,
        fail_appends: bool = False,
        lose_pop_response: requests.RequestException | None = None,
        throttle_pops_once: bool = False,
        throttle_status: int = 429,
    ) -> None:
        super().__init__()
        self.items = list(items)
        self.fail_appends = fail_appends
        # The next pop commits, then the connection fails before its response arrives.
        self.lose_pop_response = lose_pop_response
        self.calls: list[tuple[str, str]] = []
        self.headers: list[dict[str, str]] = []
        # The first pop is refused with 429 and Retry-After before the server runs it.
        self.throttle_pops_once = throttle_pops_once
        self.throttle_status = throttle_status

    def close(self) -> None:
        pass

    def send(
        self,
        request: requests.PreparedRequest,
        stream: bool = False,
        timeout: Any = None,
        verify: Any = True,
        cert: Any = None,
        proxies: Any = None,
    ) -> requests.Response:
        path = urlsplit(request.url or "").path
        self.calls.append((request.method or "", path))
        self.headers.append({k: str(v) for k, v in (request.headers or {}).items()})
        body = _json_body(request)
        if path.endswith("/sessions/s-1"):
            return _response(request, {"session_id": "s-1", "actor_id": "actor"})
        if request.method == "GET" and path == _ITEMS:
            items = [{"item_id": str(i), "data": d} for i, d in enumerate(self.items)]
            return _response(request, {"session_items": items})
        if path == f"{_ITEMS}:append":
            if self.fail_appends:
                return _response(
                    request, {"error_code": "TEMPORARILY_UNAVAILABLE", "message": "503"}, 503
                )
            self.items.extend(item["data"] for item in body["items"])
            return _response(request, {})
        if path == f"{_ITEMS}:clear":
            self.items.clear()
            return _response(request, {})
        if path == f"{_ITEMS}:pop":
            if self.throttle_pops_once:
                self.throttle_pops_once = False
                error_code = (
                    "REQUEST_LIMIT_EXCEEDED"
                    if self.throttle_status == 429
                    else "TEMPORARILY_UNAVAILABLE"
                )
                throttled = _response(
                    request,
                    {"error_code": error_code, "message": "slow down"},
                    self.throttle_status,
                )
                throttled.headers["Retry-After"] = "0"
                return throttled
            if not self.items:
                return _response(request, {})
            popped = {"item": {"item_id": str(len(self.items) - 1), "data": self.items.pop()}}
            if self.lose_pop_response is not None:
                lost, self.lose_pop_response = self.lose_pop_response, None
                raise lost
            return _response(request, popped)
        raise AssertionError(f"unexpected call {request.method} {path}")


def _json_body(request: requests.PreparedRequest) -> Any:
    raw = request.body
    if isinstance(raw, bytes):
        raw = raw.decode()
    return json.loads(raw) if isinstance(raw, str) and raw else None


def _response(
    request: requests.PreparedRequest, payload: dict[str, Any], status: int = 200
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = json.dumps(payload).encode()
    response.headers["Content-Type"] = "application/json"
    response.encoding = "utf-8"
    response.url = request.url or ""
    response.request = request
    return response


def _store(api: _FakeSessionStoreApi, **config: Any) -> DatabricksSessionStore:
    workspace = WorkspaceClient(config=Config(host=_HOST, token="test-token", **config))
    # Mounted after construction: the HTTP adapter config option is missing from older SDKs in our range.
    workspace.api_client._api_client._session.mount("https://", api)
    client = SessionStoreClient(workspace)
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
    assert ("POST", f"{_ITEMS}:append") not in api.calls


@pytest.mark.asyncio
async def test_pop_item_on_an_empty_session_returns_none() -> None:
    api = _FakeSessionStoreApi([])

    assert await _store(api).pop_item() is None
    assert api.items == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lost", "raised"),
    [
        # The SDK retries a dropped connection, so it surfaces as the TimeoutError its retries end in.
        (requests.ConnectionError("connection reset by peer"), TimeoutError),
        # SDK 0.172 stopped retrying a POST that timed out and raises the timeout itself.
        (requests.ReadTimeout("read timed out"), (requests.ReadTimeout, TimeoutError)),
    ],
    ids=["connection-reset", "read-timeout"],
)
async def test_pop_item_is_sent_once_when_its_response_is_lost(
    lost: requests.RequestException, raised: Any
) -> None:
    # The server removed the last item, then the response was lost. A retry would pop again.
    api = _FakeSessionStoreApi(_HISTORY, lose_pop_response=lost)

    with pytest.raises(raised):
        await _store(api).pop_item()

    assert api.calls.count(("POST", f"{_ITEMS}:pop")) == 1
    assert api.items == _HISTORY[:-1]


@pytest.mark.asyncio
async def test_pop_item_keeps_the_workspace_routing_header() -> None:
    api = _FakeSessionStoreApi(_HISTORY)

    await _store(api, custom_headers={"X-Databricks-Org-Id": "4242"}).pop_item()

    pop_index = api.calls.index(("POST", f"{_ITEMS}:pop"))
    sent = api.headers[pop_index]
    assert sent["X-Databricks-Org-Id"] == "4242"
    assert sent["Content-Type"] == "application/json"
    assert "databricks-sdk-py/" in sent["User-Agent"]


@pytest.mark.asyncio
async def test_pop_item_retries_only_a_throttled_pop_that_says_when_to_retry() -> None:
    api = _FakeSessionStoreApi(_HISTORY, throttle_pops_once=True)

    popped = await _store(api).pop_item()

    assert popped == _HISTORY[-1]
    assert api.calls.count(("POST", f"{_ITEMS}:pop")) == 2
    assert api.items == _HISTORY[:-1]


@pytest.mark.asyncio
async def test_pop_item_is_not_retried_after_a_503_that_names_a_delay() -> None:
    # A 503 can arrive after the server already applied the pop, so it is surfaced, never replayed.
    api = _FakeSessionStoreApi(_HISTORY, throttle_pops_once=True, throttle_status=503)

    with pytest.raises(TimeoutError):
        await _store(api).pop_item()

    assert api.calls.count(("POST", f"{_ITEMS}:pop")) == 1
