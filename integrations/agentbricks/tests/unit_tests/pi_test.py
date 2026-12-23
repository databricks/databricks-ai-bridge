"""Pi RPC and the host-owned gateway and managed tool boundaries."""

import asyncio
import http.server
import json
import os
import select
import threading
from importlib.metadata import requires
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
from aiohttp import test_utils, web
from mcp.types import TextContent
from packaging.requirements import Requirement

from databricks_agentkit import DurableAgentServer, pi
from databricks_agentkit.pi import _broker, _rpc
from databricks_agentkit.runtime.auth import RequestAuthContext
from databricks_agentkit.runtime.store import InMemoryRuntimeStore
from databricks_agentkit.runtime.tool_manifest import ToolManifestError
from databricks_agentkit.runtime.types import InvocationStatus

MODEL = "system.ai.test"
MESSAGE = [{"role": "user", "content": "hello"}]
MANIFEST = 'schema_version = 1\n[agent]\nframework = "pi"\n[auth.user]\nrequired = true\nadditional_api_scopes = ["ai-gateway"]\n'
TOOL = """
[[tools]]
id = "lookup"
auth = "user"
source = {kind = "uc_function", function = "main.tools.lookup"}
"""


def _context(user="alice"):
    return SimpleNamespace(
        is_recovery=False,
        attempt=1,
        invocation_id="turn",
        session_id="shared",
        request_auth=RequestAuthContext(token=None, principal=user, local=True),
        emit=AsyncMock(),
    )


def _store(status=InvocationStatus.COMPLETED, attempt=1):
    state = SimpleNamespace(status=status, session_id="shared", attempt=attempt)
    return Mock(get=AsyncMock(return_value=state))


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.setattr(pi, "_local", pi.OrderedDict())
    manifest = tmp_path / "agent.toml"
    manifest.write_text(MANIFEST)
    return manifest


def test_pi_extra_requires_compatible_mcp():
    # The test group can mask a missing bound in a generated app's wheel dependencies.
    dependencies = [Requirement(raw) for raw in requires("databricks-agentbricks") or []]
    extra = {
        dep.name: dep for dep in dependencies if dep.marker and dep.marker.evaluate({"extra": "pi"})
    }
    assert {"httpx", "anyio"} <= extra.keys()
    mcp = extra["mcp"]
    assert "1.30.0" in mcp.specifier
    assert "2.0.0" not in mcp.specifier
    assert "2.4.0" not in mcp.specifier


@pytest.fixture
def uc_server(project, monkeypatch):
    """A separate thread can observe disconnects even if a client blocks the event loop."""
    project.write_text(MANIFEST + TOOL)
    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "1234")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    state = SimpleNamespace(
        calls=[], fail_method=None, status=None, entered=threading.Event(), closed=threading.Event()
    )
    name = "main__tools__lookup"

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = body["method"]
            auth = self.headers.get("Authorization")
            state.calls.append(
                (
                    self.path,
                    auth,
                    self.headers.get("X-Databricks-Org-Id"),
                    method,
                    body.get("params"),
                )
            )
            if method == state.fail_method and auth == "Bearer fake-user":
                state.entered.set()
                if state.status:
                    self.send_response(state.status)
                    self.send_header("Retry-After", "7")
                    self.end_headers()
                    self.wfile.write(b"private-diagnostics")
                else:
                    # Keep the HTTP read active. Only the overall deadline can stop the stream.
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    try:
                        for _ in range(60):
                            self.wfile.write(b": keepalive\n\n")
                            if select.select([self.connection], [], [], 0.05)[0]:
                                if not self.connection.recv(1):
                                    state.closed.set()
                                break
                    except ConnectionError:
                        state.closed.set()
                return
            if method == "notifications/initialized":
                self.send_response(202)
                self.end_headers()
                return
            if method == "initialize":
                result = {
                    "protocolVersion": body["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "fixture", "version": "1"},
                }
            elif method == "tools/list":
                result = {"tools": [{"name": name, "inputSchema": {"type": "object"}}]}
            elif method == "tools/call":
                result = {"content": [{"type": "text", "text": "marker"}]}
            else:
                self.send_error(400)
                return
            data = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": result}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        thread.start()

        def client(user="fake-user"):
            return Mock(
                config=SimpleNamespace(
                    host=f"http://127.0.0.1:{server.server_port}",
                    authenticate=lambda: {"Authorization": "Bearer " + user},
                )
            )

        state.client = client
        try:
            yield state
        finally:
            server.shutdown()
            thread.join()
    assert all(
        path == "/api/2.0/mcp/functions/main/tools/lookup" and org == "1234"
        for path, _, org, _, _ in state.calls
    )


async def _lookup(client):
    functions = await _broker._functions(client)
    fn = functions["managed_lookup"]
    result = await fn.client.acall_tool(fn.remote_name, {"value": "one"})
    assert not result.isError
    assert isinstance(result.content[0], TextContent) and result.content[0].text == "marker"


@pytest.mark.asyncio
async def test_pi_discovers_and_calls_uc_with_installed_mcp_client(uc_server):
    await _lookup(uc_server.client())
    assert all(auth == "Bearer fake-user" for _, auth, _, _, _ in uc_server.calls)
    assert any(method == "tools/list" for _, _, _, method, _ in uc_server.calls)
    assert [
        params["name"] for _, _, _, method, params in uc_server.calls if method == "tools/call"
    ] == ["main__tools__lookup"]


@pytest.mark.asyncio
async def test_uc_requires_caller_bearer_before_discovery(uc_server):
    client = uc_server.client()
    client.config.authenticate = lambda: {}
    with pytest.raises(ValueError, match="request-user"):
        await _broker._functions(client)
    assert not uc_server.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["tools/list", "tools/call"])
@pytest.mark.parametrize("outcome", [403, 429, "timeout", "cancel"])
async def test_uc_failure_is_bounded_and_caller_scoped(
    uc_server, monkeypatch, method, outcome, caplog
):
    uc_server.fail_method = method
    uc_server.status = outcome if isinstance(outcome, int) else None
    monkeypatch.setattr(_broker, "_MCP_TIMEOUT", 1.0)
    caller = uc_server.client()
    monkeypatch.setattr(
        RequestAuthContext, "client_for", lambda self, mode: caller if mode == "user" else None
    )
    before = asyncio.all_tasks()

    async def invoke():
        if method == "tools/list":
            with pytest.raises(_broker.InvocationError) as caught:
                await pi.run_pi(MESSAGE, _context(), model=MODEL, runtime_store=_store())
            return caught.value.failure
        broker = _broker._Broker(caller, MODEL, [], await _broker._functions(caller))
        body = json.dumps({"name": "managed_lookup", "args": {"value": "private-input"}}).encode()
        request = test_utils.make_mocked_request(
            "POST",
            "/tool",
            headers={"Authorization": "Bearer " + broker.token, "Content-Type": "application/json"},
            payload=Mock(readany=AsyncMock(side_effect=[body, b""])),
        )
        with pytest.raises(web.HTTPBadRequest, match="Bad Request") as bad:
            await broker.handle(request)
        assert bad.value.text == "Pi request failed."
        assert broker.failure is not None
        return broker.failure.failure

    task = asyncio.create_task(invoke())
    if not uc_server.status:
        assert await asyncio.to_thread(uc_server.entered.wait, 2)
        # Another invocation must finish before the stalled operation reaches its deadline.
        await _lookup(uc_server.client("other-user"))
        assert not task.done()
    if outcome == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, 2)
    else:
        failure = await asyncio.wait_for(task, 2)
        assert failure.status_code == {403: 502, 429: 429, "timeout": 504}[outcome]
        assert failure.retry_after == (7 if outcome == 429 else None)
        if uc_server.status:
            assert failure.error["upstream_status"] == outcome
        assert not any(
            secret in str(failure.error)
            for secret in ("private-diagnostics", "private-input", "fake-user")
        )
    if not uc_server.status:
        assert await asyncio.to_thread(uc_server.closed.wait, 1)
        assert any(
            auth == "Bearer other-user" and m == "tools/call"
            for _, auth, _, m, _ in uc_server.calls
        )
    methods = [m for _, auth, _, m, _ in uc_server.calls if auth == "Bearer fake-user"]
    assert methods.count("initialize") == (1 if method == "tools/list" else 2)
    assert methods.count(method) == 1
    assert not any(
        secret in caplog.text for secret in ("private-diagnostics", "private-input", "fake-user")
    )
    assert not asyncio.all_tasks() - before


def _reasoning(text, signature):
    return {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": text, "signature": signature}],
    }


@pytest.mark.asyncio
async def test_gateway_lines_bound_the_entire_response():
    suffix = b"\n\ndata: [DONE]"
    body = b": first\r\n: ".ljust(2_000_000 - len(suffix), b"x") + suffix

    async def stream(request):
        return web.Response(body=body + (b"\n" if request.path == "/over" else b""))

    app = web.Application()
    app.router.add_get("/{size}", stream)
    async with test_utils.TestClient(test_utils.TestServer(app)) as client:
        async with client.get("/limit") as response:
            lines = [line async for line in _broker._gateway_lines(response.content)]
            assert lines == body.splitlines(keepends=True)
        async with client.get("/over") as response:
            with pytest.raises(ValueError, match="Gateway response too large"):
                async for _ in _broker._gateway_lines(response.content):
                    pass


@pytest.mark.asyncio
async def test_relay_ends_at_fragmented_done_before_late_keepalive():
    # Split [DONE] across the relay's 8192-byte reads.
    prefix = b'data: {"choices":[{"delta":{"content":"done"},"finish_reason":"stop"}]}\n\n:'
    prefix = prefix.ljust(8192 - len(b"\n\ndata: [DO"), b"x") + b"\n\n"

    async def chat(request):
        return web.Response(
            body=prefix + b"data: [DONE]\r\n\r\n: late keepalive\n\n",
            content_type="text/event-stream",
        )

    gateway = web.Application()
    gateway.router.add_post("/ai-gateway/mlflow/v1/chat/completions", chat)
    async with test_utils.TestServer(gateway) as server:
        config = SimpleNamespace(host=str(server.make_url("/")), authenticate=lambda: {})
        broker = _broker._Broker(Mock(config=config), MODEL, [], {})
        app = web.Application()
        app.router.add_post("/chat/completions", broker.handle)
        async with test_utils.TestClient(test_utils.TestServer(app)) as client:
            async with client.post(
                "/chat/completions",
                headers={"Authorization": "Bearer " + broker.token},
                json={"model": MODEL, "stream": True, "messages": MESSAGE},
            ) as response:
                assert response.status == 200
                assert await response.read() == prefix + b"data: [DONE]\n\n"
    assert broker.failure is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,stage",
    [
        ("malformed_tool", "tool request"),
        ("transport", "model transport"),
        ("event", "SSE parsing"),
        ("call", "tool assembly"),
        ("replay", "tool replay"),
        ("followup", "model transport (tool follow-up)"),
    ],
)
async def test_relay_failure_logs_only_fixed_stage(case, stage, caplog):
    private = "private-sentinel"

    async def chat(request):
        if case == "event":
            return web.Response(
                text="data: " + private + "\n\ndata: [DONE]\n\n", content_type="text/event-stream"
            )
        if case == "call":
            event = {"choices": [{"delta": {"tool_calls": [private]}}]}
            return web.Response(
                text=f"data: {json.dumps(event)}\n\n", content_type="text/event-stream"
            )
        return web.Response(status=400, text=private)

    gateway = web.Application()
    gateway.router.add_post("/ai-gateway/mlflow/v1/chat/completions", chat)
    async with test_utils.TestServer(gateway) as server:
        config = SimpleNamespace(
            host=str(server.make_url("/")), authenticate=lambda: {"Authorization": private}
        )
        broker = _broker._Broker(Mock(config=config), MODEL, [], {})
        messages: list[dict[str, object]] = [{"role": "user", "content": private}]
        if case in ("replay", "followup"):
            call = {"id": private} if case == "followup" else {"name": private}
            messages.append({"role": "assistant", "tool_calls": [call]})
            messages.append({"role": "tool", "content": private})
        data = {"model": MODEL, "stream": True, "messages": messages}
        # A mocked downstream writer lets us inspect failures after SSE headers were sent.
        body = private.encode() if case == "malformed_tool" else json.dumps(data).encode()
        payload = Mock(readany=AsyncMock(side_effect=[body, b""]))
        request = test_utils.make_mocked_request(
            "POST",
            "/tool" if case == "malformed_tool" else "/chat/completions",
            headers={"Authorization": "Bearer " + broker.token, "Content-Type": "application/json"},
            payload=payload,
        )
        with pytest.raises(web.HTTPBadRequest):
            await broker.handle(request)

    assert broker.failure is not None
    assert f"Pi relay failed during {stage}" in caplog.messages
    for secret in (private, broker.token):
        assert secret not in caplog.text
        assert secret not in str(broker.failure.failure.error)


def test_gateway_reply_keeps_signed_content_out_of_pi():
    reply = _broker._GatewayReply("system.ai.claude-sonnet-4-5")

    def frame(content):
        event = {"choices": [{"delta": {"content": content}}]}
        return b"data: " + json.dumps(event).encode() + b"\n"

    assert reply.translate(frame([_reasoning("private", "")])) == frame("")
    assert reply.translate(
        frame([_reasoning("", "sig"), {"type": "text", "text": "visible"}])
    ) == frame("visible")
    assert reply.signed == [_reasoning("private", "sig")]
    message = {"role": "assistant", "content": None, "tool_calls": [{"id": "call_a"}]}
    reply.restore_content(message)
    assert message["content"] == [_reasoning("private", "sig")]
    assert reply.translate(frame("ordinary")) == frame("ordinary")
    assert reply.translate(b"data: [DONE]\n") == b"data: [DONE]\n"
    assert not _broker._GatewayReply(MODEL).signed


@pytest.mark.parametrize(
    "requested,served,content,expected",
    [
        ("main.demo.writer", "claude-sonnet-4-5", None, " "),
        ("main.demo.writer", "claude-sonnet-4-5", "checking", "checking"),
        ("main.demo.writer", "gpt-5", None, None),
        ("main.demo.claude_writer", "gpt-5", None, None),
        ("main.demo.writer", None, None, None),
        ("system.ai.claude-sonnet-4-5", None, None, " "),
    ],
)
def test_tool_replay_uses_served_model(requested, served, content, expected):
    reply = _broker._GatewayReply(requested)
    # The resolved model can arrive before the tool call, in a different chunk.
    for event in [
        {"model": served, "choices": [{"delta": {"role": "assistant"}}]},
        {"choices": [{"delta": {"tool_calls": [{"id": "call_a"}]}}]},
    ]:
        reply.translate(b"data: " + json.dumps(event).encode() + b"\n")
    message = {"role": "assistant", "content": content, "tool_calls": [{"id": "call_a"}]}
    reply.restore_content(message)
    assert message["content"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "use_tool,status,structured,served",
    [
        (False, 200, False, MODEL),
        (True, 200, False, MODEL),
        (False, 429, False, MODEL),
        (False, 504, False, MODEL),
        (True, 200, True, MODEL),
        (False, 200, True, MODEL),
        (True, 200, False, "claude-sonnet-4-5"),
        (True, 200, True, "claude-sonnet-4-5"),
    ],
)
async def test_real_pi_with_local_gateway(
    project, monkeypatch, use_tool, status, structured, served, caplog
):
    """Set PI_TEST_PROJECT to a generated app with npm ci dependencies for a real RPC turn."""
    if not (installed := os.getenv("PI_TEST_PROJECT")):
        pytest.skip("Requires the generated project's pinned Pi and Node packages")
    (project.parent / "node_modules").symlink_to(Path(installed) / "node_modules")
    calls = []
    requested = "main.demo.writer" if served != MODEL else MODEL
    signature = "opaque-signature" + "s" * (160 * 1024)

    async def chat(request):
        assert request.headers.get("Authorization") == "Bearer fake-workspace"
        if status != 200:
            return web.Response(
                status=status, text="private server diagnostics", headers={"Retry-After": "7"}
            )
        body = await request.json()
        calls.append(body)
        delta: dict[str, object] = {"role": "assistant", "content": "done"}
        reason = "stop"
        if use_tool and len(calls) == 1:
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_a",
                        "type": "function",
                        "function": {"name": "managed_lookup", "arguments": '{"value":"one"}'},
                    }
                ],
            }
            reason = "tool_calls"
        deltas: list[dict[str, object]] = []
        if structured:
            deltas = [
                {"content": [_reasoning("private ", "")]},
                {"content": [_reasoning("summary", "")]},
                {"content": [_reasoning("", signature)]},
            ]
            if reason == "stop":
                delta["content"] = [{"type": "text", "text": "done"}]
            else:
                deltas.append({"content": "Looking up."})
        rows = []
        for content in [*deltas, delta, {}]:
            finish = None if content else reason
            chunk = {
                "id": "chatcmpl-test",
                "model": served,
                "object": "chat.completion.chunk",
                "created": 1,
                "choices": [{"index": 0, "delta": content, "finish_reason": finish}],
            }
            rows.append(f"data: {json.dumps(chunk)}\n\n")
        # Pi closes its reader at [DONE]. Bytes after the marker are outside its stream.
        trailer = "data: invalid-after-done\n\n" if structured else ""
        return web.Response(
            text="".join(rows) + "data: [DONE]\n\n" + trailer, content_type="text/event-stream"
        )

    gateway = web.Application()
    gateway.router.add_post("/ai-gateway/mlflow/v1/chat/completions", chat)
    runner = web.AppRunner(gateway)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    config = SimpleNamespace(
        host=f"http://127.0.0.1:{runner.addresses[0][1]}",
        authenticate=lambda: {"Authorization": "Bearer fake-workspace"},
    )
    monkeypatch.setattr(
        RequestAuthContext, "client_for", lambda self, mode: SimpleNamespace(config=config)
    )
    if use_tool:
        project.write_text(MANIFEST + TOOL)
        mcp = Mock()
        mcp.alist_tools = AsyncMock(
            return_value=[
                SimpleNamespace(
                    name="main__tools__lookup",
                    description="lookup",
                    inputSchema={
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "required": ["value"],
                    },
                )
            ]
        )
        mcp.acall_tool = AsyncMock(
            return_value=SimpleNamespace(
                isError=False, content=[TextContent(type="text", text="marker")]
            )
        )
        monkeypatch.setattr(_broker, "_UCClient", Mock(return_value=mcp))
    store = InMemoryRuntimeStore()
    app = DurableAgentServer(runtime_store=store)
    monkeypatch.setenv("DATABRICKS_AGENTBRICKS_RUNTIME_STORE_LOCAL", "true")

    @app.invoke
    async def invoke(value, context):
        return await pi.run_pi(value, context, model=requested, runtime_store=store)

    async def send(client):
        return await client.post(
            "/api/invocations", json={"id": str(uuid4()), "session_id": "chat", "input": MESSAGE}
        )

    try:
        async with (
            app.router.lifespan_context(app),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="https://testserver"
            ) as client,
        ):
            response = await send(client)
            assert response.status_code == status, response.text
            if status != 200:
                assert response.headers.get("Retry-After") == ("7" if status == 429 else None)
                assert response.json()["error"]["code"] == (
                    "UPSTREAM_RATE_LIMITED" if status == 429 else "UPSTREAM_TIMEOUT"
                )
                assert "private server diagnostics" not in response.text
                return
            result = response.json()["output"]
            assert result["output"] == [{"role": "assistant", "content": "done"}]
            events = [e.event["type"] for e in store.persisted_events]
            if structured and use_tool:
                assert events == ["run.started", "delta", "delta", "message", "run.completed"]
            else:
                assert events == ["run.started", "delta", "message", "run.completed"]
            if not use_tool:
                assert (await send(client)).status_code == 200
                assert calls[1]["messages"][1:3] == [*MESSAGE, *result["output"]]
    finally:
        await runner.cleanup()
    assert all(call["model"] == requested for call in calls)
    if structured:
        for private in ("opaque-signature", "private summary", "[object Object]"):
            assert private not in str(store.persisted_events)
            assert private not in str(pi._local)
            assert private not in caplog.text
        if use_tool:
            assert calls[1]["messages"][-2]["content"] == [
                _reasoning("private summary", signature),
                {"type": "text", "text": "Looking up."},
            ]
        else:
            assert "opaque-signature" not in str(calls[1])
    if use_tool:
        assert len(calls) == 2
        assert [t["function"]["name"] for t in calls[0]["tools"]] == ["managed_lookup"]
        mcp.acall_tool.assert_awaited_once_with("main__tools__lookup", {"value": "one"})
        assert calls[1]["messages"][-1]["content"] == "marker"
        if not structured:
            assert calls[1]["messages"][-2]["content"] == (" " if served != MODEL else None)
    else:
        assert not calls[0].get("tools")


@pytest.mark.asyncio
async def test_history_is_scoped_to_user_and_only_completed_turns(project, monkeypatch):
    complete = AsyncMock(side_effect=["one", "two", RuntimeError("sensitive"), "four"])
    monkeypatch.setattr(pi, "complete", complete)
    monkeypatch.setattr(RequestAuthContext, "client_for", lambda self, mode: object())
    for user in ["alice", "bob"]:
        await pi.run_pi(MESSAGE, _context(user), model=MODEL, runtime_store=_store())
        assert complete.await_args_list[-1].args[-1] == []
    with pytest.raises(RuntimeError, match="Pi turn failed") as exc:
        await pi.run_pi(MESSAGE, _context(), model=MODEL, runtime_store=_store())
    assert "sensitive" not in str(exc.value)
    await pi.run_pi(MESSAGE, _context(), model=MODEL, runtime_store=_store())
    assert complete.await_args_list[-1].args[-1] == [
        *MESSAGE,
        {"role": "assistant", "content": "one"},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "extra",
    [
        {"model": "other"},
        {"resume": {}},
        {"actor": "alice"},
        {"tools": []},
        {"messages": [{"role": "system", "content": "unsafe"}]},
    ],
)
async def test_invalid_turn_never_starts_pi(extra):
    with pytest.raises(ValueError):
        await pi.run_pi(
            {"messages": MESSAGE, **extra}, _context(), model=MODEL, runtime_store=_store()
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["is_recovery", "request_auth", "session_id"])
async def test_never_replay_or_use_anonymous_session(field):
    context = _context()
    setattr(context, field, True if field == "is_recovery" else None)
    with pytest.raises(ValueError):
        await pi.run_pi(MESSAGE, context, model=MODEL, runtime_store=_store())


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "binding",
    [
        TOOL.replace('"user"', '"app"'),
        TOOL + "policy = {approval = true}",
        TOOL.replace("main.tools.lookup", "main.tools.*"),
        TOOL.replace('kind = "uc_function", function', 'kind = "mcp", service'),
    ],
)
async def test_unsupported_binding_fails_before_discovery(project, binding):
    project.write_text(MANIFEST + binding)
    with pytest.raises(ToolManifestError):
        await _broker._functions(Mock())


def _process(*events):
    reader = asyncio.StreamReader(limit=_rpc._MAX_LINE)
    state = {
        "type": "response",
        "command": "get_state",
        "success": True,
        "id": "state",
        "data": {"model": {"provider": "databricks", "id": MODEL}},
    }
    for event in (state, *events):
        reader.feed_data(json.dumps(event).encode() + b"\n")
    reader.feed_eof()
    return SimpleNamespace(stdout=reader, stdin=Mock(drain=AsyncMock()))


_ACK = {
    "type": "response",
    "command": "prompt",
    "success": True,
    "id": "turn",
    "data": {"disposition": "started"},
}
_ANSWER = {
    "type": "message_end",
    "message": {
        "role": "assistant",
        "stopReason": "stop",
        "content": [{"type": "text", "text": "done"}],
    },
}
_SETTLED = {"type": "agent_settled", "aborted": False}


@pytest.mark.asyncio
async def test_prompt_waits_for_settled_even_on_late_ack_and_retry():
    process = _process({"type": "agent_end"}, {"type": "auto_retry_start"}, _ANSWER, _SETTLED, _ACK)
    assert await _rpc._prompt(process, "hello", MODEL, _context(), set()) == "done"
    commands = [json.loads(c.args[0])["type"] for c in process.stdin.write.call_args_list]
    assert commands == ["get_state", "prompt"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "event",
    [
        {"type": "agent_end"},
        {"type": "agent_settled", "aborted": True},
        {"type": "auto_retry_end", "success": False},
        {"type": "extension_ui_request"},
        {"type": "tool_execution_start", "toolName": "bash"},
        {
            "type": "message_update",
            "assistantMessageEvent": {"type": "text_delta", "delta": "X" * 65537},
        },
    ],
    ids=["eof", "aborted", "retry", "approval", "native-tool", "size"],
)
async def test_fail_closed(event):
    with pytest.raises(RuntimeError):
        await _rpc._prompt(_process(_ACK, _ANSWER, event), "hello", MODEL, _context(), set())


@pytest.mark.asyncio
async def test_unresponsive_process_is_aborted_and_reaped(monkeypatch):
    process = Mock(
        returncode=None,
        pid=123,
        wait=AsyncMock(side_effect=asyncio.TimeoutError),
        communicate=AsyncMock(),
    )
    kill = Mock()
    monkeypatch.setattr(_rpc.os, "killpg", kill)
    await _rpc._stop(process)
    assert [
        json.loads(line)["type"] for line in process.stdin.write.call_args.args[0].splitlines()
    ] == ["clear_queue", "abort"]
    kill.assert_called_once_with(process.pid, _rpc.signal.SIGKILL)
    process.communicate.assert_awaited_once()


@pytest.mark.asyncio
async def test_failed_final_emit_does_not_publish_history(project, monkeypatch):
    monkeypatch.setattr(RequestAuthContext, "client_for", lambda self, mode: object())
    complete = AsyncMock(return_value="answer")
    monkeypatch.setattr(pi, "complete", complete)
    context = _context()
    context.emit.side_effect = RuntimeError("emit failed")
    with pytest.raises(RuntimeError, match="Pi turn failed"):
        await pi.run_pi(MESSAGE, context, model=MODEL, runtime_store=_store())
    await pi.run_pi(MESSAGE, _context(), model=MODEL, runtime_store=_store())
    assert complete.await_args_list[-1].args[-1] == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,attempt", [(InvocationStatus.FAILED, 1), (InvocationStatus.COMPLETED, 2)]
)
async def test_cancelled_append_cannot_publish_uncommitted_turn(
    project, monkeypatch, status, attempt
):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    stored = []

    def append(session, *, items):
        started.set()
        assert release.wait(5)
        stored.extend(items)
        finished.set()

    context = _context()
    auth = context.request_auth
    store = Mock()
    store.get_session.return_value = SimpleNamespace(
        session_id=auth.namespace("pi", "shared"), actor_id=auth.namespace("pi-actor", "")
    )
    store.append_items.side_effect = append
    store.list_items.side_effect = lambda *a, **kw: [
        SimpleNamespace(data=item) for item in reversed(stored)
    ]
    monkeypatch.setenv("AGENT_SESSION_STORE", "store")
    monkeypatch.setattr(
        pi, "SessionStoreClient", lambda: SimpleNamespace(set_session_store=lambda name: store)
    )
    monkeypatch.setattr(RequestAuthContext, "client_for", lambda self, mode: object())
    complete = AsyncMock(return_value="answer")
    monkeypatch.setattr(pi, "complete", complete)
    task = asyncio.create_task(pi.run_pi(MESSAGE, context, model=MODEL, runtime_store=_store()))
    try:
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 5)
    assert len(stored) == 1
    next_turn = _context()
    next_turn.invocation_id = "next"
    await pi.run_pi(MESSAGE, next_turn, model=MODEL, runtime_store=_store(status, attempt))
    assert complete.await_args_list[-1].args[-1] == []


@pytest.mark.asyncio
async def test_generated_app_fails_orphan_without_replay_and_releases_session(project, monkeypatch):
    """An abandoned turn must not block a new request with fresh credentials."""
    import runpy
    from datetime import datetime, timedelta, timezone
    from importlib.resources import files

    from runtime_engine_test import MemoryDurableRuntimeStore

    from databricks_agentkit.runtime import store as runtime_store

    monkeypatch.setenv("DATABRICKS_AGENTBRICKS_RUNTIME_STORE_LOCAL", "true")
    monkeypatch.setattr(RequestAuthContext, "client_for", lambda self, mode: object())
    store = MemoryDurableRuntimeStore()
    monkeypatch.setattr(runtime_store, "runtime_store_from_environment", lambda: store)
    complete = AsyncMock(return_value="fresh")
    monkeypatch.setattr(pi, "complete", complete)
    auth = RequestAuthContext.from_headers({})
    store.seed_active(
        "abandoned",
        {"input": MESSAGE, "invocation_id": str(uuid4())},
        heartbeat_at=datetime.now(timezone.utc) - timedelta(minutes=1),
        session_id=auth.namespace("session", "chat"),
        session_sequence_number=1,
    )
    template = files("databricks_agentbricks").joinpath("templates/agent-pi/runtime/main.py")
    app = runpy.run_path(str(template))["app"]
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="https://testserver"
        ) as client,
    ):
        response = await asyncio.wait_for(
            client.post(
                "/api/invocations",
                json={"id": str(uuid4()), "session_id": "chat", "input": MESSAGE},
            ),
            6,
        )
    orphan = store.states["abandoned"]
    assert orphan.status == InvocationStatus.FAILED and orphan.attempt == 2
    assert isinstance(orphan.response, dict)
    error = orphan.response["error"]
    assert isinstance(error, dict)
    assert error["code"] == "MCP_USER_AUTH_RECOVERY_UNSUPPORTED"
    assert response.status_code == 200, response.text
    assert response.json()["output"]["output"][0]["content"] == "fresh"
    complete.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("source", ["store", "discovery"])
@pytest.mark.parametrize("status,upstream", [(429, 429), (502, 403)])
async def test_sdk_failure_retains_safe_status_only(project, monkeypatch, source, status, upstream):
    from databricks.sdk.errors import PermissionDenied, TooManyRequests

    from databricks_agentkit.runtime.errors import describe_failure

    error_type = TooManyRequests if status == 429 else PermissionDenied
    error = error_type("private server diagnostics", error_code="PRIVATE", retry_after_secs=7)
    if source == "store":
        store = Mock()
        store.get_session.side_effect = error
        monkeypatch.setenv("AGENT_SESSION_STORE", "store")
        monkeypatch.setattr(
            pi, "SessionStoreClient", lambda: SimpleNamespace(set_session_store=lambda name: store)
        )
    else:
        project.write_text(MANIFEST + TOOL)
        monkeypatch.setattr(
            RequestAuthContext,
            "client_for",
            lambda self, mode: SimpleNamespace(config=SimpleNamespace(host="https://testserver")),
        )
        mcp = Mock(alist_tools=AsyncMock(side_effect=error))
        monkeypatch.setattr(_broker, "_UCClient", Mock(return_value=mcp))
    with pytest.raises(RuntimeError) as exc:
        await pi.run_pi(MESSAGE, _context(), model=MODEL, runtime_store=_store())
    failure = describe_failure(exc.value)
    assert failure.status_code == status
    assert failure.error["upstream_status"] == upstream
    assert failure.retry_after == (7 if status == 429 else None)
    assert "private server diagnostics" not in str(failure.error)
    assert "upstream_code" not in failure.error
