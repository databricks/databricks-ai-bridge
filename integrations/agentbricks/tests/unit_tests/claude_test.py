"""Run the pinned Claude client against controlled stream-json and Messages peers."""

from __future__ import annotations

import asyncio
import importlib
import json
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import httpx
import pytest
import yaml
from claude_agent_sdk import Transport
from click.testing import CliRunner
from databricks.sdk.errors import PermissionDenied, TooManyRequests
from mcp.shared.memory import create_connected_server_and_client_session
from mcp.types import TextContent
from template_fixtures import TEMPLATES, forget_template, import_template, runtime_client

from databricks_agentbricks.cli.app import agentbricks
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.projects.agent_project import AgentProject, ToolSpec
from databricks_agentkit import claude
from databricks_agentkit.claude._tools import _bind
from databricks_agentkit.claude._transport import BundledCLI
from databricks_agentkit.runtime.auth import RequestAuthContext
from databricks_agentkit.runtime.store import InMemoryRuntimeStore
from databricks_agentkit.runtime.tool_manifest import load_tools


class ScriptedCLI(Transport):
    """Answer the real SDK's control protocol without starting a machine-configured CLI."""

    def __init__(self):
        self.frames = asyncio.Queue()
        self.inputs = []
        self.closed = False
        self.interrupted = False
        self.queried = asyncio.Event()
        self.hang = False
        self.result = dict(
            type="result",
            subtype="success",
            session_id="sdk",
            is_error=False,
            duration_ms=10,
            duration_api_ms=5,
            num_turns=1,
            result="blue",
        )

    async def connect(self):
        self.closed = False

    async def read_messages(self):
        while True:
            yield await self.frames.get()

    async def write(self, data):
        msg = json.loads(data)
        if msg["type"] == "control_request":
            self.frames.put_nowait(
                {
                    "type": "control_response",
                    "response": {
                        "subtype": "success",
                        "request_id": msg["request_id"],
                        "response": {},
                    },
                }
            )
            if msg["request"]["subtype"] == "interrupt":
                self.interrupted = True
                self.frames.put_nowait(self.result)
            return
        assert msg["type"] == "user" and msg["client_composed"] is True
        self.inputs.append(json.loads(msg["message"]["content"]))
        self.queried.set()
        if self.hang:
            return
        for kind, text in [
            ("thinking_delta", "hidden"),
            ("text_delta", "bl"),
            ("text_delta", "ue"),
        ]:
            self.frames.put_nowait(
                {
                    "type": "stream_event",
                    "uuid": str(uuid4()),
                    "session_id": "sdk",
                    "event": {"type": "content_block_delta", "delta": {"type": kind, "text": text}},
                }
            )
        self.frames.put_nowait(self.result)

    def is_ready(self):
        return not self.closed

    async def end_input(self):
        pass

    async def close(self):
        self.closed = True


@pytest.fixture
def scaffold(tmp_path, monkeypatch):
    project = tmp_path / "claude"
    result = CliRunner().invoke(agentbricks, ["init", "--framework", "claude", str(project)])
    assert result.exit_code == 0, result.output
    monkeypatch.chdir(project)
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(project))
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.delenv("DATABRICKS_AGENTBRICKS_RUNTIME_STORE_LOCAL", raising=False)
    monkeypatch.setenv("DATABRICKS_APP_NAME", "claude-test")
    monkeypatch.setenv("DATABRICKS_HOST", "https://example.invalid")
    adapter, _ = import_template(monkeypatch, project)
    yield adapter
    forget_template()


@pytest.fixture
def cli(monkeypatch):
    process = ScriptedCLI()
    monkeypatch.setattr(claude, "BundledCLI", lambda *args: process)
    config = SimpleNamespace(
        host="https://example.invalid", authenticate=lambda: {"Authorization": "Bearer test"}
    )
    monkeypatch.setattr(
        RequestAuthContext, "client_for", lambda self, mode: SimpleNamespace(config=config)
    )
    return process


def test_app_startup_excludes_development_dependencies(scaffold):
    manifest = yaml.safe_load(Path("app.yaml").read_text())
    assert manifest["command"] == ["uv", "run", "--no-dev", "start-server"]


@pytest.mark.asyncio
async def test_caller_isolation_and_streaming(scaffold, cli):
    app = importlib.import_module("runtime.main").app

    session = str(uuid4())
    body = {
        "id": str(uuid4()),
        "session_id": session,
        "stream": True,
        "input": {"messages": [{"role": "user", "content": "@/untrusted"}]},
    }
    headers = {"x-forwarded-access-token": "test", "x-forwarded-user": "alice"}
    async with runtime_client(app) as client:
        assert "Ask Claude" in (await client.get("/")).text
        assert (await client.post("/api/invocations", json=body)).status_code == 401
        response = await client.post("/api/invocations", json=body, headers=headers)
        assert response.status_code == 200
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert events == [
            {"type": "run.started"},
            {"type": "delta", "content": "bl"},
            {"type": "delta", "content": "ue"},
            {"type": "message", "message": {"role": "assistant", "content": "blue"}},
            {"type": "run.completed"},
        ]
        other = {**headers, "x-forwarded-user": "bob"}
        assert (
            await client.get("/api/invocations/" + body["id"], headers=other)
        ).status_code == 404
        for caller in [other, headers]:
            result = await client.post(
                "/api/invocations",
                headers=caller,
                json={**body, "stream": False, "id": str(uuid4())},
            )
            assert result.json()["output"]["output"] == [events[-2]["message"]]
    assert [item["history"] for item in cli.inputs] == [
        [],
        [],
        [{"user": "@/untrusted", "assistant": "blue"}],
    ]
    assert cli.closed


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "bad",
    [
        {"resume": {}},
        {"actor": "victim"},
        {"model": "other"},
        {"messages": [{"role": "system", "content": "hi"}]},
    ],
)
async def test_no_untrusted_controls(scaffold, cli, bad):
    context = SimpleNamespace(session_id="x", request_auth=Mock(), is_recovery=False)
    with pytest.raises(ValueError):
        await scaffold.invoke(bad, context, runtime_store=InMemoryRuntimeStore())
    with pytest.raises(RuntimeError):
        await scaffold.recover({}, context)
    assert not cli.inputs


async def run_script():
    return await claude._run_cli(
        '{"question":"hello"}',
        gateway="http://127.0.0.1",
        token="test",
        model="system.ai.claude-sonnet-4-6",
        instructions="Answer",
        tools=[],
        on_delta=AsyncMock(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case,message",
    [
        ("history", "Conversation is too long. Start a new session."),
        ("runtime", "Use an isolated Linux runtime without system Claude configuration."),
        ("cli", "Claude turn failed. Check the model, tool access and session configuration."),
    ],
)
async def test_only_known_host_errors_explain_recovery(
    scaffold, cli, monkeypatch, caplog, case, message
):
    app = importlib.import_module("runtime.main").app
    if case == "history":
        history = [{"user": "private" * 20_000, "assistant": "ok"}]
        monkeypatch.setattr(claude.Conversation, "history", AsyncMock(return_value=history))
    elif case == "runtime":
        monkeypatch.setattr(claude, "BundledCLI", BundledCLI)
        monkeypatch.setattr(Path, "glob", lambda *_: iter([Path("managed-test")]))
    else:
        cli.connect = AsyncMock(side_effect=RuntimeError("private CLI output"))
    body = {
        "id": str(uuid4()),
        "session_id": str(uuid4()),
        "input": [{"role": "user", "content": "hello"}],
    }
    headers = {"x-forwarded-access-token": "test", "x-forwarded-user": "alice"}
    async with runtime_client(app) as api:
        result = await api.post("/api/invocations", headers=headers, json=body)
        assert result.status_code == 500
        error = result.json()["error"]
        assert error["code"] == "AGENT_ERROR" and error["message"] == message
        if case != "cli":
            kind = "ConversationTooLong" if case == "history" else "UnsupportedRuntime"
            assert error["type"] == f"databricks_agentkit.claude.{kind}"
        url = "/api/invocations/" + body["id"]
        assert (await api.get(url, headers=headers)).json()["error"] == error
        events = await api.get(url + "/events", headers=headers)
        frames = [
            json.loads(line[6:]) for line in events.text.splitlines() if line.startswith("data: ")
        ]
        assert frames[-1] == {"type": "run.failed", "error": error}
        assert message in caplog.text
        assert "private" not in result.text + events.text + caplog.text
        assert not cli.inputs


@pytest.mark.asyncio
async def test_slow_cli_exit_keeps_completed_turn(scaffold, cli, monkeypatch):
    app = importlib.import_module("runtime.main").app
    session = str(uuid4())
    headers = {"x-forwarded-access-token": "test", "x-forwarded-user": "alice"}
    # Keep the scripted SDK protocol, but let SDK disconnect close a real slow child.
    transport = BundledCLI(".", {}, "model", "Answer", [])
    child = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import sys, time; sys.stdin.read(); time.sleep(30)",
        stdin=asyncio.subprocess.PIPE,
    )
    transport.process = child
    monkeypatch.setattr(cli, "close", transport.close)
    try:
        async with runtime_client(app) as client:
            for question in ("first", "next"):
                body = {
                    "id": str(uuid4()),
                    "session_id": session,
                    "input": [{"role": "user", "content": question}],
                }
                response = await asyncio.wait_for(
                    client.post("/api/invocations", headers=headers, json=body), timeout=8
                )
                assert child.returncode not in (None, 0)
                assert response.status_code == 200, response.text
                assert response.json()["output"]["output"] == [
                    {"role": "assistant", "content": "blue"}
                ]
                replay = await client.get("/api/invocations/" + body["id"], headers=headers)
                assert replay.json() == response.json()
        assert len(cli.inputs) == 2
        assert cli.inputs[1]["history"] == [{"user": "first", "assistant": "blue"}]
    finally:
        if child.returncode is None:
            child.kill()
            await child.wait()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "first,second,error",
    [
        (asyncio.CancelledError(), -9, asyncio.CancelledError),
        (asyncio.TimeoutError(), OSError(), OSError),
        (asyncio.TimeoutError(), asyncio.TimeoutError(), asyncio.TimeoutError),
    ],
)
async def test_close_propagates_cancellation_and_reap_errors(first, second, error):
    transport = BundledCLI(".", {}, "model", "Answer", [])
    child = Mock(returncode=None, wait=AsyncMock(side_effect=[first, second]))
    transport.process = child
    with pytest.raises(error) as caught:
        await transport.close()
    assert type(caught.value) is error
    child.kill.assert_called_once()
    assert child.wait.await_count == 2


@pytest.mark.asyncio
async def test_cancel_interrupts_drains_and_closes(cli):
    cli.hang = True
    task = asyncio.create_task(run_script())
    await asyncio.wait_for(cli.queried.wait(), 3)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 4)
    assert cli.interrupted and cli.closed and cli.frames.empty()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"is_error": True},
        {"subtype": "error_max_turns"},
        {"permission_denials": [{"tool_name": "Bash"}]},
        {"terminal_reason": "aborted_tools"},
    ],
)
async def test_failed_results_stay_private(cli, result):
    cli.result.update(result, result="private failure")
    with pytest.raises(RuntimeError, match="did not complete") as error:
        await run_script()
    assert "private" not in str(error.value)
    assert cli.closed


def test_scoped_manifest(scaffold):
    runner = CliRunner()
    args = ["tools", "add", "uc-function", "main.tools.lookup"]
    assert runner.invoke(agentbricks, [*args, "--auth", "app"]).exit_code != 0
    result = runner.invoke(agentbricks, [*args, "--auth", "user"])
    assert result.exit_code == 0, result.output
    assert load_tools(expected_framework="claude")[0].function == "main.tools.lookup"
    with Path("agent.toml").open("a") as handle:
        handle.write("requires_approval = true\n")
    with pytest.raises(AgentCliError, match="approvals"):
        AgentProject.load()
    with pytest.raises(RuntimeError, match="approvals"):
        load_tools(expected_framework="claude")


def _stage_logs(caplog):
    records = [r for r in caplog.records if r.name.startswith("databricks_agentkit.claude")]
    assert all(r.exc_info is None and r.stack_info is None for r in records)
    return [r.getMessage() for r in records]


@pytest.mark.asyncio
async def test_broker_pins_one_function(caplog):
    session = AsyncMock()
    spec = SimpleNamespace(
        name="main__tools__lookup",
        description="Lookup",
        inputSchema={"type": "object", "properties": {"value": {"type": "string"}}},
    )
    session.list_tools.return_value = SimpleNamespace(tools=[spec], nextCursor=None)
    session.call_tool.return_value = SimpleNamespace(
        isError=False, content=[TextContent(type="text", text="blue")]
    )
    tool = await _bind(session, "lookup", "main.tools.lookup")
    assert await tool.handler({"value": "sky"}) == {"content": [{"type": "text", "text": "blue"}]}
    session.call_tool.assert_awaited_once_with(spec.name, {"value": "sky"})
    server = claude.create_sdk_mcp_server("managed", tools=[tool])
    session.call_tool.side_effect = RuntimeError("private workspace details")
    async with create_connected_server_and_client_session(server["instance"]) as client:
        failure = await client.call_tool("lookup", {"value": "sky"})
    assert failure.isError
    assert failure.content == [TextContent(type="text", text="UC function failed.")]
    assert _stage_logs(caplog) == ["Claude failure stage=mcp_tool status=500"]
    session.call_tool.side_effect = None
    session.call_tool.return_value = SimpleNamespace(isError=True, content=[])
    assert (await tool.handler({"value": "private"}))["is_error"]
    assert _stage_logs(caplog)[-1] == "Claude failure stage=mcp_tool status=unknown"
    session.list_tools.return_value.tools.append(spec)
    with pytest.raises(ValueError, match="exactly"):
        await _bind(session, "lookup", "main.tools.lookup")


@pytest.mark.asyncio
async def test_isolated_launch(monkeypatch):
    launch = AsyncMock()
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(Path, "glob", lambda *_: iter(()))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setenv("DATABRICKS_TOKEN", "must-not-be-inherited")
    process = BundledCLI("/tmp", {"HOME": "/tmp"}, "model", "Answer", ["lookup"])
    await process.connect()
    args, kwargs = launch.call_args
    assert args[0].endswith("/_bundled/claude")
    assert {
        "--tools=",
        "--strict-mcp-config",
        "--bare",
        "--no-session-persistence",
        "--allowedTools=mcp__managed__lookup",
        "--permission-mode=dontAsk",
    } <= set(args)
    assert kwargs["env"] == {"HOME": "/tmp"}


@pytest.mark.asyncio
async def test_gateway_pins_destination_auth_model_and_stream(monkeypatch):
    requests = []

    def reply(request):
        requests.append(request)
        return httpx.Response(200, content=b"data: hello")

    client = httpx.AsyncClient
    async with client(trust_env=False) as local:
        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            lambda **kwargs: client(transport=httpx.MockTransport(reply), **kwargs),
        )
        async with claude.messages_gateway(
            "https://example.invalid", {"Authorization": "Bearer test"}, "fixed"
        ) as (gateway, key, failed):
            url = gateway + "/v1/messages"
            headers = {"x-api-key": key}
            body = {"model": "fixed", "stream": True, "max_tokens": 8192}
            assert (await local.post(url, json=body)).status_code == 401
            assert (
                await local.post(url, headers=headers, json={**body, "model": "other"})
            ).status_code == 400
            assert (await local.post(url, headers=headers, json=body)).text == "data: hello"
    assert not failed.done()
    assert len(requests) == 1
    request = requests[0]
    assert str(request.url) == "https://example.invalid/ai-gateway/anthropic/v1/messages"
    assert request.headers["authorization"] == "Bearer test"
    assert "x-api-key" not in request.headers
    assert json.loads(request.content) == {**body, "max_tokens": 4096}


@pytest.mark.skipif(
    sys.platform != "linux" or any(Path("/etc/claude-code").glob("managed-*")),
    reason="Bundled CLI requires an isolated Linux environment",
)
@pytest.mark.asyncio
async def test_bundled_cli_against_local_messages():
    from aiohttp import web

    model = "system.ai.claude-sonnet-4-6"
    requests = []

    async def reply(request):
        body = await request.json()
        requests.append(body)
        assert request.headers["x-api-key"] == "local-test"
        frames = [
            (
                "message_start",
                {
                    "message": dict(
                        id="msg_1",
                        type="message",
                        model=model,
                        role="assistant",
                        content=[],
                        stop_reason=None,
                        stop_sequence=None,
                        usage={"input_tokens": 1, "output_tokens": 1},
                    )
                },
            ),
            ("content_block_start", {"index": 0, "content_block": {"type": "text", "text": ""}}),
            ("content_block_delta", {"index": 0, "delta": {"type": "text_delta", "text": "blue"}}),
            ("content_block_stop", {"index": 0}),
            (
                "message_delta",
                {
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
            ),
            ("message_stop", {}),
        ]
        stream = "".join(
            f"event: {name}\ndata: {json.dumps(dict(type=name, **data))}\n\n"
            for name, data in frames
        )
        return web.Response(text=stream, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/v1/messages", reply)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        delta = AsyncMock()
        result = await asyncio.wait_for(
            claude._run_cli(
                "/help @/untrusted",
                gateway=f"http://127.0.0.1:{runner.addresses[0][1]}",
                token="local-test",
                model=model,
                instructions="Answer",
                tools=[],
                on_delta=delta,
            ),
            35,
        )
    finally:
        await runner.cleanup()
    assert result == "blue"
    delta.assert_awaited_once_with("blue")
    assert requests[0]["model"] == model
    assert not requests[0].get("tools")
    assert "/help @/untrusted" in json.dumps(requests[0]["messages"])


def test_chat_requires_message_and_terminal_success():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the shipped JavaScript")
    source = (TEMPLATES / "ui/agent-claude/ui/app.js").read_text()
    stream_turn = source[
        source.index("async function streamTurn") : source.index("promptBox.onkeydown")
    ]
    program = (
        stream_turn
        + r"""
import assert from 'node:assert/strict';
import {webcrypto as crypto} from 'node:crypto';
const session = "test";
const window = {scrollTo() {}};
const document = {body: {scrollHeight: 0}};
const message = {type: "message", message: {content: "blue"}};
const completed = {type: "run.completed"};
function run(...events) {
  const frames = events.map(event => "data: " + JSON.stringify(event) + "\n\n");
  globalThis.fetch = async () => new Response(frames.join(""));
  return streamTurn("question", {});
}
await assert.rejects(run(message));
await assert.rejects(run(completed));
await assert.rejects(run(message, {type: "run.failed"}));
for (const [name, hint] of [
  ["ConversationTooLong", "Select New chat"],
  ["UnsupportedRuntime", "isolated Linux"],
  ["RuntimeError", "Check access"],
]) {
  const error = {type: "databricks_agentkit.claude." + name, message: "private"};
  await assert.rejects(run({type: "run.failed", error}), failure => {
    const text = failureMessage(failure.cause);
    return text.includes(hint) && !text.includes("private");
  });
}
await run(message, completed);
"""
    )
    subprocess.run([node, "--input-type=module", "-"], input=program, text=True, check=True)


def test_tool_count_is_checked_before_writing(scaffold):
    project = AgentProject.load()
    for index in range(8):
        tool = ToolSpec.uc_function(f"f{index}", function=f"main.tools.f{index}", auth="user")
        assert project.add_tool(tool)
    assert not project.add_tool(project.tools[-1])
    project.write()
    before = Path("agent.toml").read_text()
    result = CliRunner().invoke(
        agentbricks, ["tools", "add", "uc-function", "main.tools.f8", "--auth", "user"]
    )
    assert result.exit_code != 0 and "eight" in result.output
    assert Path("agent.toml").read_text() == before
    with Path("agent.toml").open("a") as handle:
        handle.write(
            '\n[[tools]]\nid="f8"\nauth="user"\nsource={kind="uc_function", function="main.tools.f8"}\n'
        )
    with pytest.raises(AgentCliError, match="eight"):
        AgentProject.load()
    with pytest.raises(RuntimeError, match="eight"):
        load_tools(expected_framework="claude")


def test_no_unused_memory_binding(scaffold):
    before = Path("agent.toml").read_text()
    result = CliRunner().invoke(agentbricks, ["memory", "bind", "unused"])
    assert result.exit_code != 0 and "memory" in result.output
    assert Path("agent.toml").read_text() == before
    Path("agent.toml").write_text(before + '\n[memory_store]\nname = "unused"\n')
    with pytest.raises(AgentCliError, match="memory"):
        AgentProject.load()


@pytest.mark.asyncio
async def test_cancel_during_session_append(scaffold, cli, monkeypatch):
    # A cancelled to_thread can finish appending even after the runtime failed the turn.
    from databricks_agentkit.claude import _sessions

    monkeypatch.setenv("AGENT_SESSION_STORE", "sessions")
    rows = []
    writing, release, finished = threading.Event(), threading.Event(), threading.Event()

    def append(session, *, items):
        if items[0]["user"] == "discard":
            writing.set()
            assert release.wait(5)
        rows.extend(SimpleNamespace(data=item) for item in items)
        finished.set()

    client = Mock()
    client.get_session.return_value = SimpleNamespace(session_id="session", actor_id="actor")
    client.list_items.side_effect = lambda *args, **kwargs: reversed(rows)
    client.append_items.side_effect = append
    monkeypatch.setattr(
        _sessions, "SessionStoreClient", lambda: Mock(set_session_store=lambda _: client)
    )
    auth = Mock()
    auth.namespace.side_effect = lambda kind, value: "actor" if kind == "actor" else value
    auth.client_for.return_value = RequestAuthContext.client_for(auth, "user")
    store = InMemoryRuntimeStore()

    async def invoke(question):
        invocation_id = str(uuid4())
        await store.accept(invocation_id, {}, session_id="session")
        await store.claim(invocation_id)
        context = SimpleNamespace(
            invocation_id=invocation_id,
            session_id="session",
            request_auth=auth,
            is_recovery=False,
            emit=AsyncMock(),
        )
        try:
            result = await scaffold.invoke(
                [{"role": "user", "content": question}], context, runtime_store=store
            )
        except asyncio.CancelledError:
            await store.fail(invocation_id, 1, {})
            raise
        await store.complete(invocation_id, 1, result)

    await invoke("keep")
    finished.clear()
    task = asyncio.create_task(invoke("discard"))
    try:
        assert await asyncio.to_thread(writing.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
    assert await asyncio.to_thread(finished.wait, 3)
    assert len(rows) == 2
    await store.accept("other", {}, session_id="unrelated")
    await store.claim("other")
    await store.complete("other", 1, {})
    for invocation_id in ("other", "missing"):
        rows.append(
            SimpleNamespace(
                data={"invocation_id": invocation_id, "user": "skip", "assistant": "skip"}
            )
        )
    await invoke("next")
    assert cli.inputs[-1]["history"] == [{"user": "keep", "assistant": "blue"}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source,status,expected,code",
    [
        ("gateway", 429, 429, "UPSTREAM_RATE_LIMITED"),
        ("gateway", 403, 502, "UPSTREAM_ERROR"),
        ("gateway", 504, 504, "UPSTREAM_TIMEOUT"),
        ("gateway", None, 504, "UPSTREAM_TIMEOUT"),
        ("gateway_with_tool", 429, 429, "UPSTREAM_RATE_LIMITED"),
        ("gateway_with_tool", 403, 502, "UPSTREAM_ERROR"),
        ("gateway_with_tool", 504, 504, "UPSTREAM_TIMEOUT"),
        ("discovery", 429, 429, "UPSTREAM_RATE_LIMITED"),
        ("discovery", 403, 502, "UPSTREAM_ERROR"),
        ("discovery", None, 504, "UPSTREAM_TIMEOUT"),
        ("tool", 429, 429, "UPSTREAM_RATE_LIMITED"),
        ("tool", None, 504, "UPSTREAM_TIMEOUT"),
        ("session", 429, 429, "UPSTREAM_RATE_LIMITED"),
        ("session", 403, 502, "UPSTREAM_ERROR"),
    ],
)
async def test_upstream_failure_on_all_invocation_routes(
    scaffold, cli, monkeypatch, caplog, source, status, expected, code
):
    if source == "session":
        from databricks_agentkit.claude import _sessions

        monkeypatch.setenv("AGENT_SESSION_STORE", "sessions")
        session = Mock()
        session.get_session.side_effect = (
            TooManyRequests("private details", retry_after_secs=7)
            if status == 429
            else PermissionDenied("private details")
        )
        monkeypatch.setattr(
            _sessions, "SessionStoreClient", lambda: Mock(set_session_store=lambda _: session)
        )
    if source in {"gateway_with_tool", "discovery", "tool"}:
        project = AgentProject.load()
        project.add_tool(ToolSpec.uc_function("lookup", function="main.tools.lookup", auth="user"))
        project.write()
    app = importlib.import_module("runtime.main").app
    headers = {"x-forwarded-access-token": "test", "x-forwarded-user": "alice"}
    body = {
        "id": str(uuid4()),
        "session_id": str(uuid4()),
        "input": [{"role": "user", "content": "hello"}],
    }
    client = httpx.AsyncClient

    def upstream(request):
        if request.url.path == "/api/2.0/mcp/functions/main/tools/lookup":
            rpc = json.loads(request.content)
            if rpc["method"] == "notifications/initialized":
                return httpx.Response(202)
            if rpc["method"] == "initialize":
                result = {
                    "protocolVersion": rpc["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "uc", "version": "1"},
                }
            else:
                if source == "discovery" or rpc["method"] == "tools/call":
                    if status is None:
                        raise httpx.ReadTimeout("private details")
                    return httpx.Response(
                        status, headers={"Retry-After": "7"}, text="private details"
                    )
                assert rpc["method"] == "tools/list"
                result = {
                    "tools": [
                        {
                            "name": "main__tools__lookup",
                            "inputSchema": {"type": "object", "properties": {}},
                        }
                    ]
                }
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": rpc["id"], "result": result})
        assert source.startswith("gateway")
        if status is None:
            raise httpx.ReadTimeout("private details")
        return httpx.Response(
            status, headers={"Retry-After": "7"}, json={"error": {"message": "private details"}}
        )

    async def model(prompt, *, gateway, token, model, **kwargs):
        if source == "tool":
            await kwargs["tools"][0].handler({"value": "private"})
            raise RuntimeError("private CLI output")
        assert source.startswith("gateway")
        assert bool(kwargs["tools"]) == (source == "gateway_with_tool")
        async with client(trust_env=False) as local:
            await local.post(
                gateway + "/v1/messages",
                headers={"x-api-key": token},
                json={"stream": True, "model": model, "max_tokens": 10},
            )
        raise RuntimeError("private CLI output")

    monkeypatch.setattr(claude, "_run_cli", model)
    async with runtime_client(app) as api:
        monkeypatch.setattr(
            httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(upstream), **kw)
        )
        sync = await api.post("/api/invocations", headers=headers, json=body)
        assert sync.status_code == expected
        error = sync.json()["error"]
        assert error["code"] == code and error.get("upstream_status") == status
        assert "private" not in sync.text
        if status == 429:
            assert sync.headers["Retry-After"] == "7" and error["retry_after"] == 7
        else:
            assert "retry_after" not in error
        url = "/api/invocations/" + body["id"]
        assert (await api.get(url, headers=headers)).json()["error"] == error
        events = await api.get(url + "/events", headers=headers)
        assert "private" not in events.text
        frames = [
            json.loads(line[6:]) for line in events.text.splitlines() if line.startswith("data: ")
        ]
        assert frames[-1] == {"type": "run.failed", "error": error}
        assert "stage" not in error
        if source == "session":
            assert not _stage_logs(caplog)
        else:
            stage = "gateway" if source.startswith("gateway") else f"mcp_{source}"
            assert _stage_logs(caplog) == [
                f"Claude failure stage={stage} status={status or expected}"
            ]
