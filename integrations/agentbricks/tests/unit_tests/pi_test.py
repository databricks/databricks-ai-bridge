"""Pi RPC and the host-owned gateway and managed tool boundaries."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

pytest.importorskip("aiohttp")
pytest.importorskip("databricks_mcp")

from aiohttp import web

from databricks_agentkit import pi
from databricks_agentkit.pi import _broker, _rpc
from databricks_agentkit.runtime.auth import RequestAuthContext

MODEL = "system.ai.test"
MESSAGE = [{"role": "user", "content": "hello"}]
MANIFEST = 'schema_version = 1\n[agent]\nframework = "pi"\n'
TOOL = """
[[tools]]
id = "lookup"
auth = "user"
source = {kind = "uc_function", function = "main.tools.lookup"}
"""


def _context(user="alice"):
    return SimpleNamespace(
        is_recovery=False,
        invocation_id="turn",
        session_id="shared",
        request_auth=RequestAuthContext(token=None, principal=user, local=True),
        emit=AsyncMock(),
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.setattr(pi, "_local", pi.OrderedDict())
    manifest = tmp_path / "agent.toml"
    manifest.write_text(MANIFEST)
    return manifest


@pytest.mark.asyncio
@pytest.mark.parametrize("use_tool", [False, True])
async def test_real_pi_with_local_gateway(project, monkeypatch, use_tool):
    """Set PI_TEST_PROJECT to a generated app with npm ci dependencies for a real RPC turn."""
    if not (installed := os.getenv("PI_TEST_PROJECT")):
        pytest.skip("Requires the generated project's pinned Pi and Node packages")
    (project.parent / "node_modules").symlink_to(Path(installed) / "node_modules")
    calls = []

    async def chat(request):
        assert request.headers.get("Authorization") == "Bearer fake-workspace"
        body = await request.json()
        calls.append(body)
        delta = {"role": "assistant", "content": "done"}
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
        rows = []
        for content, finish in ((delta, None), ({}, reason)):
            chunk = {
                "id": "chatcmpl-test",
                "model": MODEL,
                "object": "chat.completion.chunk",
                "created": 1,
                "choices": [{"index": 0, "delta": content, "finish_reason": finish}],
            }
            rows.append(f"data: {json.dumps(chunk)}\n\n")
        return web.Response(
            text="".join(rows) + "data: [DONE]\n\n", content_type="text/event-stream"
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
                isError=False, content=[SimpleNamespace(type="text", text="marker")]
            )
        )
        monkeypatch.setattr(_broker, "DatabricksMCPClient", Mock(return_value=mcp))
    context = _context()
    try:
        result = await pi.run_pi(MESSAGE, context, model=MODEL)
    finally:
        await runner.cleanup()
    assert result["output"] == [{"role": "assistant", "content": "done"}]
    assert [c.args[0]["type"] for c in context.emit.await_args_list] == ["delta", "message"]
    assert calls[0]["model"] == MODEL
    if use_tool:
        assert len(calls) == 2
        assert [t["function"]["name"] for t in calls[0]["tools"]] == ["managed_lookup"]
        mcp.acall_tool.assert_awaited_once_with("main__tools__lookup", {"value": "one"})
        assert calls[1]["messages"][-1]["content"] == "marker"
    else:
        assert not calls[0].get("tools")


@pytest.mark.asyncio
async def test_history_is_scoped_to_user_and_only_completed_turns(project, monkeypatch):
    complete = AsyncMock(side_effect=["one", "two", RuntimeError("sensitive"), "four"])
    monkeypatch.setattr(pi, "complete", complete)
    monkeypatch.setattr(RequestAuthContext, "client_for", lambda self, mode: object())
    for user in ["alice", "bob"]:
        await pi.run_pi(MESSAGE, _context(user), model=MODEL)
        assert complete.await_args_list[-1].args[-1] == []
    with pytest.raises(RuntimeError, match="Pi turn failed") as exc:
        await pi.run_pi(MESSAGE, _context(), model=MODEL)
    assert "sensitive" not in str(exc.value)
    await pi.run_pi(MESSAGE, _context(), model=MODEL)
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
        await pi.run_pi({"messages": MESSAGE, **extra}, _context(), model=MODEL)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["is_recovery", "request_auth", "session_id"])
async def test_never_replay_or_use_anonymous_session(field):
    context = _context()
    setattr(context, field, True if field == "is_recovery" else None)
    with pytest.raises(ValueError):
        await pi.run_pi(MESSAGE, context, model=MODEL)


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
    with pytest.raises(ValueError):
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
