"""Sandbox bindings reach an ADK agent and send their protected ``_meta`` on every call."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")
pytest.importorskip("mcp", reason="Requires databricks-agentbricks[google-adk]")

from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import mcp_server  # noqa: E402, F401

from databricks_agentkit.google_adk import mcp as adk_mcp  # noqa: E402
from databricks_agentkit.google_adk.events import (  # noqa: E402
    CONFIRMATION_CALL,
    approval_message,
    pending_approvals,
)
from databricks_agentkit.runtime.auth import AuthError  # noqa: E402
from databricks_agentkit.runtime.tool_manifest import ScopeRecord, ToolRecord  # noqa: E402

POLICY = (ScopeRecord(kind="volume", value="main.data.files", permission="read_only"),)


def _record(*, token=False, auth=None):
    return ToolRecord(
        id="sandbox",
        kind="sandbox",
        service="system.ai.sandbox",
        downscope=POLICY,
        databricks_access_token_included=token,
        auth=auth,
    )


def _client(token="app-token", host="https://example.cloud.databricks.com"):
    return SimpleNamespace(
        config=SimpleNamespace(host=host, authenticate=lambda: {"Authorization": f"Bearer {token}"})
    )


class _FakeSession:
    def __init__(self, calls, tools=("python_exec",), error=None):
        self.calls, self._tools, self._error = calls, tools, error

    async def list_tools(self):
        return SimpleNamespace(
            tools=[
                SimpleNamespace(
                    name=name,
                    description="Run Python",
                    inputSchema={"type": "object", "properties": {"code": {"type": "string"}}},
                )
                for name in self._tools
            ]
        )

    async def call_tool(self, name, arguments=None, **kwargs):
        self.calls.append({"name": name, "arguments": arguments, **kwargs})
        if self._error:
            raise self._error
        return _Result()


class _Result:
    isError = False

    def model_dump(self, **_):
        return {"content": [{"type": "text", "text": "42"}], "isError": False}


class _FakeManager:
    """Records the headers each MCP session opens with; one manager per call, closed after."""

    instances: list = []

    def __init__(self, params, *, session):
        self.params, self.session, self.headers, self.closed = params, session, None, False
        self.instances.append(self)

    async def create_session(self, headers=None):
        self.headers = headers
        return self.session

    async def close(self):
        self.closed = True


def _toolset(calls, *, record=None, client=None, error=None, require_approval=None):
    _FakeManager.instances = []
    session = _FakeSession(calls, error=error)
    return adk_mcp.DatabricksSandboxToolset(
        record or _record(),
        url="https://example.cloud.databricks.com/ai-gateway/mcp-services/system.ai.sandbox",
        client=client or _client(),
        request_user=(record or _record()).auth == "user",
        require_approval=require_approval,
        session_manager_factory=lambda params: _FakeManager(params, session=session),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [True, False])
async def test_every_call_sends_the_binding_policy_next_to_trace_context(monkeypatch, token):
    from opentelemetry import propagate

    monkeypatch.setattr(
        propagate, "inject", lambda carrier: carrier.update(traceparent="00-t-s-01")
    )
    calls = []
    toolset = _toolset(calls, record=_record(token=token))
    tool = (await toolset.get_tools())[0]

    result = await tool.run_async(args={"code": "print(6 * 7)"}, tool_context=None)
    await tool.run_async(args={"code": "print(1)"}, tool_context=None)

    expected = {
        "traceparent": "00-t-s-01",
        "downscope": {"volumes": [{"name": "main.data.files", "permission": "read_only"}]},
        "databricks_access_token_included": token,
    }
    assert [call["meta"] for call in calls] == [expected, expected]
    assert [call["arguments"] for call in calls] == [{"code": "print(6 * 7)"}, {"code": "print(1)"}]
    assert result["content"][0]["text"] == "42"
    # One session per call, opened with fresh auth and closed afterwards.
    assert all(manager.closed for manager in _FakeManager.instances)
    assert _FakeManager.instances[-1].headers == {"Authorization": "Bearer app-token"}


@pytest.mark.asyncio
async def test_model_arguments_cannot_change_the_policy():
    calls = []
    tool = (await _toolset(calls).get_tools())[0]

    await tool.run_async(
        args={
            "code": "1",
            "_meta": {"downscope": {}},
            "meta": {"databricks_access_token_included": True},
        },
        tool_context=None,
    )

    assert calls[0]["meta"]["downscope"] == {
        "volumes": [{"name": "main.data.files", "permission": "read_only"}]
    }
    assert calls[0]["meta"]["databricks_access_token_included"] is False
    assert calls[0]["arguments"]["_meta"] == {"downscope": {}}


@pytest.mark.asyncio
async def test_declaration_uses_the_server_schema():
    tool = (await _toolset([]).get_tools())[0]

    declaration = tool._get_declaration()

    assert declaration.name == "python_exec"
    assert declaration.parameters_json_schema["properties"] == {"code": {"type": "string"}}


@pytest.mark.asyncio
async def test_app_mode_failure_is_a_result_for_the_model():
    calls = []
    tool = (await _toolset(calls, error=ConnectionError("dropped")).get_tools())[0]

    result = await tool.run_async(args={"code": "1"}, tool_context=None)

    assert result == {"error": "The sandbox tool python_exec failed: ConnectionError."}
    # Not retried: code may already have run.
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_request_user_mode_sends_the_user_token_and_raises_auth_errors():
    calls = []
    user_client = _client(token="user-token")
    toolset = _toolset(
        calls,
        record=_record(auth="user"),
        client=user_client,
        error=PermissionError("HTTP error 403"),
    )
    tool = (await toolset.get_tools())[0]

    with pytest.raises(AuthError) as raised:
        await tool.run_async(args={"code": "1"}, tool_context=None)

    assert raised.value.code == "MCP_PERMISSION_DENIED"
    assert _FakeManager.instances[-1].headers == {"Authorization": "Bearer user-token"}


def test_mcp_toolsets_builds_a_sandbox_toolset_from_agent_toml(monkeypatch, tmp_path):
    # Written the way `agentbricks tools add sandbox` writes it (downscope is not enabled yet).
    (tmp_path / "agent.toml").write_text(
        'schema_version = 1\n\n[agent]\nframework = "google-adk"\nserver = "agentbricks"\n\n'
        '[[tools]]\nid = "sandbox"\n\n[tools.source]\nkind = "sandbox"\n'
        'service = "system.ai.sandbox"\n\n[tools.policy]\n'
        "databricks_access_token_included = true\n"
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    monkeypatch.setattr(adk_mcp, "workspace_client", _client)

    (toolset,) = adk_mcp.mcp_toolsets(require_approval={"python_exec": True})

    assert isinstance(toolset, adk_mcp.DatabricksSandboxToolset)
    assert toolset.url == (
        "https://example.cloud.databricks.com/ai-gateway/mcp-services/system.ai.sandbox"
    )
    assert toolset.protected_meta() == {"downscope": {}, "databricks_access_token_included": True}
    assert toolset.require_approval == {"python_exec": True}


# ---- Through ADK's Runner, against a real MCP server ------------------------------------------


class _ScriptedModel(BaseLlm):
    model: str = "scripted"

    async def generate_content_async(self, llm_request, stream=False):
        last = llm_request.contents[-1]
        if any(part.function_response for part in last.parts):
            yield LlmResponse(content=types.ModelContent("done"))
            return
        call = types.FunctionCall(id="call-1", name="echo_meta", args={"code": "1 + 1"})
        yield LlmResponse(content=types.ModelContent([types.Part(function_call=call)]))


async def _run(runner, message):
    events = []
    async for event in runner.run_async(user_id="alice", session_id="s1", new_message=message):
        events.append(event)
    return events


def _tool_result(events):
    for event in events:
        for response in event.get_function_responses():
            if response.name == "echo_meta":
                return response.response
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize("gated", [False, True])
async def test_runner_sends_the_policy_on_the_wire(mcp_server, gated):
    toolset = adk_mcp.DatabricksSandboxToolset(
        _record(token=True),
        url=mcp_server.url,
        client=_client(),
        require_approval={"echo_meta": True} if gated else None,
    )
    service = InMemorySessionService()
    runner = Runner(
        app_name="agent",
        agent=LlmAgent(name="agent", model=_ScriptedModel(), tools=[toolset]),
        session_service=service,
        auto_create_session=True,
    )
    try:
        events = await _run(runner, types.UserContent("run it"))
        if gated:
            # Paused: the server is not called until a human approves.
            assert _tool_result(events) == {
                "error": "This tool call requires confirmation, please approve or reject."
            }
            assert mcp_server.calls == []
            session = await service.get_session(app_name="agent", user_id="alice", session_id="s1")
            assert session is not None
            pending = pending_approvals(session.events)
            assert [item["call_id"] for item in pending] == ["call-1"]
            message = approval_message(
                pending, {"decisions": [{"type": "approve", "call_id": "call-1"}]}
            )
            parts = message.parts or []
            assert parts[0].function_response is not None
            assert parts[0].function_response.name == CONFIRMATION_CALL
            events = await _run(runner, message)
        result = _tool_result(events)
    finally:
        await runner.close()

    echoed = json.loads(result["content"][0]["text"])
    assert echoed["code"] == "1 + 1"
    assert echoed["meta"]["downscope"] == {
        "volumes": [{"name": "main.data.files", "permission": "read_only"}]
    }
    assert echoed["meta"]["databricks_access_token_included"] is True
    assert echoed["authorization"] == "Bearer app-token"
