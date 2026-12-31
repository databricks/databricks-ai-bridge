"""agent.toml MCP, UC function, and Genie One bindings become ADK toolsets with approval gating."""

import logging
from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")
pytest.importorskip("mcp", reason="Requires databricks-agentbricks[google-adk]")

from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.tools.mcp_tool import McpToolset  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import mcp_server  # noqa: E402, F401

from databricks_agentkit.google_adk import mcp as adk_mcp  # noqa: E402
from databricks_agentkit.google_adk.events import (  # noqa: E402
    approval_message,
    pending_approvals,
)
from databricks_agentkit.runtime.auth import AuthError  # noqa: E402

HOST = "https://example.cloud.databricks.com"


def _client(token="app-token"):
    return SimpleNamespace(
        config=SimpleNamespace(
            host=f"{HOST}/", authenticate=lambda: {"Authorization": f"Bearer {token}"}
        )
    )


def _manifest(tmp_path, monkeypatch, tools):
    (tmp_path / "agent.toml").write_text(
        'schema_version = 1\n\n[agent]\nframework = "google-adk"\nserver = "agentbricks"\n\n'
        + tools
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))


_BINDINGS = """
[[tools]]
id = "search"

[tools.source]
kind = "mcp"
service = "system.ai.you-com"

[[tools]]
id = "lookup"

[tools.source]
kind = "uc_function"
function = "main.tools.lookup"

[[tools]]
id = "genie"

[tools.source]
kind = "genie_one"
"""


def test_bindings_become_mcp_toolsets_with_their_urls(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, _BINDINGS)
    monkeypatch.setattr(adk_mcp, "workspace_client", _client)

    toolsets = cast(list[Any], adk_mcp.mcp_toolsets())

    assert all(isinstance(toolset, McpToolset) for toolset in toolsets)
    assert [toolset.integration_id for toolset in toolsets] == ["search", "lookup", "genie"]
    assert [toolset._connection_params.url for toolset in toolsets] == [
        f"{HOST}/ai-gateway/mcp-services/system.ai.you-com",
        f"{HOST}/api/2.0/mcp/functions/main/tools/lookup",
        f"{HOST}/api/2.0/mcp/genie",
    ]


def test_extra_toolsets_follow_the_declared_ones(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, "")
    extra = object()

    assert adk_mcp.mcp_toolsets([cast(Any, extra)]) == [extra]


def test_header_provider_sends_fresh_auth_and_workspace_routing(tmp_path, monkeypatch):
    _manifest(tmp_path, monkeypatch, _BINDINGS)
    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "123")
    tokens = iter(["token-1", "token-2"])
    client = SimpleNamespace(
        config=SimpleNamespace(
            host=HOST, authenticate=lambda: {"Authorization": f"Bearer {next(tokens)}"}
        )
    )
    monkeypatch.setattr(adk_mcp, "workspace_client", lambda: client)
    toolset = cast(Any, adk_mcp.mcp_toolsets()[0])

    assert toolset._header_provider(None) == {
        "Authorization": "Bearer token-1",
        "X-Databricks-Org-Id": "123",
    }
    assert toolset._header_provider(None)["Authorization"] == "Bearer token-2"


def test_request_user_bindings_use_the_request_client(tmp_path, monkeypatch):
    _manifest(
        tmp_path,
        monkeypatch,
        '[[tools]]\nid = "search"\nauth = "user"\n\n[tools.source]\nkind = "mcp"\n'
        'service = "system.ai.you-com"\n',
    )
    modes = []

    def client_for(mode):
        modes.append(mode)
        return _client(token="user-token")

    (toolset,) = cast(list[Any], adk_mcp.mcp_toolsets(workspace_client_for=client_for))

    assert modes == ["user"]
    assert toolset._header_provider(None) == {"Authorization": "Bearer user-token"}


def test_deployed_request_user_binding_without_a_resolver_fails_closed(tmp_path, monkeypatch):
    _manifest(
        tmp_path,
        monkeypatch,
        '[[tools]]\nid = "search"\nauth = "user"\n\n[tools.source]\nkind = "mcp"\n'
        'service = "system.ai.you-com"\n',
    )
    monkeypatch.setenv("DATABRICKS_APP_NAME", "agent-bricks-demo")

    with pytest.raises(AuthError) as raised:
        adk_mcp.mcp_toolsets()

    assert raised.value.code == "MCP_USER_AUTHORIZATION_MISSING"


class _Tool:
    def __init__(self, name):
        self.name, self.description = name, f"{name} tool"
        self.is_long_running, self.custom_metadata = False, None


def _toolset(*, request_user=False, approval=None):
    return adk_mcp._DatabricksMcpToolset(
        integration_id="search",
        url=f"{HOST}/ai-gateway/mcp-services/system.ai.you-com",
        client=cast(Any, _client()),
        request_user=request_user,
        require_approval=approval or {},
    )


@pytest.mark.asyncio
async def test_only_listed_tools_require_approval(monkeypatch):
    async def listed(self, readonly_context=None):
        return [_Tool("search"), _Tool("fetch")]

    monkeypatch.setattr(McpToolset, "get_tools", listed)

    tools = await _toolset(approval={"search": True}).get_tools()

    assert [tool.name for tool in tools] == ["search", "fetch"]
    assert await tools[0].check_require_confirmation({}, None) is True
    # Ungated app-auth tools are ADK's own McpTool, unwrapped.
    assert isinstance(tools[1], _Tool)


@pytest.mark.asyncio
async def test_app_listing_failure_skips_the_server(monkeypatch, caplog):
    async def failing(self, readonly_context=None):
        raise ConnectionError("unreachable")

    monkeypatch.setattr(McpToolset, "get_tools", failing)

    with caplog.at_level(logging.WARNING):
        assert await _toolset().get_tools() == []
    assert "continuing without it" in caplog.text


@pytest.mark.asyncio
async def test_request_user_listing_failure_raises_auth_error(monkeypatch):
    async def denied(self, readonly_context=None):
        raise PermissionError("HTTP error 403")

    monkeypatch.setattr(McpToolset, "get_tools", denied)

    with pytest.raises(AuthError) as raised:
        await _toolset(request_user=True).get_tools()

    assert raised.value.code == "MCP_PERMISSION_DENIED"


# ---- A gated MCP tool through ADK's Runner, against a real MCP server ------------------------


class _ScriptedModel(BaseLlm):
    model: str = "scripted"

    async def generate_content_async(self, llm_request, stream=False):
        if any(part.function_response for part in llm_request.contents[-1].parts):
            yield LlmResponse(content=types.ModelContent("done"))
            return
        call = types.FunctionCall(id="call-1", name="echo_meta", args={"code": "ls"})
        yield LlmResponse(content=types.ModelContent([types.Part(function_call=call)]))


async def _run(runner, message):
    return [
        event
        async for event in runner.run_async(user_id="alice", session_id="s1", new_message=message)
    ]


def _result(events):
    for event in events:
        for response in event.get_function_responses():
            if response.name == "echo_meta":
                return response.response
    return None


@pytest.mark.asyncio
@pytest.mark.parametrize(("decision", "calls"), [("approve", ["ls"]), ("reject", [])])
async def test_gated_mcp_tool_pauses_until_approved(mcp_server, decision, calls):
    toolset = adk_mcp._DatabricksMcpToolset(
        integration_id="search",
        url=mcp_server.url,
        client=cast(Any, _client()),
        request_user=False,
        require_approval={"echo_meta": True},
    )
    service = InMemorySessionService()
    runner = Runner(
        app_name="agent",
        agent=LlmAgent(name="agent", model=_ScriptedModel(), tools=[toolset]),
        session_service=service,
        auto_create_session=True,
    )
    try:
        await _run(runner, types.UserContent("list files"))
        assert mcp_server.calls == []
        session = await service.get_session(app_name="agent", user_id="alice", session_id="s1")
        assert session is not None
        pending = pending_approvals(session.events)
        assert [(item["name"], item["call_id"]) for item in pending] == [("echo_meta", "call-1")]

        events = await _run(
            runner,
            approval_message(pending, {"decisions": [{"type": decision, "call_id": "call-1"}]}),
        )
    finally:
        await runner.close()

    assert mcp_server.calls == calls
    if decision == "reject":
        assert _result(events) == {"error": "This tool call is rejected."}
    else:
        assert "Bearer app-token" in _result(events)["content"][0]["text"]
