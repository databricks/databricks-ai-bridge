"""Exercise store links through the CLI with the workspace API replaced by a fixture."""

import json
from types import SimpleNamespace
from unittest.mock import create_autospec

import pytest
from click.testing import CliRunner
from databricks.sdk import WorkspaceClient

from databricks_agentbricks.cli.app import agentbricks
from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentkit._api_client import _AgentBricksApiClient

_RESOURCES = "databricks.fe.customagents.resources.enable"
_PREVIEW = "agent_memory_sessions"


@pytest.fixture
def workspace(monkeypatch):
    ws = create_autospec(WorkspaceClient, instance=True)
    ws.config = SimpleNamespace(host="https://ws.example/", workspace_id="123")
    client = _AgentBricksApiClient(workspace_client=ws)
    monkeypatch.setattr(ApiClientProvider, "get", lambda self: client)
    return ws.api_client


@pytest.mark.parametrize("command", ["create", "get", "update"])
@pytest.mark.parametrize(
    ("group", "response", "query"),
    [
        (
            "memory",
            {"name": "memory-stores/m1", "display_name": "support"},
            "resources=memory&memoryStore=memory-stores%2Fm1",
        ),
        (
            "sessions",
            {"name": "session-stores/s1", "session_store_name": "support"},
            "resources=session-store&store=session-stores%2Fs1",
        ),
        (
            "sessions",
            {"session_store_name": "support", "session_store_id": "uuid"},
            "resources=session-store&store=session-stores%2Fsupport",
        ),
    ],
)
def test_link_targets_returned_store(workspace, group, command, response, query):
    workspace.do.side_effect = [response, {"flags": {_RESOURCES: True, _PREVIEW: True}}]
    args = ["--name", "support"] if command == "create" else ["support"]
    if command == "update":
        args += ["--description", "Support"]
    result = CliRunner().invoke(
        agentbricks, [group, "stores", command, *args], terminal_width=180, env={"COLUMNS": "180"}
    )
    assert result.exit_code == 0, result.output
    assert f"https://ws.example/ml/agents?o=123&{query}" in result.output
    assert workspace.do.call_count == 2


@pytest.mark.parametrize("group", ["memory", "sessions"])
@pytest.mark.parametrize(
    "snapshot",
    [{"flags": {_PREVIEW: True}}, {"flags": {_RESOURCES: True}}, RuntimeError("unavailable")],
)
def test_missing_gate_preserves_create_success(workspace, group, snapshot):
    store = "memory-stores/m1" if group == "memory" else "session-stores/s1"
    workspace.do.side_effect = [{"name": store}, snapshot]
    result = CliRunner().invoke(agentbricks, [group, "stores", "create", "--name", "support"])
    assert result.exit_code == 0, result.output
    assert "Created" in result.output
    assert "View in Resources" not in result.output


@pytest.mark.parametrize("group", ["memory", "sessions"])
def test_json_uses_only_store_response(workspace, group):
    store = {"name": "memory-stores/m1" if group == "memory" else "session-stores/s1"}
    workspace.do.return_value = store
    result = CliRunner().invoke(
        agentbricks, ["-o", "json", group, "stores", "create", "--name", "support"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == store
    assert workspace.do.call_count == 1


def test_narrow_terminal_keeps_the_full_url(workspace):
    store_id = "support-sessions-" + "a" * 35
    workspace.do.side_effect = [
        {"name": f"session-stores/{store_id}"},
        {"flags": {_RESOURCES: True, _PREVIEW: True}},
    ]
    result = CliRunner().invoke(
        agentbricks,
        ["sessions", "stores", "create", "--name", store_id],
        terminal_width=80,
        env={"COLUMNS": "80"},
    )
    assert result.exit_code == 0, result.output
    visible_text = "".join(result.output.replace("│", "").split())
    assert (
        f"https://ws.example/ml/agents?o=123&resources=session-store&store=session-stores%2F{store_id}"
        in visible_text
    )
