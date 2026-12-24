"""Unit tests for the deploy bug fixes (ML-69245/69246/69248/69259)."""

from __future__ import annotations

import io
import json
import types
from unittest import mock

import pytest
from click.testing import CliRunner
from databricks.sdk.service.apps import (
    AppResource,
    AppResourceExperiment,
    AppResourceExperimentExperimentPermission,
)
from delete_test_fixtures import fake_workspace_client

from databricks_agentbricks.cli import deploy as deploy_mod
from databricks_agentbricks.clients.apps_client import AppsClient
from databricks_agentbricks.clients.legacy_runtime_store import LakebaseBackend
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.services.deployment.names import DeploymentName, _prefixed_name


class _Ctx:
    profile = "prof"
    output = "text"
    api_client_provider = types.SimpleNamespace(get=lambda: types.SimpleNamespace())


# --- ML-69259 / 69247: deployment-name validation ---------------------------


@pytest.mark.parametrize("bad", ["", "   ", "../../x", "a/b", "a b", "..", "with\ttab"])
def test_validate_deployment_name_rejects_unsafe(bad):
    with pytest.raises(AgentCliError):
        DeploymentName(bad)


def test_validate_deployment_name_accepts_good():
    assert DeploymentName("agent-bricks-agent-1") == "agent-bricks-agent-1"


def test_validate_deployment_name_rejects_too_long():
    with pytest.raises(AgentCliError, match="too long"):
        DeploymentName("agent-bricks-" + "a" * 18)  # 31 chars


def test_validate_deployment_name_accepts_platform_limit():
    name = "a" * 30
    assert DeploymentName(name) == name


# --- deployment prefixes + list filtering -----------------------------------


def test_prefixed_name_adds_prefix_when_absent():
    assert _prefixed_name("foo") == "agent-bricks-foo"


def test_prefixed_name_is_idempotent():
    assert _prefixed_name("agent-bricks-foo") == "agent-bricks-foo"


def test_deployments_list_shows_agent_bricks_apps(monkeypatch):
    apps = {
        "apps": [
            {"name": "agent-bricks-new"},
            {"name": "agent-bricks-foo"},
            {"name": "someone-else-app"},
            {"name": "agent-bricks-bar"},
        ]
    }
    monkeypatch.setattr(
        deploy_mod,
        "_databricks",
        lambda *a, **k: types.SimpleNamespace(returncode=0, stdout=json.dumps(apps), stderr=""),
    )

    class _JsonCtx:
        profile = "prof"
        output = "json"
        api_client_provider = types.SimpleNamespace(get=lambda: types.SimpleNamespace())

    result = CliRunner().invoke(deploy_mod.deployments_list, [], obj=_JsonCtx())
    assert result.exit_code == 0, result.output
    names = {a["name"] for a in json.loads(result.output)}
    assert names == {"agent-bricks-new", "agent-bricks-foo", "agent-bricks-bar"}


def test_deployments_get_rejects_empty_name_without_calling_cli(monkeypatch):
    called = []
    monkeypatch.setattr(deploy_mod, "_databricks", lambda *a, **k: called.append(a))
    result = CliRunner().invoke(deploy_mod.deployments_get, [""], obj=_Ctx())
    assert result.exit_code != 0
    assert "Invalid deployment name" in result.output
    assert called == []  # never shelled out to `databricks apps get`


# --- ML-69246: confirmation on destructive deployment ops --------------------


def _delete_ctx(workspace_client):
    ctx = _Ctx()
    ctx.api_client_provider = types.SimpleNamespace(
        get=lambda: types.SimpleNamespace(workspace_client=workspace_client)
    )
    return ctx


def _apps_cli(called: list, workspace_client):
    """A `databricks` CLI recording each command; `apps delete` removes the fake SDK's App."""

    def run(args, profile, **kwargs):
        called.append(args)
        if args[:2] == ["apps", "delete"]:
            workspace_client.remove_app()
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    return run


def test_delete_aborts_without_confirmation(monkeypatch):
    called = []
    w = fake_workspace_client()
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))
    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp"], obj=_delete_ctx(w), input="n\n"
    )
    assert result.exit_code != 0  # aborted
    assert called == []
    w.workspace.delete.assert_not_called()


def test_delete_proceeds_with_yes(monkeypatch):
    called = []
    w = fake_workspace_client()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))
    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--yes"], obj=_delete_ctx(w)
    )
    assert result.exit_code == 0, result.output
    assert called and called[0][:3] == ["apps", "delete", "myapp"]


_SOURCE = "/Workspace/Users/u@example.com/agentbricks_deployments/myapp"
_APP_YAML = b"""command: ["python", "app.py"]
env:
  - name: AGENT_MEMORY_STORE
    value: mem-123
  - name: AGENT_SESSION_STORE
    value: my-sessions
"""


def _bound_workspace():
    w = fake_workspace_client(
        source_code_path=_SOURCE,
        resources=[
            AppResource(
                name="agentbricks-trace-experiment",
                experiment=AppResourceExperiment(
                    experiment_id="42",
                    permission=AppResourceExperimentExperimentPermission.CAN_EDIT,
                ),
            )
        ],
    )
    w.workspace.download.side_effect = None
    w.workspace.download.return_value = io.BytesIO(_APP_YAML)
    api = types.SimpleNamespace(
        workspace_client=w,
        delete_memory_store=mock.Mock(return_value={}),
        delete_session_store=mock.Mock(return_value={}),
    )
    ctx = _Ctx()
    ctx.api_client_provider = types.SimpleNamespace(get=lambda: api)
    return w, api, ctx


def test_delete_all_removes_the_source_stores_and_experiment(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--delete-all"], obj=ctx, input="y\n"
    )

    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    # The prompt names everything that will go.
    assert "memory store 'mem-123'" in text
    assert "session store 'my-sessions'" in text
    assert "MLflow experiment '42'" in text
    w.workspace.download.assert_called_once_with(f"{_SOURCE}/app.yaml")
    api.delete_memory_store.assert_called_once_with("mem-123")
    api.delete_session_store.assert_called_once_with("my-sessions")
    w.experiments.delete_experiment.assert_called_once_with("42")
    w.workspace.delete.assert_called_once_with(_SOURCE, recursive=True)


def test_delete_keeps_the_stores_and_experiment_by_default(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(deploy_mod.deployments_delete, ["myapp", "--yes"], obj=ctx)

    assert result.exit_code == 0, result.output
    assert called and called[0][:3] == ["apps", "delete", "myapp"]
    w.workspace.download.assert_not_called()
    api.delete_memory_store.assert_not_called()
    api.delete_session_store.assert_not_called()
    w.experiments.delete_experiment.assert_not_called()
    w.workspace.delete.assert_not_called()


def test_delete_experiment_alone_keeps_the_stores(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--yes", "--delete-experiment"], obj=ctx
    )

    assert result.exit_code == 0, result.output
    w.experiments.delete_experiment.assert_called_once_with("42")
    w.workspace.download.assert_not_called()
    api.delete_memory_store.assert_not_called()
    api.delete_session_store.assert_not_called()


def test_delete_memory_store_alone_keeps_the_session_store_and_experiment(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--yes", "--delete-memory-store"], obj=ctx
    )

    assert result.exit_code == 0, result.output
    api.delete_memory_store.assert_called_once_with("mem-123")
    api.delete_session_store.assert_not_called()
    w.experiments.delete_experiment.assert_not_called()


def test_delete_session_store_alone_keeps_the_memory_store(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--yes", "--delete-session-store"], obj=ctx
    )

    assert result.exit_code == 0, result.output
    api.delete_session_store.assert_called_once_with("my-sessions")
    api.delete_memory_store.assert_not_called()
    w.experiments.delete_experiment.assert_not_called()


def test_delete_exits_1_and_prints_the_command_when_a_store_delete_fails(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    api.delete_memory_store.side_effect = AgentCliError(
        "permission denied", error_code="PERMISSION_DENIED"
    )
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete, ["myapp", "--yes", "--delete-all"], obj=ctx
    )

    assert result.exit_code == 1
    text = " ".join(result.output.split())
    assert "Could not delete memory store 'mem-123': permission denied" in text
    assert "agentbricks memory stores delete mem-123" in text
    # The other resources still go.
    api.delete_session_store.assert_called_once_with("my-sessions")
    w.experiments.delete_experiment.assert_called_once_with("42")


def test_delete_json_reports_each_resource(monkeypatch):
    called = []
    w, api, ctx = _bound_workspace()
    ctx.output = "json"
    api.delete_session_store.side_effect = AgentCliError("gone", error_code="NOT_FOUND")
    monkeypatch.setattr(deploy_mod, "_USE_MANAGED_RUNTIME_STORE", False)
    monkeypatch.setattr(deploy_mod, "_databricks", _apps_cli(called, w))

    result = CliRunner().invoke(
        deploy_mod.deployments_delete,
        [
            "myapp",
            "--yes",
            "--delete-memory-store",
            "--delete-session-store",
            "--delete-experiment",
        ],
        obj=ctx,
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["resources"] == [
        {"kind": "memory_store", "name": "mem-123", "status": "deleted", "error": None},
        {"kind": "session_store", "name": "my-sessions", "status": "already_gone", "error": None},
        {"kind": "experiment", "name": "42", "status": "deleted", "error": None},
    ]


def test_delete_help_says_what_is_deleted_and_kept():
    result = CliRunner().invoke(deploy_mod.deployments_delete, ["--help"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    for flag in (
        "--delete-memory-store",
        "--delete-session-store",
        "--delete-experiment",
        "--delete-all",
    ):
        assert flag in text
    assert "By default the deployment's source folder, memory store, session store and" in text
    assert "The Lakebase project the stores live in is never deleted." in text


# --- ML-69245: postgres resources are MERGED, not replaced -------------------


def test_apply_postgres_resources_preserves_existing_and_updates_ours(monkeypatch):
    # A typed backend whose postgres_resource() is named "postgres".
    backend = LakebaseBackend(
        project="p",
        branch="production",
        endpoint_id="primary",
        database="db-new",
        schema="public",
        tables=(),
        resource_name="postgres",
    )
    existing = {
        "resources": [
            {"name": "sql-warehouse", "sql_warehouse": {"id": "w1"}},  # user-owned, must survive
            {"name": "postgres", "postgres": {"database": "db-old"}},  # ours, must be replaced
        ]
    }
    calls = {}

    def fake_databricks(args, profile, **kw):
        if args[:2] == ["apps", "get"]:
            return types.SimpleNamespace(returncode=0, stdout=json.dumps(existing), stderr="")
        # the update call
        calls["update"] = args
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    client = AppsClient("prof", runner=fake_databricks)
    assert client.attach_postgres_backends("myapp", [backend]) is None

    payload = json.loads(calls["update"][calls["update"].index("--json") + 1])
    names = [r["name"] for r in payload["app"]["resources"]]
    assert "sql-warehouse" in names  # preserved
    assert names.count("postgres") == 1  # not duplicated
    pg = next(r for r in payload["app"]["resources"] if r["name"] == "postgres")
    assert "db-new" in pg["postgres"]["database"]  # updated to ours
