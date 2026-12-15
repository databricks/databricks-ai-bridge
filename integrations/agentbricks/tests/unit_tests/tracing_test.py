"""Unit tests for `agentbricks tracing`: configure/disable binding, experiment provisioning, list/get.

Tracing is managed MLflow tracing, bound by experiment **name** (portable across workspaces). The pure
surface (default_experiment_name, experiment_url) is tested directly; the mlflow-backed paths are
exercised with a mocked `_mlflow` (the hermetic env shouldn't touch a real workspace).
"""

from __future__ import annotations

import json
import os
import pathlib
import re
import types
from unittest import mock

import pytest
from click.testing import CliRunner
from databricks.sdk.errors import Cancelled, InternalError, NotFound, PermissionDenied

from databricks_agentbricks.cli import tracing as tracing_mod
from databricks_agentbricks.clients import local_tracing_client, mlflow_trace_client, tracing_client
from databricks_agentbricks.clients.local_tracing_client import LocalTracingStart
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.projects.agent_project import AgentProject

_AGENT_TOML = 'schema_version = 1\n\n[agent]\nframework = "openai"\nserver = "agentbricks"\n'


def _not_found_exc():
    """The MlflowException MLflow's id lookup raises for a missing experiment (not a None return)."""
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

    return MlflowException("Experiment does not exist.", error_code=RESOURCE_DOES_NOT_EXIST)


class _Ctx:
    """Stand-in for CliContext: tracing reads .profile / .output, and .client() for the list default."""

    def __init__(self, output: str = "text", profile=None, user="me@example.com", client=None):
        self.output = output
        self.profile = profile
        self._user = user
        self._client = client

    def client(self):
        return self._client or mock.Mock(current_user=self._user, host="https://ws")


def _project(tmp_path: pathlib.Path, *, experiment_name: str | None = None):
    body = _AGENT_TOML
    if experiment_name:
        body += f'\n[tracing]\nexperiment_name = "{experiment_name}"\n'
    (tmp_path / "agent.toml").write_text(body)
    return tmp_path


# --- pure surface -----------------------------------------------------------


def test_default_experiment_name_is_per_project_under_shared():
    # Under /Shared (username-free, workspace-independent), not the user's home.
    assert tracing_mod.default_experiment_name("my-agent") == "/Shared/agentbricks_traces/my-agent"
    # an optional token (shared with the store names) disambiguates like-named projects
    assert (
        tracing_mod.default_experiment_name("My Agent!", "abc123")
        == "/Shared/agentbricks_traces/my-agent-abc123"
    )


def test_default_experiment_name_requires_project():
    with pytest.raises(AgentCliError):
        tracing_mod.default_experiment_name(None)


def test_experiment_url_builds_traces_tab_link():
    assert (
        tracing_mod.experiment_url("https://ws.databricks.com/", "123")
        == "https://ws.databricks.com/ml/experiments/123?compareRunsMode=TRACES"
    )
    assert tracing_mod.experiment_url(None, "123") is None
    assert tracing_mod.experiment_url("unknown", "123") is None


# --- create_experiment_idempotent ------------------------------------------------------


def test_create_experiment_idempotent_creates_parent_dir_for_nested_path():
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None  # doesn't exist yet
    mlflow.create_experiment.return_value = "eid-1"
    client = mock.Mock()
    with mock.patch.object(tracing_client, "_mlflow", return_value=mlflow):
        result = tracing_mod.create_experiment_idempotent(
            None, client, "/Shared/agentbricks_traces/demo"
        )
    # a newly created experiment is always managed -> no UC tables
    assert result == tracing_mod.ResolvedTraceExperiment(
        experiment_id="eid-1", tables=tracing_mod.MLflowTraceTables()
    )
    # the intermediate workspace folder is created before the experiment (mlflow won't make it)
    client.ensure_workspace_dir.assert_called_once_with("/Shared/agentbricks_traces")


def test_create_experiment_idempotent_reuses_existing_without_mkdir():
    mlflow = mock.Mock()
    # A managed (non-UC) experiment carries no UC destination tag.
    mlflow.get_experiment_by_name.return_value = mock.Mock(experiment_id="eid-2", tags={})
    client = mock.Mock()
    with mock.patch.object(tracing_client, "_mlflow", return_value=mlflow):
        assert tracing_mod.create_experiment_idempotent(None, client, "/Shared/x") == (
            tracing_mod.ResolvedTraceExperiment(
                experiment_id="eid-2", tables=tracing_mod.MLflowTraceTables()
            )
        )
    client.ensure_workspace_dir.assert_not_called()  # existing experiment -> no dir work
    mlflow.create_experiment.assert_not_called()


# The experiment tags MLflow sets on a UC-backed experiment (values verified against a real
# e2-dogfood UC experiment: per-kind base-table tags plus the "unified" tag naming a read-side VIEW).
_DEST_TAG = "mlflow.experiment.databricksTraceDestinationPath"
_SPAN_TAG = "mlflow.experiment.databricksTraceSpanStorageTable"
_LOG_TAG = "mlflow.experiment.databricksTraceLogStorageTable"
_ANNOTATION_TAG = "mlflow.experiment.databricksTraceAnnotationStorageTable"
_UNIFIED_TAG = "mlflow.experiment.databricksTraceStorageTable"


def test_create_experiment_idempotent_returns_uc_tables():
    # A hand-edited agent.toml can name a UC-backed experiment; deploy supports exporting to one, so
    # provisioning returns its id together with the UC OTEL tables the app must be granted MODIFY on.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-uc",
        tags={
            _DEST_TAG: "cat.schema.pfx",
            _SPAN_TAG: "cat.schema.pfx_otel_spans",
            _LOG_TAG: "cat.schema.pfx_otel_logs",
            _ANNOTATION_TAG: "cat.schema.pfx_otel_annotations",
            _UNIFIED_TAG: "cat.schema.mlflow_experiment_trace_unified",
        },
    )
    client = mock.Mock()
    with mock.patch.object(tracing_client, "_mlflow", return_value=mlflow):
        result = tracing_mod.create_experiment_idempotent(None, client, "/Shared/uc")
    # The per-kind base tables; the "unified" VIEW tag is excluded.
    assert result == tracing_mod.ResolvedTraceExperiment(
        experiment_id="eid-uc",
        tables=tracing_mod.MLflowTraceTables(
            spans="cat.schema.pfx_otel_spans",
            logs="cat.schema.pfx_otel_logs",
            annotations="cat.schema.pfx_otel_annotations",
            metrics="cat.schema.pfx_otel_metrics",
        ),
    )
    client.ensure_workspace_dir.assert_not_called()  # existing experiment -> no dir work
    mlflow.create_experiment.assert_not_called()


# --- provision_trace_experiment: UC-based tracing by default --------------------------
#
# The fixtures below carry the SHARED schema-table tags (mlflow_experiment_trace_* tables, 2-part
# catalog.schema destination) that the v4 link stamps; they stand in for the existing
# experiments a workspace already holds. New provisioning links per-experiment table-prefix
# locations instead (see _prefix_linked_experiment).


def _setting_not_found():
    """The SDK NotFound error the platform raises for an unset setting or an unavailable API."""
    from databricks.sdk.errors import NotFound

    return NotFound("not found")


def _fake_workspace(
    *,
    catalog="uc_catalog",
    catalog_error=None,
    assigned_catalog=None,
    assignment_error=None,
    workspace_id="6051921418418893",
):
    """A fake workspace client: setting GETs, the metastore assignment, and the REST transport.

    A ``*_error`` is raised by that read instead of a value (the resolver reads the catalog
    setting first, then the metastore assignment). A value of ``None`` means the setting exists
    but its string value is empty. ``assigned_catalog``/``assignment_error`` shape the metastore
    assignment read (the default-catalog fallback), and ``workspace_id`` feeds the table prefix.
    """
    workspace = mock.Mock()
    workspace.config.workspace_id = workspace_id
    get = workspace.settings.default_namespace.get
    if catalog_error is not None:
        get.side_effect = catalog_error
    else:
        get.return_value = types.SimpleNamespace(namespace=types.SimpleNamespace(value=catalog))
    if assignment_error is not None:
        workspace.metastores.current.side_effect = assignment_error
    else:
        workspace.metastores.current.return_value = types.SimpleNamespace(
            workspace_id=int(workspace_id) if workspace_id else 0,
            metastore_id="m-1",
            default_catalog_name=assigned_catalog,
        )
    return workspace


def _uc_linked_experiment(experiment_id: str, location: str = "uc_catalog.default"):
    """An experiment carrying the tags MLflow's v4 schema link stamps (one shared table set)."""
    return types.SimpleNamespace(
        experiment_id=experiment_id,
        tags={
            _DEST_TAG: location,
            _SPAN_TAG: f"{location}.mlflow_experiment_trace_otel_spans",
            _LOG_TAG: f"{location}.mlflow_experiment_trace_otel_logs",
            _ANNOTATION_TAG: f"{location}.mlflow_experiment_trace_otel_annotations",
            _UNIFIED_TAG: f"{location}.mlflow_experiment_trace_unified",
        },
    )


def _prefix_linked_experiment(
    experiment_id: str, *, workspace_id: str = "6051921418418893", catalog: str = "uc_catalog"
):
    """An experiment carrying the tags MLflow's v5 table-prefix link stamps.

    The destination is the 3-part catalog.schema.prefix and the tables are the per-experiment
    ``{prefix}_otel_*`` ones; the unified-view tag points at the (shared) charts view.
    """
    prefix = f"experiment_{workspace_id}_{experiment_id}"
    location = f"{catalog}.default.{prefix}"
    return types.SimpleNamespace(
        experiment_id=experiment_id,
        tags={
            _DEST_TAG: location,
            _SPAN_TAG: f"{location}_otel_spans",
            _LOG_TAG: f"{location}_otel_logs",
            _ANNOTATION_TAG: f"{location}_otel_annotations",
            _UNIFIED_TAG: f"{catalog}.default.mlflow_experiment_trace_unified",
        },
    )


def _defaults_workspace_client(workspace) -> mock.Mock:
    """An api client whose workspace client is ``workspace`` (the settings surface under test)."""
    return mock.Mock(workspace_client=workspace)


def _provision(mlflow, workspace=None):
    """Run provision_trace_experiment with a mocked mlflow module against ``workspace``'s settings.

    The default workspace carries a default catalog (the linking cases); tests covering a
    fallback reason pass their own. Returns the provisioned result.
    """
    if workspace is None:
        workspace = _fake_workspace()
    client = _defaults_workspace_client(workspace)
    with mock.patch.object(tracing_client, "_mlflow", return_value=mlflow):
        return tracing_client.provision_trace_experiment(None, client, "/Shared/x")


def test_provision_links_a_new_experiment_to_uc_when_a_default_catalog_exists():
    # A fresh experiment in a workspace with a default catalog is linked to UC under
    # <default catalog>.default, and the result carries the linked experiment's per-experiment
    # UC OTEL tables so deploy grants the app MODIFY on them. The link goes through MLflow's
    # v5 locations API with mlflow's own payloads: CreateLocation for the per-experiment tables
    # (no warehouse - reads resolve their own compute), then the experiment link.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-link re-read
        None,
        _prefix_linked_experiment("eid-new"),
    ]
    mlflow.create_experiment.return_value = "eid-new"
    workspace = _fake_workspace()
    client = _defaults_workspace_client(workspace)
    with mock.patch.object(tracing_client, "_mlflow", return_value=mlflow):
        result = tracing_client.provision_trace_experiment(None, client, "/Shared/x")
    prefix = "experiment_6051921418418893_eid-new"
    location = {
        "catalog_name": "uc_catalog",
        "schema_name": "default",
        "table_prefix": prefix,
    }
    assert workspace.api_client.do.call_args_list == [
        mock.call(
            "POST",
            "/api/5.0/mlflow/tracing/locations",
            body={"uc_table_prefix": location},
        ),
        mock.call(
            "POST",
            "/api/5.0/mlflow/experiments/eid-new/trace-location:link",
            body={"experiment_id": "eid-new", "uc_table_prefix": location},
        ),
    ]
    workspace.settings.default_warehouse_id.get.assert_not_called()
    workspace.warehouses.get.assert_not_called()
    assert result == tracing_mod.ResolvedTraceExperiment(
        experiment_id="eid-new",
        tables=tracing_mod.MLflowTraceTables(
            spans=f"uc_catalog.default.{prefix}_otel_spans",
            logs=f"uc_catalog.default.{prefix}_otel_logs",
            annotations=f"uc_catalog.default.{prefix}_otel_annotations",
            metrics=f"uc_catalog.default.{prefix}_otel_metrics",
        ),
    )
    assert result.uc_note is None
    client.ensure_workspace_dir.assert_called_once_with("/Shared")


def test_provision_keeps_a_new_experiment_managed_with_no_default_catalog_set():
    # No default catalog anywhere (neither the setting nor the metastore assignment has one) -> the
    # experiment stays managed, the deploy is not blocked, and the short reason rides along.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace(catalog_error=_setting_not_found())
    result = _provision(mlflow, workspace)
    workspace.api_client.do.assert_not_called()
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == "the workspace has no default catalog"


def test_provision_falls_back_when_setting_reads_fail():
    # A detection error (permission, API off, network) is a reason, not an exception: the experiment
    # stays managed and the deploy proceeds.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None
    mlflow.create_experiment.return_value = "eid-1"
    result = _provision(
        mlflow,
        _fake_workspace(
            catalog_error=PermissionError("settings api disabled"),
            assignment_error=PermissionError("metastores api disabled"),
        ),
    )
    assert result.experiment_id == "eid-1"
    assert result.uc_note is not None
    assert "could not be read" in result.uc_note


def test_provision_falls_back_when_link_fails(monkeypatch):
    # Linking is best-effort: when the re-read keeps confirming the experiment carries no UC
    # tags (e.g. schema permissions or a gated tracing API blocked the link), the managed
    # experiment is kept and the reason reported, instead of failing the deploy.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})  # visible, not UC-linked
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = RuntimeError("no USE_SCHEMA")
    result = _provision(mlflow, workspace)
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note is not None
    assert "uc_catalog.default" in result.uc_note
    assert mlflow.get_experiment_by_name.call_count == 1 + attempts  # empty reads retried too


def test_provision_degrades_to_managed_when_the_locations_api_is_unavailable(monkeypatch):
    # A workspace whose backend lacks the v5 locations API (preview off, older MLflow) answers
    # the create with ENDPOINT_NOT_FOUND: the deploy keeps the managed trace store and reports
    # the short reason instead of failing.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = _setting_not_found()
    result = _provision(mlflow, workspace)
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note is not None
    assert "uc_catalog.default" in result.uc_note


def test_provision_falls_back_when_the_location_create_fails(monkeypatch):
    # A create failure of any kind is definitive: the link request never went out, so the
    # experiment is not UC-linked, and the deploy falls back to managed tracing.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = RuntimeError("no CREATE_TABLE")
    result = _provision(mlflow, workspace)
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == "linking the experiment to uc_catalog.default failed (no CREATE_TABLE)"
    # The link call never ran: only the create endpoint was reached.
    assert [call.args[1] for call in workspace.api_client.do.call_args_list] == [
        "/api/5.0/mlflow/tracing/locations"
    ]


@pytest.mark.parametrize("rejection", [PermissionDenied("no MODIFY"), NotFound("no experiment")])
def test_provision_falls_back_when_the_link_call_is_rejected(monkeypatch, rejection):
    # A 4xx rejection of the link request is definitive (the request cannot have committed),
    # so with the re-read confirming no UC tags the deploy falls back to managed tracing.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = [None, rejection]  # create ok, link rejected
    result = _provision(mlflow, workspace)
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == f"linking the experiment to uc_catalog.default failed ({rejection})"
    # A definitive rejection is never retried: one create, one link, no backoff.
    assert len(workspace.api_client.do.call_args_list) == 2


@pytest.mark.parametrize(
    "failure",
    [InternalError("db down"), TimeoutError("timed out"), Cancelled("client closed")],
)
def test_provision_falls_back_when_an_ambiguous_link_failure_persists(monkeypatch, failure):
    # A 5xx, transport failure, or cancelled request is retried (it may have committed, and
    # relinking the same destination is idempotent); once the retries run out and the re-read
    # keeps confirming no UC tags, the link cannot have landed, so the deploy keeps the
    # managed fallback and the note says the link failed after its attempts.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()

    def _do(method, path, body=None):
        if path.endswith(":link"):
            raise failure  # every link attempt fails ambiguously
        return None

    workspace.api_client.do.side_effect = _do
    result = _provision(mlflow, workspace)
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == (
        f"linking the experiment to uc_catalog.default failed after "
        f"{tracing_client._LINK_RETRY_ATTEMPTS} attempts ({failure})"
    )
    # The link was attempted once per retry, never past the budget.
    links = [
        call for call in workspace.api_client.do.call_args_list if call.args[1].endswith(":link")
    ]
    assert len(links) == tracing_client._LINK_RETRY_ATTEMPTS


def test_provision_keeps_grants_when_an_ambiguous_failure_lands_the_link(monkeypatch):
    # The ambiguous failure did commit: the re-read confirms the UC tags, so the tables are
    # returned (the app keeps its MODIFY grants) and the note says the experiment is UC-linked.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-failure re-read
        None,
        _prefix_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()

    def _do(method, path, body=None):
        if path.endswith(":link"):
            raise InternalError("db down")  # every attempt fails late
        return None

    workspace.api_client.do.side_effect = _do
    result = _provision(mlflow, workspace)
    prefix = "experiment_6051921418418893_eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables(
        spans=f"uc_catalog.default.{prefix}_otel_spans",
        logs=f"uc_catalog.default.{prefix}_otel_logs",
        annotations=f"uc_catalog.default.{prefix}_otel_annotations",
        metrics=f"uc_catalog.default.{prefix}_otel_metrics",
    )
    assert result.uc_note == (
        "linking the experiment to uc_catalog.default reported an error (db down); "
        "the experiment is UC-linked"
    )


def test_provision_retries_an_ambiguous_link_failure_until_it_lands(monkeypatch):
    # A transient ambiguous failure converges: the retry that lands returns the tables with no
    # note (the same result as a first-try link), with linear backoff between the attempts.
    sleeps = []
    monkeypatch.setattr(tracing_client.time, "sleep", sleeps.append)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-link re-read
        None,
        _prefix_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    link_failures = [InternalError("db down"), InternalError("db down")]

    def _do(method, path, body=None):
        if path.endswith(":link") and link_failures:
            raise link_failures.pop(0)
        return None

    workspace.api_client.do.side_effect = _do
    result = _provision(mlflow, workspace)
    assert result.uc_note is None
    assert result.tables.spans == "uc_catalog.default.experiment_6051921418418893_eid-1_otel_spans"
    assert sleeps == [
        tracing_client._LINK_RETRY_BACKOFF_S,
        tracing_client._LINK_RETRY_BACKOFF_S * 2,
    ]


def test_provision_uses_the_configured_workspace_id_without_a_lookup():
    # The config's workspace id feeds the per-experiment prefix directly; the SDK's own
    # discovery (a SCIM Me round-trip) is never paid for it.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-link re-read
        None,
        _prefix_linked_experiment("eid-new"),
    ]
    mlflow.create_experiment.return_value = "eid-new"
    workspace = _fake_workspace()
    result = _provision(mlflow, workspace)
    workspace.get_workspace_id.assert_not_called()
    assert (
        result.tables.spans == "uc_catalog.default.experiment_6051921418418893_eid-new_otel_spans"
    )


def test_provision_resolves_the_workspace_id_when_host_metadata_missed_it():
    # Host metadata can leave config.workspace_id unset while authenticated APIs still work:
    # the SDK's get_workspace_id() (an int, from the X-Databricks-Org-Id header) resolves the
    # id and the prefix uses it.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-link re-read
        None,
        _prefix_linked_experiment("eid-new"),
    ]
    mlflow.create_experiment.return_value = "eid-new"
    workspace = _fake_workspace(workspace_id=None)
    workspace.get_workspace_id.return_value = 6051921418418893
    result = _provision(mlflow, workspace)
    workspace.get_workspace_id.assert_called_once()
    assert (
        result.tables.spans == "uc_catalog.default.experiment_6051921418418893_eid-new_otel_spans"
    )


def test_provision_falls_back_when_the_workspace_id_is_unresolvable(monkeypatch):
    # The per-experiment table prefix is workspace-scoped so experiment ids cannot collide
    # across workspaces sharing a metastore; with neither the config id nor the SDK's discovery
    # resolving one there is no safe prefix, the link never runs, and the deploy falls back to
    # managed tracing (not the recoverable error: no call has gone out).
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace(workspace_id=None)
    workspace.get_workspace_id.side_effect = RuntimeError("scim unavailable")
    result = _provision(mlflow, workspace)
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == (
        "linking the experiment to uc_catalog.default failed "
        "(Could not resolve the workspace id for the experiment's trace tables.)"
    )
    # Resolution happens before any link call: no create, no link.
    assert workspace.api_client.do.call_args_list == []


def test_provision_falls_back_when_the_resolved_workspace_id_is_invalid(monkeypatch):
    # A discovery result that is not a plain decimal id is unusable for a table prefix: the
    # link never runs and the deploy keeps the managed fallback.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace(workspace_id=None)
    workspace.get_workspace_id.return_value = "not-a-number"  # invalid for a table prefix
    result = _provision(mlflow, workspace)
    assert result.tables == tracing_mod.MLflowTraceTables()
    assert result.uc_note == (
        "linking the experiment to uc_catalog.default failed "
        "(Could not resolve the workspace id for the experiment's trace tables.)"
    )
    assert workspace.api_client.do.call_args_list == []


def test_provision_keeps_grants_when_the_link_lands_but_reports_an_error():
    # The locations API can raise AFTER the link already landed (e.g. while the GenAI views are
    # created). The re-read then finds the UC table tags, so the tables are still returned (the
    # app keeps its MODIFY grants) and the note says the experiment is UC-linked rather than
    # falling back to the managed store.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the post-failure re-read
        None,
        _prefix_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = RuntimeError("view build failed")
    result = _provision(mlflow, workspace)
    assert result.experiment_id == "eid-1"
    prefix = "experiment_6051921418418893_eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables(
        spans=f"uc_catalog.default.{prefix}_otel_spans",
        logs=f"uc_catalog.default.{prefix}_otel_logs",
        annotations=f"uc_catalog.default.{prefix}_otel_annotations",
        metrics=f"uc_catalog.default.{prefix}_otel_metrics",
    )
    assert result.uc_note is not None
    assert "reported an error" in result.uc_note
    assert "UC-linked" in result.uc_note


def test_provision_never_relinks_an_existing_experiment():
    # An experiment that already exists keeps its recorded trace config - existing agents are never
    # silently migrated to UC, even when the workspace qualifies and the experiment is still managed.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-existing", tags={}
    )
    workspace = _fake_workspace()
    result = _provision(mlflow, workspace)
    mlflow.create_experiment.assert_not_called()
    workspace.api_client.do.assert_not_called()
    assert result == tracing_mod.ResolvedTraceExperiment(
        experiment_id="eid-existing", tables=tracing_mod.MLflowTraceTables()
    )
    assert result.uc_note is None


def test_provision_returns_an_existing_uc_backed_experiment_untouched():
    # An existing experiment that is already UC-backed keeps that configuration: its OTEL tables
    # are returned so the app still gets its MODIFY grants, with no link call and no note. The
    # v4 schema-shaped tags stand in for any pre-existing UC experiment.
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = _uc_linked_experiment("eid-existing")
    workspace = _fake_workspace()
    result = _provision(mlflow, workspace)
    mlflow.create_experiment.assert_not_called()
    workspace.api_client.do.assert_not_called()
    assert result == tracing_mod.ResolvedTraceExperiment(
        experiment_id="eid-existing",
        tables=tracing_mod.MLflowTraceTables(
            spans="uc_catalog.default.mlflow_experiment_trace_otel_spans",
            logs="uc_catalog.default.mlflow_experiment_trace_otel_logs",
            annotations="uc_catalog.default.mlflow_experiment_trace_otel_annotations",
            metrics="uc_catalog.default.mlflow_experiment_trace_otel_metrics",
        ),
    )
    assert result.uc_note is None


def test_provision_recovers_when_the_post_link_reread_fails_once(monkeypatch):
    # A flaky re-read that succeeds within the retry budget still yields the UC tables, so the
    # app keeps its MODIFY grants and the deploy is not disturbed.
    sleeps = []
    monkeypatch.setattr(tracing_client.time, "sleep", sleeps.append)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, flaky, then the linked experiment
        None,
        ConnectionError("flaky read"),
        _uc_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    result = _provision(mlflow)
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables(
        spans="uc_catalog.default.mlflow_experiment_trace_otel_spans",
        logs="uc_catalog.default.mlflow_experiment_trace_otel_logs",
        annotations="uc_catalog.default.mlflow_experiment_trace_otel_annotations",
        metrics="uc_catalog.default.mlflow_experiment_trace_otel_metrics",
    )
    assert result.uc_note is None
    assert mlflow.get_experiment_by_name.call_count == 3  # the lookup plus two re-reads
    assert sleeps == [tracing_client._LINKED_TABLE_READ_RETRY_S]


def test_provision_skips_the_backoff_when_the_first_reread_confirms(monkeypatch):
    # The common path - the link lands and the very first re-read already sees the tags - pays
    # none of the retry backoff.
    sleeps = []
    monkeypatch.setattr(tracing_client.time, "sleep", sleeps.append)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, then the linked experiment
        None,
        _uc_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    result = _provision(mlflow)
    assert result.uc_note is None
    assert result.tables.spans == "uc_catalog.default.mlflow_experiment_trace_otel_spans"
    assert mlflow.get_experiment_by_name.call_count == 2
    assert sleeps == []


def test_provision_recovers_when_the_first_reread_shows_no_uc_tags(monkeypatch):
    # A first re-read that still shows pre-link tags is retried within the same budget: once the
    # tags appear the tables are returned, so the app keeps its MODIFY grants and the deploy is
    # not disturbed.
    sleeps = []
    monkeypatch.setattr(tracing_client.time, "sleep", sleeps.append)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [  # absent, stale, then the linked experiment
        None,
        types.SimpleNamespace(experiment_id="eid-1", tags={}),
        _uc_linked_experiment("eid-1"),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    result = _provision(mlflow)
    assert result.experiment_id == "eid-1"
    assert result.tables == tracing_mod.MLflowTraceTables(
        spans="uc_catalog.default.mlflow_experiment_trace_otel_spans",
        logs="uc_catalog.default.mlflow_experiment_trace_otel_logs",
        annotations="uc_catalog.default.mlflow_experiment_trace_otel_annotations",
        metrics="uc_catalog.default.mlflow_experiment_trace_otel_metrics",
    )
    assert result.uc_note is None
    assert mlflow.get_experiment_by_name.call_count == 3  # the lookup plus two re-reads
    assert sleeps == [tracing_client._LINKED_TABLE_READ_RETRY_S]


def test_provision_raises_when_the_reread_never_shows_uc_tags(monkeypatch):
    # A successful link whose tables never appear is inconsistent: the deploy must not accept a
    # managed-store reading (the app would silently miss its MODIFY grants), so the recoverable
    # error names what the read showed instead of an exception.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    managed = types.SimpleNamespace(experiment_id="eid-1", tags={})
    mlflow.get_experiment_by_name.side_effect = [None, *([managed] * attempts)]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    with pytest.raises(
        AgentCliError, match="linking the experiment to uc_catalog.default succeeded"
    ) as raised:
        _provision(mlflow, workspace)
    message = str(raised.value)
    assert "could not be confirmed (the read showed no UC trace tables)" in message
    assert "rerunning `agentbricks deploy` finishes the setup" in message
    assert mlflow.get_experiment_by_name.call_count == 1 + attempts  # the empty reads retried
    assert workspace.api_client.do.call_count == 2  # the link did land


def test_provision_raises_when_the_post_link_reread_keeps_failing(monkeypatch):
    # The link landed, but its re-read never confirms the UC tables: the result must not claim
    # success (the app would silently miss its MODIFY grants) or a managed-store fallback, so a
    # recoverable error is raised saying the link succeeded and a deploy rerun finishes the setup.
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [
        None,
        *([ConnectionError("flaky read")] * attempts),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    with pytest.raises(
        AgentCliError, match="linking the experiment to uc_catalog.default succeeded"
    ) as raised:
        _provision(mlflow, workspace)
    message = str(raised.value)
    assert "could not be confirmed (flaky read)" in message
    assert "rerunning `agentbricks deploy` finishes the setup" in message
    assert mlflow.get_experiment_by_name.call_count == 1 + attempts  # the retries ran out
    assert workspace.api_client.do.call_count == 2  # the link did land


def test_provision_raises_when_the_link_fails_and_the_reread_stays_unreadable(monkeypatch):
    # The link call raised AND its re-read never confirms the outcome: whether the experiment is
    # UC-linked is unknown, so the error says the link failed - with both exception texts - and a
    # deploy rerun finishes the setup (the experiment stays managed if the link never landed).
    monkeypatch.setattr(tracing_client.time, "sleep", lambda _: None)
    attempts = tracing_client._LINKED_TABLE_READ_ATTEMPTS
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [
        None,
        *([ConnectionError("flaky read")] * attempts),
    ]
    mlflow.create_experiment.return_value = "eid-1"
    workspace = _fake_workspace()
    workspace.api_client.do.side_effect = RuntimeError("no USE_SCHEMA")
    with pytest.raises(
        AgentCliError, match="linking the experiment to uc_catalog.default failed"
    ) as raised:
        _provision(mlflow, workspace)
    message = str(raised.value)
    assert "failed (no USE_SCHEMA)" in message
    assert "could not be confirmed (flaky read)" in message
    assert "rerunning `agentbricks deploy` finishes the setup" in message
    assert mlflow.get_experiment_by_name.call_count == 1 + attempts


def test_resolve_uc_trace_defaults_rejects_legacy_catalogs():
    # A default namespace pointing at the hive metastore is not a UC catalog; hive_metastore and
    # spark_catalog are the names the default-namespace setting itself treats as legacy.
    client = _defaults_workspace_client(_fake_workspace(catalog="hive_metastore"))
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults is None
    assert why_not == "the workspace's default catalog is not in Unity Catalog"


def test_resolve_uc_trace_defaults_treats_an_empty_setting_value_as_absent():
    # The setting exists but carries an empty value (its unset representation): that falls
    # through to the metastore assignment, which has no catalog here.
    client = _defaults_workspace_client(_fake_workspace(catalog=None))
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults is None
    assert why_not == "the workspace has no default catalog"


def test_resolve_uc_trace_defaults_returns_catalog_and_schema():
    client = _defaults_workspace_client(_fake_workspace(catalog="uc_catalog"))
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert (defaults, why_not) == (
        tracing_client.UcTraceDefaults(catalog="uc_catalog", schema="default"),
        None,
    )
    # The warehouse never gates the link: reads resolve their own compute.
    workspace = _defaults_workspace_client(_fake_workspace(catalog="uc_catalog"))
    tracing_client.resolve_uc_trace_defaults(workspace)
    workspace.workspace_client.settings.default_warehouse_id.get.assert_not_called()


def test_resolve_uc_trace_defaults_prefers_the_setting_over_the_assignment():
    # The default-namespace setting is authoritative; the metastore assignment only backs
    # workspaces that never configured the setting.
    workspace = _fake_workspace(catalog="uc_catalog", assigned_catalog="assigned")
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(
        _defaults_workspace_client(workspace)
    )
    assert (defaults, why_not) == (
        tracing_client.UcTraceDefaults(catalog="uc_catalog", schema="default"),
        None,
    )
    workspace.metastores.current.assert_not_called()


def test_resolve_uc_trace_defaults_falls_back_to_the_metastore_assignment():
    # Dogfood-shaped: the setting was never configured, yet unqualified names still resolve
    # through the assignment's default catalog (the platform's own fallback order).
    client = _defaults_workspace_client(
        _fake_workspace(catalog_error=_setting_not_found(), assigned_catalog="main")
    )
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults == tracing_client.UcTraceDefaults(catalog="main", schema="default")
    assert why_not is None


def test_resolve_uc_trace_defaults_treats_an_unassigned_metastore_as_no_catalog():
    # No setting and no metastore assignment: the workspace has no Unity Catalog at all.
    client = _defaults_workspace_client(
        _fake_workspace(catalog_error=_setting_not_found(), assignment_error=_setting_not_found())
    )
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults is None
    assert why_not == "the workspace has no default catalog"


def test_resolve_uc_trace_defaults_rejects_a_legacy_metastore_assignment():
    # An assignment pointing at the hive metastore is not a UC catalog either.
    client = _defaults_workspace_client(
        _fake_workspace(catalog_error=_setting_not_found(), assigned_catalog="hive_metastore")
    )
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults is None
    assert why_not == "the workspace's default catalog is not in Unity Catalog"


def test_resolve_uc_trace_defaults_reports_when_both_catalog_reads_fail():
    client = _defaults_workspace_client(
        _fake_workspace(
            catalog_error=PermissionError("settings api disabled"),
            assignment_error=PermissionError("metastores api disabled"),
        )
    )
    defaults, why_not = tracing_client.resolve_uc_trace_defaults(client)
    assert defaults is None
    assert why_not is not None and "could not be read" in why_not


# --- read_default_warehouse_id -------------------------------------------------


def _warehouse_workspace(
    *,
    warehouse_id="wh-default",
    setting_error=None,
    warehouse_error=None,
    state="RUNNING",
):
    """A fake workspace client for the default-warehouse reader: the setting, then the lookup.

    A ``*_error`` is raised by that read instead of a value; ``warehouse_id`` of None shapes
    an empty setting value, and ``state`` is the warehouse's lifecycle state.
    """
    workspace = mock.Mock()
    get = workspace.settings.default_warehouse_id.get
    if setting_error is not None:
        get.side_effect = setting_error
    else:
        get.return_value = types.SimpleNamespace(
            string_val=types.SimpleNamespace(value=warehouse_id)
        )
    if warehouse_error is not None:
        workspace.warehouses.get.side_effect = warehouse_error
    else:
        workspace.warehouses.get.return_value = types.SimpleNamespace(state=state)
    return workspace


def test_read_default_warehouse_id_returns_the_setting_when_the_warehouse_is_usable():
    workspace = _warehouse_workspace()
    assert tracing_client.read_default_warehouse_id(workspace) == "wh-default"
    workspace.warehouses.get.assert_called_once_with("wh-default")


@pytest.mark.parametrize("state", ["DELETED", "DELETING"])
def test_read_default_warehouse_id_treats_a_deleted_warehouse_as_no_default(state):
    # The setting can outlive its warehouse: a gone or going one cannot serve a read, so it
    # reads as no default (MLflow's managed compute) instead of crashing the read later.
    workspace = _warehouse_workspace(state=state)
    assert tracing_client.read_default_warehouse_id(workspace) is None


@pytest.mark.parametrize("error", [NotFound("gone"), PermissionDenied("caller cannot see it")])
def test_read_default_warehouse_id_treats_an_unreadable_warehouse_as_no_default(error):
    # Including a warehouse the caller cannot even see: the stale setting is unusable.
    workspace = _warehouse_workspace(warehouse_error=error)
    assert tracing_client.read_default_warehouse_id(workspace) is None


@pytest.mark.parametrize(
    "workspace",
    [
        _warehouse_workspace(setting_error=_setting_not_found()),
        _warehouse_workspace(setting_error=PermissionError("settings api disabled")),
        _warehouse_workspace(warehouse_id=None),  # the setting's unset representation
    ],
)
def test_read_default_warehouse_id_treats_an_unset_or_failed_setting_as_no_default(
    workspace,
):
    # Unset, unreadable, or empty: no default, and the warehouses API is never reached.
    assert tracing_client.read_default_warehouse_id(workspace) is None
    workspace.warehouses.get.assert_not_called()


# --- uc_trace_tables --------------------------------------------------------


def _uc_experiment(**extra_tags):
    """A UC-backed experiment (carries the UC destination tag) with any extra storage-table tags."""
    return types.SimpleNamespace(
        experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema.pfx", **extra_tags}
    )


def test_uc_trace_tables_empty_for_managed_experiment():
    experiment = types.SimpleNamespace(experiment_id="eid-1", tags={})
    tables = tracing_mod.uc_trace_tables(experiment)
    assert tables == tracing_mod.MLflowTraceTables()
    assert not tables  # empty tables are falsy
    assert tables.otel_tables() == []


def test_uc_trace_tables_reads_all_base_table_tags_excluding_unified_view():
    # Current layout: per-kind storage-table tags (spans/logs/annotations) are the source of truth;
    # the "unified" tag names a read-side VIEW and must NOT be granted MODIFY.
    experiment = _uc_experiment(
        **{
            _SPAN_TAG: "cat.schema.pfx_otel_spans",
            _LOG_TAG: "cat.schema.pfx_otel_logs",
            _ANNOTATION_TAG: "cat.schema.pfx_otel_annotations",
            _UNIFIED_TAG: "cat.schema.mlflow_experiment_trace_unified",
        }
    )
    tables = tracing_mod.uc_trace_tables(experiment)
    assert tables.spans == "cat.schema.pfx_otel_spans"
    assert tables.logs == "cat.schema.pfx_otel_logs"
    assert tables.annotations == "cat.schema.pfx_otel_annotations"
    # metrics has no per-kind tag; it's derived from the destination path (cat.schema.pfx).
    assert tables.metrics == "cat.schema.pfx_otel_metrics"
    assert tables.otel_tables() == [
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.SPANS, "cat.schema.pfx_otel_spans"),
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.LOGS, "cat.schema.pfx_otel_logs"),
        tracing_mod.TraceTable(
            tracing_mod.TraceTableKind.ANNOTATIONS, "cat.schema.pfx_otel_annotations"
        ),
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.METRICS, "cat.schema.pfx_otel_metrics"),
    ]


def test_uc_trace_tables_reads_span_log_and_derived_metrics_layout():
    # An older UC experiment with just spans + logs tags (no annotations tag) still excludes the unified
    # tag; metrics is derived from the destination path even without a per-kind tag.
    experiment = _uc_experiment(
        **{
            _SPAN_TAG: "cat.schema.pfx_otel_spans",
            _LOG_TAG: "cat.schema.pfx_otel_logs",
            _UNIFIED_TAG: "cat.schema.mlflow_experiment_trace_unified",
        }
    )
    tables = tracing_mod.uc_trace_tables(experiment)
    assert tables.annotations is None
    assert tables.metrics == "cat.schema.pfx_otel_metrics"
    assert tables.otel_tables() == [
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.SPANS, "cat.schema.pfx_otel_spans"),
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.LOGS, "cat.schema.pfx_otel_logs"),
        tracing_mod.TraceTable(tracing_mod.TraceTableKind.METRICS, "cat.schema.pfx_otel_metrics"),
    ]


def test_uc_trace_tables_falls_back_to_derived_names_for_three_part_path():
    # No per-kind storage tags: derive spans/logs/annotations from a 3-part destination path.
    experiment = types.SimpleNamespace(tags={_DEST_TAG: "cat.schema.pfx"})
    assert tracing_mod.uc_trace_tables(experiment) == tracing_mod.MLflowTraceTables(
        spans="cat.schema.pfx_otel_spans",
        logs="cat.schema.pfx_otel_logs",
        annotations="cat.schema.pfx_otel_annotations",
        metrics="cat.schema.pfx_otel_metrics",
    )


def test_uc_trace_tables_falls_back_to_legacy_fixed_names_for_two_part_path():
    # Legacy schema-linked layout: a 2-part destination path yields the fixed table names
    # (annotations included for symmetry with the 3-part fallback - MODIFY on a table that may not
    # exist is harmless).
    experiment = types.SimpleNamespace(tags={_DEST_TAG: "cat.schema"})
    assert tracing_mod.uc_trace_tables(experiment) == tracing_mod.MLflowTraceTables(
        spans="cat.schema.mlflow_experiment_trace_otel_spans",
        logs="cat.schema.mlflow_experiment_trace_otel_logs",
        annotations="cat.schema.mlflow_experiment_trace_otel_annotations",
        metrics="cat.schema.mlflow_experiment_trace_otel_metrics",
    )


def test_uc_trace_tables_reads_per_experiment_prefix_tables():
    # The v5 table-prefix link stamps per-experiment tags: a 3-part destination
    # (catalog.schema.prefix) and {prefix}_otel_* base tables, so each agent's app grants cover
    # only its own tables. The metrics table carries no tag and is derived from the destination.
    experiment = _prefix_linked_experiment("42", workspace_id="6051921418418893", catalog="main")
    assert tracing_mod.uc_trace_tables(experiment) == tracing_mod.MLflowTraceTables(
        spans="main.default.experiment_6051921418418893_42_otel_spans",
        logs="main.default.experiment_6051921418418893_42_otel_logs",
        annotations="main.default.experiment_6051921418418893_42_otel_annotations",
        metrics="main.default.experiment_6051921418418893_42_otel_metrics",
    )


def test_uc_trace_tables_empty_when_destination_tag_is_none_or_empty():
    # A present-but-valueless destination tag must not crash the fallback derivation.
    empty = tracing_mod.MLflowTraceTables()
    assert tracing_mod.uc_trace_tables(types.SimpleNamespace(tags={_DEST_TAG: None})) == empty
    assert tracing_mod.uc_trace_tables(types.SimpleNamespace(tags={_DEST_TAG: ""})) == empty


def test_uc_trace_tables_empty_when_destination_path_is_unusable():
    experiment = types.SimpleNamespace(tags={_DEST_TAG: "catalog-only"})
    assert tracing_mod.uc_trace_tables(experiment) == tracing_mod.MLflowTraceTables()


def test_get_experiment_by_id_maps_not_found_to_none():
    # mlflow's id lookup raises RESOURCE_DOES_NOT_EXIST for a missing experiment; normalize to None so
    # callers can treat it like the name lookup (which returns None).
    mlflow = mock.Mock()
    mlflow.get_experiment.side_effect = _not_found_exc()
    assert mlflow_trace_client._get_experiment_by_id(mlflow, "nope") is None


def test_get_experiment_by_id_reraises_other_errors():
    # A non-"not found" error (auth, network) must propagate, not look like a missing experiment.
    from mlflow.exceptions import MlflowException

    mlflow = mock.Mock()
    mlflow.get_experiment.side_effect = MlflowException("permission denied")
    with pytest.raises(MlflowException):
        mlflow_trace_client._get_experiment_by_id(mlflow, "eid-1")


# --- configure / disable ----------------------------------------------------


def test_bind_sets_experiment_name(tmp_path: pathlib.Path):
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = (
        None  # not created yet — allowed (deploy creates it)
    )
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow) as load_mlflow:
        result = CliRunner().invoke(
            tracing_mod.tracing_bind,
            ["--experiment-name", "/Shared/agentbricks_traces/mine", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"experiment_name": "/Shared/agentbricks_traces/mine"}
    assert AgentProject.load(tmp_path).trace_experiment_name == "/Shared/agentbricks_traces/mine"
    load_mlflow.assert_not_called()
    mlflow.set_tracking_uri.assert_not_called()


def test_bind_rejects_non_absolute_name(tmp_path: pathlib.Path):
    # An experiment name must be an absolute workspace path; a bare name is rejected up front.
    _project(tmp_path)
    result = CliRunner().invoke(
        tracing_mod.tracing_bind,
        ["--experiment-name", "not-a-path", "--source", str(tmp_path)],
        obj=_Ctx(),
    )
    assert result.exit_code != 0
    assert "absolute workspace path" in result.output
    assert AgentProject.load(tmp_path).trace_experiment_name is None  # nothing persisted


def test_bind_accepts_uc_backed_experiment(tmp_path: pathlib.Path):
    # UC-backed experiments are supported for trace export (deploy grants their UC OTEL tables), so
    # binding a name persists it as-is; bind no longer consults the workspace for a name at all (any
    # UC resolution happens at deploy).
    _project(tmp_path)
    mlflow = mock.Mock()
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_bind,
            ["--experiment-name", "/Shared/uc", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"experiment_name": "/Shared/uc"}
    assert AgentProject.load(tmp_path).trace_experiment_name == "/Shared/uc"
    mlflow.get_experiment_by_name.assert_not_called()  # no workspace lookup for a name bind


def test_bind_requires_an_experiment(tmp_path: pathlib.Path):
    # bind needs an experiment (name or id), like `agentbricks memory/sessions bind`; no args -> error,
    # nothing written. Pure agent.toml check, no mlflow call.
    _project(tmp_path)
    result = CliRunner().invoke(tracing_mod.tracing_bind, ["--source", str(tmp_path)], obj=_Ctx())
    assert result.exit_code != 0
    assert "--experiment-name or --experiment-id" in result.output
    assert AgentProject.load(tmp_path).trace_experiment_name is None


def test_bind_by_experiment_id_stores_resolved_name(tmp_path: pathlib.Path):
    # --experiment-id is a convenience: resolve the id to the experiment's name and store the NAME.
    _project(tmp_path)
    mlflow = mock.Mock()
    experiment = mock.Mock(tags={})
    experiment.name = (
        "/Shared/agentbricks_traces/from-id"  # set explicitly (Mock(name=) is special-cased)
    )
    mlflow.get_experiment.return_value = experiment
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_bind,
            ["--experiment-id", "123", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"experiment_name": "/Shared/agentbricks_traces/from-id"}
    # stored as the resolved NAME, never the id
    assert AgentProject.load(tmp_path).trace_experiment_name == "/Shared/agentbricks_traces/from-id"


def test_bind_rejects_unknown_experiment_id(tmp_path: pathlib.Path):
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment.side_effect = _not_found_exc()  # mlflow raises for an unknown id
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_bind,
            ["--experiment-id", "nope", "--source", str(tmp_path)],
            obj=_Ctx(),
        )
    assert result.exit_code != 0
    assert "No MLflow experiment" in result.output
    assert AgentProject.load(tmp_path).trace_experiment_name is None


def test_bind_rejects_both_name_and_id(tmp_path: pathlib.Path):
    _project(tmp_path)
    result = CliRunner().invoke(
        tracing_mod.tracing_bind,
        ["--experiment-name", "/Shared/x", "--experiment-id", "1", "--source", str(tmp_path)],
        obj=_Ctx(),
    )
    assert result.exit_code != 0
    assert "not both" in result.output
    assert AgentProject.load(tmp_path).trace_experiment_name is None


def test_unbind_removes_the_experiment_binding(tmp_path: pathlib.Path):
    _project(tmp_path, experiment_name="/Shared/agentbricks_traces/x")
    result = CliRunner().invoke(
        tracing_mod.tracing_unbind, ["--source", str(tmp_path)], obj=_Ctx(output="json")
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == {"experiment_name": None}
    assert AgentProject.load(tmp_path).trace_experiment_name is None  # binding removed -> off


# --- list / get -------------------------------------------------------------


def _trace(trace_id):
    import types

    return types.SimpleNamespace(
        info=types.SimpleNamespace(
            trace_id=trace_id, status="OK", execution_time_ms=5, timestamp_ms=1
        )
    )


def test_list_by_explicit_experiment_id(tmp_path: pathlib.Path):
    # --experiment-id targets that workspace experiment directly (no project resolution).
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment.return_value = mock.Mock(tags={})  # managed experiment
    mlflow.search_traces.return_value = [_trace("tr-1")]
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-id", "eid-9", "--limit", "7", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    kwargs = mlflow.search_traces.call_args.kwargs
    assert kwargs["locations"] == ["eid-9"]
    assert kwargs["max_results"] == 7
    assert json.loads(result.output)[0]["trace_id"] == "tr-1"


def test_list_by_explicit_experiment_name(tmp_path: pathlib.Path):
    # --experiment-name is resolved to its id in the current workspace, then read (the --store analog).
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = mock.Mock(experiment_id="by-name-1", tags={})
    mlflow.search_traces.return_value = [_trace("tr-2")]
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-name", "/Shared/agentbricks_traces/mine", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    mlflow.get_experiment_by_name.assert_called_once_with("/Shared/agentbricks_traces/mine")
    assert mlflow.search_traces.call_args.kwargs["locations"] == ["by-name-1"]
    assert json.loads(result.output)[0]["trace_id"] == "tr-2"


def test_list_rejects_both_name_and_id(tmp_path: pathlib.Path):
    _project(tmp_path)
    result = CliRunner().invoke(
        tracing_mod.tracing_list,
        ["--experiment-name", "/Shared/x", "--experiment-id", "1", "--source", str(tmp_path)],
        obj=_Ctx(),
    )
    assert result.exit_code != 0
    assert "not both" in result.output


def test_list_defaults_to_projects_bound_experiment(tmp_path: pathlib.Path):
    # No explicit --experiment: resolve the project's bound name to an id in the current workspace.
    _project(tmp_path, experiment_name="/Shared/agentbricks_traces/demo")
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = mock.Mock(experiment_id="p1", tags={})
    mlflow.search_traces.return_value = []
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    mlflow.get_experiment_by_name.assert_called_once_with("/Shared/agentbricks_traces/demo")
    assert mlflow.search_traces.call_args.kwargs["locations"] == ["p1"]


# --- UC-backed reads (SQL warehouse) ------------------------------------------

_WAREHOUSE_ENV = "MLFLOW_TRACING_SQL_WAREHOUSE_ID"


def _bound_uc_project(tmp_path: pathlib.Path):
    """A project bound to a name that resolves to a UC-backed experiment."""
    _project(tmp_path, experiment_name="/Shared/uc")
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema.pfx"}
    )
    return mlflow


def test_list_reads_uc_backed_experiment_through_warehouse(tmp_path, monkeypatch):
    # A UC-backed bound experiment is read from the workspace (no longer skipped to the local store)
    # through the SQL warehouse: --warehouse exports MLFLOW_TRACING_SQL_WAREHOUSE_ID before the search.
    mlflow = _bound_uc_project(tmp_path)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)  # captured at search time
        seen["locations"] = kwargs["locations"]
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--warehouse", "wh-1", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert seen == {"warehouse": "wh-1", "locations": ["eid-uc"]}
    assert json.loads(result.output)[0]["trace_id"] == "tr-uc"
    mlflow.get_experiment_by_name.assert_called_once_with("/Shared/uc")


def test_list_reads_uc_backed_experiment_with_warehouse_from_env(tmp_path, monkeypatch):
    # No --warehouse flag: the MLFLOW_TRACING_SQL_WAREHOUSE_ID env var is used instead.
    mlflow = _bound_uc_project(tmp_path)
    monkeypatch.setenv(_WAREHOUSE_ENV, "wh-env")
    mlflow.search_traces.return_value = []
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    assert mlflow.search_traces.call_args.kwargs["locations"] == ["eid-uc"]
    assert os.environ[_WAREHOUSE_ENV] == "wh-env"


def test_list_uc_backed_experiment_reads_without_a_warehouse(tmp_path, monkeypatch):
    # A UC-backed target with neither --warehouse nor the env var still reads: the request is
    # sent with no warehouse (the workspace's MLflow-managed compute serves it), never a silent
    # fallthrough to the local dev store.
    mlflow = _bound_uc_project(tmp_path)
    mlflow.search_traces.return_value = []
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    mlflow.search_traces.assert_called_once()


def test_list_explicit_uc_experiment_reads_without_a_warehouse(tmp_path, monkeypatch):
    # An explicit --experiment-name that resolves UC-backed is read the same way: no pre-gate,
    # no warehouse when no usable default resolves, and no local fallthrough.
    _project(tmp_path)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema"}
    )
    mlflow.search_traces.return_value = []
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-name", "/Shared/uc", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    mlflow.search_traces.assert_called_once()


def test_get_reads_uc_backed_experiment_through_warehouse(tmp_path, monkeypatch):
    # get resolves through the same helper: a UC-backed bound experiment + --warehouse exports the
    # env var before get_trace.
    mlflow = _bound_uc_project(tmp_path)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _get_trace(trace_id):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)  # captured at fetch time
        return _trace(trace_id)

    mlflow.get_trace.side_effect = _get_trace
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_get,
            ["tr-uc", "--warehouse", "wh-2", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] == "wh-2"
    assert json.loads(result.output)["trace_id"] == "tr-uc"


def _uc_read_project(tmp_path, workspace):
    """A project bound to a UC-backed experiment, plus the CLI context reading it.

    The context's client carries ``workspace`` (the fake workspace surface), so reads can
    assert nothing on it is consulted.
    """
    _project(tmp_path, experiment_name="/Shared/uc")
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema"}
    )
    return mlflow, _Ctx(output="json", client=_defaults_workspace_client(workspace))


def test_list_uc_backed_read_carries_no_warehouse_when_the_workspace_has_no_default(
    tmp_path, monkeypatch
):
    # With neither --warehouse nor the env var, the read falls back to the workspace's default
    # SQL warehouse; a workspace with no usable default sends the read with no warehouse at
    # all, so the workspace's MLflow-managed compute serves it. No pre-gate blocks the read.
    workspace = _warehouse_workspace(setting_error=_setting_not_found())
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)  # captured at search time
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=ctx)
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] is None  # MLflow itself resolves compute when no warehouse is set
    assert json.loads(result.output)[0]["trace_id"] == "tr-uc"
    workspace.settings.default_warehouse_id.get.assert_called_once()  # the default was tried


def test_list_falls_back_to_the_workspace_default_warehouse(tmp_path, monkeypatch):
    # A UC-backed read with neither --warehouse nor the env var uses the workspace's default
    # SQL warehouse; it reaches MLflow through the same env var the flag uses.
    workspace = _warehouse_workspace()
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)  # captured at search time
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=ctx)
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] == "wh-default"
    workspace.warehouses.get.assert_called_once_with("wh-default")  # the setting was confirmed


def test_list_skips_the_default_warehouse_for_a_deleted_default(tmp_path, monkeypatch):
    # A default that no longer exists (the setting outlived its warehouse) is no default: the
    # read carries no warehouse and MLflow's managed compute serves it, never an error here.
    workspace = _warehouse_workspace(state="DELETED")
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=ctx)
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] is None


def test_list_explicit_uc_read_falls_back_to_the_default_warehouse(tmp_path, monkeypatch):
    # An explicit --experiment-name that resolves UC-backed resolves the warehouse the same
    # way: flag, env var, then the workspace's default SQL warehouse.
    workspace = _warehouse_workspace()
    _project(tmp_path)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = types.SimpleNamespace(
        experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema"}
    )
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-name", "/Shared/uc", "--source", str(tmp_path)],
            obj=_Ctx(output="json", client=_defaults_workspace_client(workspace)),
        )
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] == "wh-default"


def test_list_explicit_warehouse_reaches_the_read(tmp_path, monkeypatch):
    # --warehouse is written to the env var MLflow reads; that is the only channel its read
    # APIs consume.
    workspace = _fake_workspace()
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    seen = {}

    def _search(**kwargs):
        seen["warehouse"] = os.environ.get(_WAREHOUSE_ENV)
        return [_trace("tr-uc")]

    mlflow.search_traces.side_effect = _search
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--warehouse", "wh-flag", "--source", str(tmp_path)],
            obj=ctx,
        )
    assert result.exit_code == 0, result.output
    assert seen["warehouse"] == "wh-flag"


def test_list_env_var_warehouse_reaches_the_read(tmp_path, monkeypatch):
    # A preset MLFLOW_TRACING_SQL_WAREHOUSE_ID is left untouched: MLflow reads it itself.
    workspace = _fake_workspace()
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.setenv(_WAREHOUSE_ENV, "wh-env")
    mlflow.search_traces.return_value = [_trace("tr-uc")]
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=ctx)
    assert result.exit_code == 0, result.output
    assert mlflow.search_traces.call_args.kwargs["locations"] == ["eid-uc"]
    assert os.environ[_WAREHOUSE_ENV] == "wh-env"


@pytest.mark.parametrize(
    "rejection",
    [
        # What MLflow's client maps the backend's "Could not resolve a SQL warehouse ID"
        # rejection to (both 3.10.1 and 3.18.1), and the newer backend's raw message.
        "SQL warehouse ID is required for accessing traces in UC tables.\n"
        "Please set the MLFLOW_TRACING_SQL_WAREHOUSE_ID environment variable.",
        "sql_warehouse_id is required",
    ],
)
def test_list_reports_no_managed_compute_for_trace_reads_cleanly(tmp_path, monkeypatch, rejection):
    # With no warehouse, no usable default, and no MLflow-managed compute in the workspace, the
    # backend rejects the read and MLflow surfaces that as an MlflowException; this CLI converts
    # it into a clean error (whitespace-normalized full text) instead of a traceback, for both
    # message shapes.
    from mlflow.exceptions import MlflowException

    workspace = _warehouse_workspace(setting_error=_setting_not_found())
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    mlflow.search_traces.side_effect = MlflowException(rejection)
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=ctx)
    assert result.exit_code != 0
    assert " ".join(result.output.split()) == (
        "error: This workspace has no default SQL warehouse or MLflow-managed compute for"
        " trace reads."
        " help: Pass `--warehouse <id>` or set MLFLOW_TRACING_SQL_WAREHOUSE_ID to"
        " read UC-backed traces."
    )
    mlflow.search_traces.assert_called_once()


# --- MLflowTraceClient.apply_default_warehouse ----------------------------------


def _uc_read_experiment():
    return types.SimpleNamespace(experiment_id="eid-uc", tags={_DEST_TAG: "cat.schema.pfx"})


def test_apply_default_warehouse_writes_the_env_var_for_a_uc_read(monkeypatch):
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    client = mlflow_trace_client.MLflowTraceClient(
        None, default_warehouse_loader=lambda: "wh-default"
    )
    client.apply_default_warehouse(_uc_read_experiment())
    assert os.environ[_WAREHOUSE_ENV] == "wh-default"


def test_apply_default_warehouse_skips_managed_experiments(monkeypatch):
    # A managed experiment never consults compute, so the workspace is not read at all.
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    loader = mock.Mock(return_value="wh-default")
    client = mlflow_trace_client.MLflowTraceClient(None, default_warehouse_loader=loader)
    client.apply_default_warehouse(types.SimpleNamespace(experiment_id="eid-1", tags={}))
    loader.assert_not_called()
    assert os.environ.get(_WAREHOUSE_ENV) is None


def test_apply_default_warehouse_keeps_an_explicit_warehouse(monkeypatch):
    # The flag (already written by resolve_warehouse_id) or a preset env var wins over the
    # default; the lookup never runs.
    monkeypatch.setenv(_WAREHOUSE_ENV, "wh-env")
    loader = mock.Mock(return_value="wh-default")
    client = mlflow_trace_client.MLflowTraceClient(None, default_warehouse_loader=loader)
    client.apply_default_warehouse(_uc_read_experiment())
    loader.assert_not_called()
    assert os.environ[_WAREHOUSE_ENV] == "wh-env"


def test_apply_default_warehouse_reads_no_default_as_no_warehouse(monkeypatch):
    # A missing, deleted, or unreadable default falls through with no warehouse at all:
    # MLflow's managed compute serves the read.
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    client = mlflow_trace_client.MLflowTraceClient(None, default_warehouse_loader=lambda: None)
    client.apply_default_warehouse(_uc_read_experiment())
    assert os.environ.get(_WAREHOUSE_ENV) is None


def test_apply_default_warehouse_swallows_lookup_failures(monkeypatch):
    # The lookup is best-effort: a workspace read failure means no default, not a failed
    # trace read.
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    client = mlflow_trace_client.MLflowTraceClient(
        None,
        default_warehouse_loader=mock.Mock(side_effect=RuntimeError("settings down")),
    )
    client.apply_default_warehouse(_uc_read_experiment())
    assert os.environ.get(_WAREHOUSE_ENV) is None


def test_list_reports_a_nonexistent_explicit_warehouse_cleanly(tmp_path, monkeypatch):
    # An explicit --warehouse is not pre-validated: when the warehouse turns out not to exist,
    # MLflow's escaped NotFound becomes this CLI's clean error naming the id. The full rendered
    # message is asserted (whitespace-normalized for the terminal wrap), so a truncated message
    # cannot pass.
    from databricks.sdk.errors.platform import ResourceDoesNotExist

    workspace = _fake_workspace()
    mlflow, ctx = _uc_read_project(tmp_path, workspace)
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    mlflow.search_traces.side_effect = ResourceDoesNotExist("SQL warehouse wh-gone does not exist.")
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--warehouse", "wh-gone", "--source", str(tmp_path)],
            obj=ctx,
        )
    assert result.exit_code != 0
    assert " ".join(result.output.split()) == (
        "error: SQL warehouse wh-gone does not exist."
        " Pass `--warehouse <id>` or set MLFLOW_TRACING_SQL_WAREHOUSE_ID to an"
        " existing warehouse."
    )
    mlflow.search_traces.assert_called_once()
    workspace.warehouses.get.assert_not_called()  # an explicit id is never pre-validated


def test_list_managed_read_needs_no_warehouse(tmp_path, monkeypatch):
    # A managed (non-UC) experiment never touches compute: the read works with no flag, no env,
    # and no warehouse resolution at all.
    _project(tmp_path, experiment_name="/Shared/agentbricks_traces/demo")
    workspace = _fake_workspace()
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = mock.Mock(experiment_id="p1", tags={})
    mlflow.search_traces.return_value = [_trace("tr-1")]
    monkeypatch.delenv(_WAREHOUSE_ENV, raising=False)
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--source", str(tmp_path)],
            obj=_Ctx(output="json", client=_defaults_workspace_client(workspace)),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["trace_id"] == "tr-1"
    assert os.environ.get(_WAREHOUSE_ENV) is None


def test_list_empty_when_no_experiment_exists(tmp_path: pathlib.Path):
    # No pinned id and the per-project experiment isn't created yet -> nothing traced, list is empty.
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    mlflow.search_traces.assert_not_called()


def test_get_reports_missing_trace(tmp_path: pathlib.Path):
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = (
        None  # no project experiment -> reads the workspace
    )
    mlflow.get_trace.return_value = None
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_get, ["tr-x", "--source", str(tmp_path)], obj=_Ctx()
        )
    assert result.exit_code != 0
    assert "No trace found" in result.output


def test_get_preserves_local_read_warning_when_workspace_fallback_has_no_trace(
    tmp_path: pathlib.Path,
):
    _project(tmp_path)
    (tmp_path / ".agentbricks").mkdir()
    (tmp_path / ".agentbricks" / "mlflow.db").write_text("")
    mlflow = mock.Mock()
    mlflow.get_trace.return_value = None
    with (
        mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow),
        mock.patch.object(
            local_tracing_client.LocalTracingClient,
            "start_read",
            return_value=LocalTracingStart(
                None, None, warning="local trace store did not come up", help="see local log"
            ),
        ),
    ):
        result = CliRunner().invoke(
            tracing_mod.tracing_get,
            ["tr-x", "--source", str(tmp_path)],
            obj=_Ctx(profile="test-profile"),
        )

    assert result.exit_code != 0
    assert "local trace store did not come up" in result.output
    assert "see local log" in result.output
    assert "No trace found" in result.output
    mlflow.get_trace.assert_called_once_with("tr-x")
    mlflow.set_tracking_uri.assert_called_once_with("databricks://test-profile")


def test_get_by_explicit_experiment_id(tmp_path: pathlib.Path):
    # --experiment-id points get at that workspace store (no project resolution, no local fallback).
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment.return_value = mock.Mock(tags={})  # managed experiment
    mlflow.get_trace.return_value = _trace("tr-9")
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_get,
            ["tr-9", "--experiment-id", "eid-9", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["trace_id"] == "tr-9"
    assert not any(
        str(c.args[0]).startswith("sqlite:///") for c in mlflow.set_tracking_uri.call_args_list
    )


def test_get_text_renders_trace_details(tmp_path: pathlib.Path):
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment.return_value = mock.Mock(tags={})
    mlflow.get_trace.return_value = types.SimpleNamespace(
        info=types.SimpleNamespace(
            trace_id="returned-id",
            status="OK",
            execution_time_ms=5,
            timestamp_ms=1,
            request_preview="request preview",
            response_preview="response preview",
        ),
        data=types.SimpleNamespace(spans=[object(), object()]),
    )
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_get,
            ["requested-id", "--experiment-id", "eid-1", "--source", str(tmp_path)],
            obj=_Ctx(output="text"),
        )

    assert result.exit_code == 0, result.output
    assert "requested-id" in result.output
    assert re.search(r"Spans\s+2", result.output)
    assert "request preview" in result.output
    assert "response preview" in result.output


def test_get_rejects_both_name_and_id(tmp_path: pathlib.Path):
    result = CliRunner().invoke(
        tracing_mod.tracing_get,
        ["tr-9", "--experiment-name", "/Shared/x", "--experiment-id", "1"],
        obj=_Ctx(),
    )
    assert result.exit_code != 0
    assert "not both" in result.output


def test_list_errors_when_explicit_name_missing(tmp_path: pathlib.Path):
    # A typed --experiment-name that doesn't exist errors (not silently empty), so a typo isn't
    # mistaken for an empty experiment. Only the project default is allowed to be absent.
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-name", "/Shared/nope", "--source", str(tmp_path)],
            obj=_Ctx(),
        )
    assert result.exit_code != 0
    assert "No MLflow experiment named" in result.output
    mlflow.search_traces.assert_not_called()


def test_list_errors_when_explicit_id_missing(tmp_path: pathlib.Path):
    _project(tmp_path)
    mlflow = mock.Mock()
    mlflow.get_experiment.side_effect = _not_found_exc()  # mlflow raises for an unknown id
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_list,
            ["--experiment-id", "nope", "--source", str(tmp_path)],
            obj=_Ctx(),
        )
    assert result.exit_code != 0
    assert "No MLflow experiment found with id" in result.output
    mlflow.search_traces.assert_not_called()


def test_get_errors_when_explicit_name_missing():
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.return_value = None
    with mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow):
        result = CliRunner().invoke(
            tracing_mod.tracing_get, ["tr-x", "--experiment-name", "/Shared/nope"], obj=_Ctx()
        )
    assert result.exit_code != 0
    assert "No MLflow experiment named" in result.output
    mlflow.get_trace.assert_not_called()


def test_list_reads_local_dev_store_when_not_provisioned(tmp_path: pathlib.Path):
    # No workspace experiment yet, but a local `agentbricks dev` store exists -> list reads the local traces
    # over a short-lived REST server (not by opening the sqlite file), consistent with where `agentbricks dev`
    # traced pre-deploy, and tears the server down after.
    _project(tmp_path, experiment_name="/Shared/agentbricks_traces/demo")
    (tmp_path / ".agentbricks").mkdir()
    (tmp_path / ".agentbricks" / "mlflow.db").write_text("")  # only needs to exist
    mlflow = mock.Mock()
    # workspace miss, then local hit (bare project-name experiment served by the local read server)
    mlflow.get_experiment_by_name.side_effect = [None, mock.Mock(experiment_id="local-1", tags={})]
    mlflow.search_traces.return_value = [_trace("tr-local")]
    fake_server = mock.Mock()
    with (
        mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow),
        mock.patch.object(
            local_tracing_client.LocalTracingClient,
            "start_read",
            return_value=LocalTracingStart(fake_server, "http://127.0.0.1:5599"),
        ),
    ):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)[0]["trace_id"] == "tr-local"
    # read over the local REST server, not the workspace
    assert any(
        str(c.args[0]).startswith("http://127.0.0.1")
        for c in mlflow.set_tracking_uri.call_args_list
    )
    fake_server.terminate.assert_called_once()  # torn down after the read


def test_get_reads_local_dev_store_when_not_provisioned(tmp_path: pathlib.Path):
    # get resolves its store the same way as list: the local dev store (over a short-lived REST server)
    # when the workspace experiment isn't provisioned yet.
    _project(tmp_path, experiment_name="/Shared/agentbricks_traces/demo")
    (tmp_path / ".agentbricks").mkdir()
    (tmp_path / ".agentbricks" / "mlflow.db").write_text("")
    mlflow = mock.Mock()
    mlflow.get_experiment_by_name.side_effect = [None, mock.Mock(experiment_id="local-1", tags={})]
    mlflow.get_trace.return_value = _trace("tr-local")
    fake_server = mock.Mock()
    with (
        mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow),
        mock.patch.object(
            local_tracing_client.LocalTracingClient,
            "start_read",
            return_value=LocalTracingStart(fake_server, "http://127.0.0.1:5599"),
        ),
    ):
        result = CliRunner().invoke(
            tracing_mod.tracing_get,
            ["tr-local", "--source", str(tmp_path)],
            obj=_Ctx(output="json"),
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["trace_id"] == "tr-local"
    assert any(
        str(c.args[0]).startswith("http://127.0.0.1")
        for c in mlflow.set_tracking_uri.call_args_list
    )
    fake_server.terminate.assert_called_once()


def test_list_degrades_when_local_read_server_unavailable(tmp_path: pathlib.Path):
    # The local store exists but its short-lived read server can't start (e.g. uv missing) -> list
    # degrades to showing nothing rather than erroring.
    _project(tmp_path)  # unbound -> straight to the local store
    (tmp_path / ".agentbricks").mkdir()
    (tmp_path / ".agentbricks" / "mlflow.db").write_text("")
    mlflow = mock.Mock()
    with (
        mock.patch.object(tracing_mod, "_mlflow", return_value=mlflow),
        mock.patch.object(
            local_tracing_client.LocalTracingClient,
            "start_read",
            return_value=LocalTracingStart(None, None),
        ),
    ):
        result = CliRunner().invoke(
            tracing_mod.tracing_list, ["--source", str(tmp_path)], obj=_Ctx(output="json")
        )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output) == []
    mlflow.search_traces.assert_not_called()


def test_status_str_handles_enum_like_and_none():
    class _EnumLike:
        name = "OK"

    assert tracing_mod._status_str(_EnumLike()) == "OK"
    assert tracing_mod._status_str(None) is None


# --- local dev tracing server (`agentbricks dev`) ---------------------------------


def test_start_local_tracing_server_launches_sqlite_server(tmp_path: pathlib.Path, monkeypatch):
    # Launch `uvx mlflow server` backed by sqlite under .agentbricks/, returning the MLFLOW_* env pointing
    # at it (bare experiment name = project dir, no workspace path / username needed).
    monkeypatch.setattr(local_tracing_client, "_free_port", lambda: 5599)
    captured: dict = {}

    def _fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        return mock.Mock()

    monkeypatch.setattr(local_tracing_client.subprocess, "Popen", _fake_popen)
    result = local_tracing_client.LocalTracingClient().start_dev(tmp_path)
    assert result.server is not None
    assert result.environment["MLFLOW_TRACKING_URI"] == "http://127.0.0.1:5599"
    assert result.environment["MLFLOW_EXPERIMENT_NAME"] == tmp_path.resolve().name
    assert (tmp_path / ".agentbricks").is_dir()
    joined = " ".join(captured["cmd"])
    assert captured["cmd"][0] == "uvx" and "server" in captured["cmd"]
    assert "sqlite:///" in joined and ".agentbricks/mlflow.db" in joined
    # pinned interpreter (avoids source-building pyarrow on 3.13) + broad mlflow range (uvx cache reuse
    # across agentbricks releases; the server owns the schema and reads go over REST, so no exact-version pin)
    assert captured["cmd"][captured["cmd"].index("--python") + 1] == "3.12"
    assert "mlflow>=3.10,<4" in captured["cmd"]


def test_start_local_tracing_server_degrades_when_launch_fails(tmp_path: pathlib.Path, monkeypatch):
    # If the server process can't be spawned (e.g. uv missing), degrade to (None, {}) so `agentbricks dev`
    # runs without traces rather than aborting.
    monkeypatch.setattr(local_tracing_client, "_free_port", lambda: 5599)

    def _boom(cmd, **kwargs):
        raise OSError("uvx not found")

    monkeypatch.setattr(local_tracing_client.subprocess, "Popen", _boom)
    result = local_tracing_client.LocalTracingClient().start_dev(tmp_path)
    assert result.server is None and result.environment == {}
    assert result.warning is not None
    assert "uvx not found" in result.warning


def test_wait_for_server_false_when_process_exits():
    # If the server process dies before serving (e.g. an install/bind failure), detect the exit and
    # bail immediately rather than blocking for the whole timeout.
    server = mock.Mock()
    server.poll.return_value = 1  # already exited
    assert local_tracing_client._wait_for_server("http://127.0.0.1:1", server, timeout=1) is False


def test_wait_for_server_true_when_health_responds(monkeypatch):
    # Once the health endpoint answers 200, the server is ready to query.
    server = mock.Mock()
    server.poll.return_value = None  # still running
    resp_cm = mock.MagicMock()
    resp_cm.__enter__.return_value = mock.Mock(status=200)
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: resp_cm)
    assert local_tracing_client._wait_for_server("http://127.0.0.1:5599", server) is True


def test_start_read_server_degrades_when_launch_fails(tmp_path: pathlib.Path, monkeypatch):
    # A short-lived read server that can't spawn (uv missing) degrades to (None, None) so `list`/`get`
    # show nothing rather than aborting.
    monkeypatch.setattr(local_tracing_client, "_free_port", lambda: 5599)

    def _boom(cmd, **kwargs):
        raise OSError("uvx not found")

    monkeypatch.setattr(local_tracing_client.subprocess, "Popen", _boom)
    result = local_tracing_client.LocalTracingClient().start_read(tmp_path / "mlflow.db")
    assert result.server is None and result.base_url is None
    assert result.warning is not None
    assert "uvx not found" in result.warning


def test_start_read_server_stops_process_when_health_never_passes(tmp_path, monkeypatch):
    server = mock.Mock()
    monkeypatch.setattr(local_tracing_client, "_free_port", lambda: 5599)
    monkeypatch.setattr(local_tracing_client, "_wait_for_server", lambda *args: False)
    monkeypatch.setattr(local_tracing_client.subprocess, "Popen", lambda *args, **kwargs: server)

    result = local_tracing_client.LocalTracingClient().start_read(tmp_path / "mlflow.db")

    assert result.server is None and result.base_url is None
    assert result.warning == "local trace store did not come up"
    server.terminate.assert_called_once()
