"""Unit tests for the E2E leftover sweep's UC trace-table cleanup.

The live suites cover the sweep against a real workspace; these pin the safety rules that
keep it there - which objects an experiment's tags own, that only the experiment's own
table prefix is ever dropped, and that failures stay best-effort.
"""

from __future__ import annotations

import types
from unittest import mock

from databricks.sdk.errors import NotFound
from databricks.sdk.service.ml import Experiment, ExperimentTag, GetExperimentResponse
from harness.cleanup import _delete_leaked_experiments
from harness.workspace import Workspace, uc_trace_object_names

_DEST_TAG = "mlflow.experiment.databricksTraceDestinationPath"
_SPAN_TAG = "mlflow.experiment.databricksTraceSpanStorageTable"
_LOG_TAG = "mlflow.experiment.databricksTraceLogStorageTable"
_ANNOTATION_TAG = "mlflow.experiment.databricksTraceAnnotationStorageTable"

# The objects a linked experiment owns: the per-kind base tables plus the per-prefix GenAI
# views, everything else in the schema excluded.
_OWNED_NAMES = [
    "uc_catalog.default.experiment_6051921418418893_42_otel_spans",
    "uc_catalog.default.experiment_6051921418418893_42_otel_logs",
    "uc_catalog.default.experiment_6051921418418893_42_otel_annotations",
    "uc_catalog.default.experiment_6051921418418893_42_otel_metrics",
    "uc_catalog.default.experiment_6051921418418893_42_trace_unified",
    "uc_catalog.default.experiment_6051921418418893_42_trace_metadata",
]


def _prefix_linked_tags(experiment_id: str = "42") -> dict[str, str]:
    """The tags MLflow's per-experiment (table-prefix) link stamps, keyed as a dict."""
    prefix = f"experiment_6051921418418893_{experiment_id}"
    location = f"uc_catalog.default.{prefix}"
    return {
        _DEST_TAG: location,
        _SPAN_TAG: f"{location}_otel_spans",
        _LOG_TAG: f"{location}_otel_logs",
        _ANNOTATION_TAG: f"{location}_otel_annotations",
    }


def _prefix_linked_experiment(experiment_id: str = "42"):
    """An experiment carrying the link's tags as a dict, the shape the tag parser reads."""
    return types.SimpleNamespace(
        experiment_id=experiment_id, tags=_prefix_linked_tags(experiment_id)
    )


def _sdk_experiment_response(tags: dict[str, str]) -> GetExperimentResponse:
    """The SDK's answer to experiments.get_experiment: the experiment nested, tags listed."""
    return GetExperimentResponse(
        experiment=Experiment(
            tags=[ExperimentTag(key=key, value=value) for key, value in tags.items()]
        )
    )


def test_uc_trace_object_names_covers_tables_and_per_prefix_views():
    # The base tables the CLI's tag parsing finds, plus the per-prefix GenAI views the server
    # creates next to them; nothing else, so the schema's shared objects are never touched.
    names = uc_trace_object_names(_prefix_linked_experiment())
    assert names == _OWNED_NAMES


def test_uc_trace_object_names_skips_a_shared_schema_level_location():
    # A schema-level link shares one table set with every experiment in the schema; it is the
    # schema cleanup's to delete, not this experiment's.
    experiment = types.SimpleNamespace(
        experiment_id="1",
        tags={
            _DEST_TAG: "uc_catalog.default",
            _SPAN_TAG: "uc_catalog.default.mlflow_experiment_trace_otel_spans",
        },
    )
    assert uc_trace_object_names(experiment) == []


def test_uc_trace_object_names_skips_a_managed_experiment():
    assert uc_trace_object_names(types.SimpleNamespace(experiment_id="1", tags={})) == []


def test_uc_trace_object_names_keeps_only_the_experiment_own_prefix():
    # Hand-moved tags could name tables outside the experiment's own prefix; those stay.
    experiment = types.SimpleNamespace(
        experiment_id="42",
        tags={
            _DEST_TAG: "uc_catalog.default.experiment_6051921418418893_42",
            _SPAN_TAG: "uc_catalog.default.someone_elses_otel_spans",
        },
    )
    assert "uc_catalog.default.someone_elses_otel_spans" not in uc_trace_object_names(experiment)


def _workspace_with_experiment(response, *, delete_error: Exception | None = None):
    """A Workspace whose SDK client serves one experiment response and records deletions."""
    workspace = Workspace.__new__(Workspace)
    client = mock.Mock()
    client.experiments.get_experiment.return_value = response
    if delete_error is not None:
        client.tables.delete.side_effect = delete_error
    workspace.client = client
    return workspace, client


def test_delete_uc_trace_tables_reads_the_sdk_tag_list_and_drops_the_own_objects():
    # experiments.get_experiment answers with the experiment nested in the response and its
    # tags listed as key/value pairs (not the dict the tag parser reads); the sweep unwraps
    # and converts them, then drops exactly the experiment's own tables and per-prefix views.
    workspace, client = _workspace_with_experiment(_sdk_experiment_response(_prefix_linked_tags()))
    assert workspace.delete_uc_trace_tables("42") == []
    assert [call.args[0] for call in client.tables.delete.call_args_list] == _OWNED_NAMES


def test_delete_uc_trace_tables_is_best_effort():
    # A table that cannot be dropped is reported, not raised, and the sweep continues to the
    # rest and to the experiment deletion; a missing table counts as deleted.
    workspace, client = _workspace_with_experiment(_sdk_experiment_response(_prefix_linked_tags()))
    client.tables.delete.side_effect = [
        None,  # spans
        NotFound("gone"),  # logs: already deleted
        PermissionError("no MODIFY"),  # annotations: reported
        None,  # metrics
        None,  # view
        None,  # view
    ]
    failures = workspace.delete_uc_trace_tables("42")
    assert failures == [
        "uc_catalog.default.experiment_6051921418418893_42_otel_annotations: no MODIFY"
    ]
    assert client.tables.delete.call_count == 6


def test_delete_uc_trace_tables_reports_an_unreadable_experiment():
    workspace, client = _workspace_with_experiment(_sdk_experiment_response(_prefix_linked_tags()))
    client.experiments.get_experiment.side_effect = PermissionError("experiment hidden")
    failures = workspace.delete_uc_trace_tables("42")
    assert failures == ["read of experiment 42: experiment hidden"]
    client.tables.delete.assert_not_called()


def test_delete_uc_trace_tables_drops_nothing_without_parseable_tags():
    # A response whose experiment or tags are absent owns nothing: the sweep deletes no table
    # rather than guessing, and reports no failure.
    for response in (
        GetExperimentResponse(),
        GetExperimentResponse(experiment=Experiment(tags=None)),
    ):
        workspace, client = _workspace_with_experiment(response)
        assert workspace.delete_uc_trace_tables("42") == []
        client.tables.delete.assert_not_called()


def test_delete_leaked_experiments_drops_tables_before_the_experiment():
    # The tables are read from the experiment's tags, so they must go before the experiment
    # does; a table failure never blocks the experiment deletion.
    workspace = mock.create_autospec(Workspace, instance=True)
    workspace.experiments_with_prefix.return_value = ["42", "43"]
    workspace.delete_uc_trace_tables.side_effect = [
        ["some table: no MODIFY"],  # experiment 42: reported, sweep continues
        [],  # experiment 43
    ]
    workspace.delete_experiment.side_effect = [None, PermissionError("no delete")]
    failures = _delete_leaked_experiments(workspace, "run-1")
    assert failures == [
        "UC trace tables of 42: some table: no MODIFY",
        "experiment 43: no delete",
    ]
    # Tables before their experiment, one sweep per experiment.
    order = [(call[0], call[1]) for call in workspace.method_calls]
    assert order == [
        ("experiments_with_prefix", ("/Shared/agentbricks_traces/t-run-1-",)),
        ("delete_uc_trace_tables", ("42",)),
        ("delete_experiment", ("42",)),
        ("delete_uc_trace_tables", ("43",)),
        ("delete_experiment", ("43",)),
    ]
