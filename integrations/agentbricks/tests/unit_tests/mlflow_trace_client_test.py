"""MLflowTraceClient against a real local MLflow tracking store."""

from __future__ import annotations

import pathlib

import mlflow
import pytest
from mlflow import MlflowClient

from databricks_agentbricks.clients.mlflow_trace_client import MLflowTraceClient


@pytest.fixture
def file_tracking_store(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    # The file store keeps each trace's spans in a separate traces.json artifact, so a test can
    # make one trace's span download fail the way an unreachable artifact store does.
    monkeypatch.setenv("MLFLOW_ALLOW_FILE_STORE", "true")
    previous_uri = mlflow.get_tracking_uri()
    uri = (tmp_path / "mlruns").as_uri()
    mlflow.set_tracking_uri(uri)
    try:
        yield uri
    finally:
        mlflow.set_tracking_uri(previous_uri)


def _log_trace(client: MlflowClient, experiment_id: str, name: str) -> str:
    span = client.start_trace(name, experiment_id=experiment_id)
    client.end_trace(span.trace_id)
    return span.trace_id


def test_search_traces_keeps_traces_whose_span_data_cannot_be_downloaded(
    file_tracking_store: str, tmp_path: pathlib.Path
):
    client = MlflowClient()
    experiment_id = client.create_experiment("traces")
    readable = _log_trace(client, experiment_id, "readable")
    unreadable = _log_trace(client, experiment_id, "unreadable")
    mlflow.flush_trace_async_logging()
    span_files = list(tmp_path.glob(f"mlruns/{experiment_id}/traces/{unreadable}/**/traces.json"))
    assert len(span_files) == 1
    span_files[0].unlink()

    trace_client = MLflowTraceClient(None, mlflow_loader=lambda: mlflow)
    trace_client.select_local(file_tracking_store)
    traces = trace_client.search_traces(experiment_id, 10)

    assert {trace.info.trace_id for trace in traces} == {readable, unreadable}
