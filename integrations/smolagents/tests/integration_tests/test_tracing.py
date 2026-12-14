"""Live: MLflow traces on Databricks show model calls, host tools, Genie One MCP calls and sandbox code actions.

The test opts in to tracing itself (tracking URI, experiment, autolog), as an application would. The experiment
defaults to ``/Users/<identity>/smolagents-traces``; override it with ``SMOLAGENTS_TEST_EXPERIMENT``.
"""

from __future__ import annotations

import os
import time

import pytest
from smolagents import CodeAgent, ToolCallingAgent

from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor, GenieOneToolkit

mlflow = pytest.importorskip("mlflow")
pytest.importorskip("mcp")


@pytest.fixture(scope="module")
def tracing(identity):
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(
        os.environ.get("SMOLAGENTS_TEST_EXPERIMENT") or f"/Users/{identity}/smolagents-traces"
    )
    mlflow.smolagents.autolog()
    yield
    mlflow.smolagents.autolog(disable=True)


def _span_kinds(trace_id: str) -> list[tuple[str, str]]:
    mlflow.flush_trace_async_logging()
    for _ in range(10):
        trace = mlflow.get_trace(trace_id)
        if trace is not None:
            return [(str(span.span_type), span.name) for span in trace.data.spans]
        time.sleep(3)
    pytest.fail(f"trace {trace_id} not readable")


def test_host_trace_has_model_tool_and_mcp_spans(tracing, w, models):
    agent = ToolCallingAgent(
        tools=GenieOneToolkit(workspace_client=w).get_tools(),
        model=DatabricksModel(models["claude"], workspace_client=w),
        max_steps=5,
    )
    agent.run("Using Genie, how many trips are in samples.nyctaxi.trips? Answer with a number.")
    kinds = _span_kinds(mlflow.get_last_active_trace_id())
    types = {span_type for span_type, _ in kinds}
    assert {"AGENT", "CHAT_MODEL", "TOOL"} <= types
    assert any(name == "Genie One.genie_ask" for _, name in kinds)


def test_sandbox_trace_has_code_action_spans(tracing, w, models):
    with CodeAgent(
        tools=[],
        model=DatabricksModel(models["claude"], workspace_client=w),
        executor=DatabricksSandboxExecutor(workspace_client=w),
        max_steps=4,
    ) as agent:
        agent.run("Compute the sum of the squares of 1..10 in code and return it.")
    kinds = _span_kinds(mlflow.get_last_active_trace_id())
    assert ("CHAT_MODEL", f"DatabricksModel.{models['claude']}") in kinds
    assert any(name == "DatabricksSandbox.run_code" for _, name in kinds)
