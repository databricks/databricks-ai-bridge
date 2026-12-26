"""An ADK invocation records an MLflow trace with root, LLM, and tool spans."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")

import mlflow  # noqa: E402
from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.apps import App  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.adk.tools import FunctionTool  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import gateway  # noqa: E402, F401

from databricks_agentkit.google_adk import (  # noqa: E402
    chat_model,
    configure_tracing,
    start_trace,
    tracing_plugin,
)
from databricks_agentkit.runtime import tracing as runtime_tracing  # noqa: E402


def get_weather() -> str:
    """Get the weather."""
    return "sunny"


@pytest.fixture
def tracing(monkeypatch, tmp_path):
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "adk-tracing-test")
    monkeypatch.setenv("MLFLOW_ENABLE_ASYNC_TRACE_LOGGING", "false")
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment("adk-tracing-test")
    # Registered before configure_tracing() flips it, so teardown restores the original value.
    monkeypatch.setattr(runtime_tracing, "_enabled", runtime_tracing._enabled)
    mlflow.tracing.enable()
    yield
    mlflow.litellm.autolog(disable=True)
    mlflow.tracing.disable()


@pytest.mark.asyncio
async def test_invocation_trace_has_root_llm_and_tool_spans(gateway, tracing):  # noqa: F811
    url, _requests = gateway
    configure_tracing()
    client = SimpleNamespace(
        config=SimpleNamespace(host=url, authenticate=lambda: {"Authorization": "Bearer t"})
    )
    agent = LlmAgent(
        name="agent",
        model=chat_model("system.ai.claude-sonnet-5-5", workspace_client=cast(Any, client)),
        tools=[FunctionTool(get_weather)],
    )
    runner = Runner(
        app=App(name="agent", root_agent=agent, plugins=[tracing_plugin()]),
        session_service=InMemorySessionService(),
        auto_create_session=True,
    )
    with start_trace(name="invoke", inputs={"q": "weather?"}, session_id="s1"):
        async for _ in runner.run_async(
            user_id="alice", session_id="s1", new_message=types.UserContent("weather?")
        ):
            pass
    await runner.close()

    trace = mlflow.get_trace(mlflow.get_last_active_trace_id())
    spans = trace.data.spans
    root = next(span for span in spans if span.parent_id is None)
    assert root.name == "invoke"
    assert trace.info.trace_metadata["mlflow.trace.session"] == "s1"
    tool = next(span for span in spans if span.span_type == "TOOL")
    assert tool.name == "get_weather"
    assert tool.parent_id == root.span_id
    assert tool.outputs == "sunny"
    assert sum(span.span_type in ("LLM", "CHAT_MODEL") for span in spans) == 2
