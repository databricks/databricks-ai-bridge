"""MLflow tracing for an ADK agent: LLM spans from LiteLLM autolog, tool spans from an ADK plugin.

MLflow has no ADK autolog, and ADK's native OpenTelemetry agent spans are not forwarded to MLflow.
``configure_tracing()`` turns on ``mlflow.litellm.autolog`` (the model calls ``chat_model`` makes),
and ``tracing_plugin()`` records one TOOL span per tool call under the active trace. Open the root
span per invocation with ``start_trace``.
"""

from __future__ import annotations

from typing import Any

from google.adk.plugins.base_plugin import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext


def configure_tracing() -> None:
    """Enable MLflow tracing with LiteLLM autologging. Call once at startup.

    Safe to call unconditionally: tracing turns on only when the MLflow destination and experiment
    are configured (see :func:`databricks_agentkit.runtime.configure_tracing`).
    """
    import mlflow

    from databricks_agentkit.runtime import configure_tracing as _configure_tracing

    _configure_tracing(autolog=mlflow.litellm.autolog)


class ToolTracingPlugin(BasePlugin):
    """An ADK plugin that records each tool call as an MLflow TOOL span.

    Spans attach to the active span (the ``start_trace`` root), so they are recorded only while a
    trace is open; with tracing disabled the callbacks do nothing.
    """

    def __init__(self) -> None:
        super().__init__(name="agentbricks_tool_tracing")
        self._spans: dict[str, Any] = {}

    async def before_tool_callback(
        self, *, tool: BaseTool, tool_args: dict[str, Any], tool_context: ToolContext
    ) -> dict[str, Any] | None:
        import mlflow
        from mlflow.entities import SpanType

        parent = mlflow.get_current_active_span()
        if parent is None or not tool_context.function_call_id:
            return None
        self._spans[tool_context.function_call_id] = mlflow.start_span_no_context(
            name=tool.name,
            span_type=SpanType.TOOL,
            parent_span=parent,
            inputs=tool_args,
        )
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        span = self._spans.pop(tool_context.function_call_id or "", None)
        if span is not None:
            span.end(outputs=result)
        return None

    async def on_tool_error_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        error: Exception,
    ) -> dict[str, Any] | None:
        from mlflow.entities import SpanStatusCode

        span = self._spans.pop(tool_context.function_call_id or "", None)
        if span is not None:
            span.record_exception(error)
            span.end(status=SpanStatusCode.ERROR)
        return None


def tracing_plugin() -> ToolTracingPlugin:
    """The ADK plugin that adds tool spans; pass it in ``App(plugins=[...])``."""
    return ToolTracingPlugin()
