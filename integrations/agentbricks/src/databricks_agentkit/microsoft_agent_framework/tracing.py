"""MLflow tool spans for Agent Framework function calls.

MLflow has no Agent Framework autolog. ``configure_tracing`` turns on OpenAI autolog, which records
each gateway model call as an LLM span; this middleware adds a TOOL span per function call, nested
under the invocation's root span from ``start_trace``. Agent Framework's own OpenTelemetry agent
spans are not exported to MLflow.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from agent_framework import FunctionInvocationContext, FunctionMiddleware


class ToolSpanMiddleware(FunctionMiddleware):
    """Record each tool call as an MLflow TOOL span when a trace is active (else a no-op)."""

    async def process(
        self,
        context: FunctionInvocationContext,
        call_next: Callable[[], Awaitable[None]],
    ) -> None:
        import mlflow
        from mlflow.entities import SpanType

        if mlflow.get_current_active_span() is None:
            await call_next()
            return
        with mlflow.start_span(name=context.function.name, span_type=SpanType.TOOL) as span:
            span.set_inputs(dict(context.arguments or {}))
            await call_next()
            span.set_outputs(_jsonable(context.result))


def _jsonable(value: Any) -> Any:
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    to_dict = getattr(value, "to_dict", None)
    return to_dict() if callable(to_dict) else value
