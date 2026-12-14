"""Optional MLflow spans for model calls and sandbox code actions.

`mlflow.smolagents.autolog()` traces agent runs and host-side tool calls but not `Model.generate()` or remote code
execution, so this package adds those spans itself. Spans are created only inside an active MLflow trace; without
MLflow, or outside a trace, nothing happens.
"""

from __future__ import annotations

import contextlib
import importlib
from collections.abc import Iterator
from typing import Any

__all__ = ["span"]


class _NoSpan:
    def set_inputs(self, value: Any) -> None:
        pass

    def set_outputs(self, value: Any) -> None:
        pass

    def set_attributes(self, value: dict[str, Any]) -> None:
        pass


@contextlib.contextmanager
def span(name: str, span_type: str, inputs: dict[str, Any] | None = None) -> Iterator[Any]:
    """A child span of the active MLflow trace, or a no-op span when there is none."""
    try:
        mlflow = importlib.import_module("mlflow")
        active = mlflow.get_current_active_span() is not None
    except Exception:  # noqa: BLE001  (tracing is optional)
        active = False
    if not active:
        yield _NoSpan()
        return
    with mlflow.start_span(name=name, span_type=span_type) as live:
        if inputs:
            live.set_inputs(inputs)
        yield live
