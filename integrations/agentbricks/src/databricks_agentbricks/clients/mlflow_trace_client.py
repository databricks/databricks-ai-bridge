"""MLflow lookups and reads for the tracing command."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Optional

from databricks_agentbricks.clients.tracing_client import _mlflow, _workspace_uri
from databricks_agentbricks.errors import AgentCliError

_UC_TRACE_TAG = "mlflow.experiment.databricksTraceDestinationPath"
_SQL_WAREHOUSE_ENV = "MLFLOW_TRACING_SQL_WAREHOUSE_ID"


def _get_experiment_by_id(mlflow: Any, experiment_id: str) -> Any | None:
    from mlflow.exceptions import MlflowException

    try:
        return mlflow.get_experiment(experiment_id)
    except MlflowException as exc:
        if getattr(exc, "error_code", "") == "RESOURCE_DOES_NOT_EXIST":
            return None
        raise


def _missing_warehouse_error(exc: Exception) -> Optional[AgentCliError]:
    """A clean error for MLflow escaping a nonexistent-warehouse NotFound, else None.

    MLflow resolves the configured warehouse against the warehouses API inside its reads and
    lets the SDK's NotFound surface as a traceback; its message names the warehouse, which is
    how a warehouse NotFound is told apart from an unrelated one.
    """
    if "SQL warehouse" not in str(exc):
        return None
    return AgentCliError(
        f"{str(exc).rstrip('.')}. Pass `--warehouse <id>` or set {_SQL_WAREHOUSE_ENV} to an "
        "existing warehouse.",
    )


@contextmanager
def _clean_warehouse_not_found() -> Iterator[None]:
    """Run one MLflow read, converting a nonexistent-warehouse NotFound into a CLI error.

    Only warehouse NotFound errors are converted; anything else passes through unchanged.
    """
    from databricks.sdk.errors import NotFound  # noqa: PLC0415

    try:
        yield
    except NotFound as exc:
        error = _missing_warehouse_error(exc)
        if error is not None:
            raise error from exc
        raise


class MLflowTraceClient:
    """Keep MLflow's profile, tracking URI, and warehouse effects behind one adapter."""

    def __init__(
        self,
        profile: Optional[str],
        *,
        mlflow_loader: Callable[[], Any] = _mlflow,
        default_warehouse_loader: Callable[[], tuple[Optional[str], Optional[str]]] | None = None,
    ) -> None:
        """``default_warehouse_loader`` resolves the workspace's default SQL warehouse, lazily.

        It returns the warehouse id plus why it is unusable when there is none, so the error can
        say which default failed (a settings value can outlive its warehouse). Only UC-backed
        reads with neither an explicit warehouse nor the env var reach it, so managed experiments
        never pay the lookup.
        """
        self._profile = profile
        self._mlflow_loader = mlflow_loader
        self._default_warehouse_loader = default_warehouse_loader
        self._module: Any | None = None

    @property
    def module(self) -> Any:
        if self._module is None:
            self._module = self._mlflow_loader()
        return self._module

    @property
    def workspace_uri(self) -> str:
        return _workspace_uri(self._profile)

    def select_workspace(self) -> None:
        self.module.set_tracking_uri(self.workspace_uri)

    def select_local(self, base_url: str) -> None:
        self.module.set_tracking_uri(base_url)

    def experiment_by_id(self, experiment_id: str) -> Any | None:
        return _get_experiment_by_id(self.module, experiment_id)

    def workspace_experiment_name_by_id(self, experiment_id: str) -> str | None:
        """Resolve an id in the selected workspace to its portable experiment name."""
        self.select_workspace()
        experiment = self.experiment_by_id(experiment_id)
        return experiment.name if experiment is not None else None

    def experiment_by_name(self, experiment_name: str) -> Any | None:
        return self.module.get_experiment_by_name(experiment_name)

    def search_traces(self, experiment_id: str, limit: int) -> list[Any]:
        with _clean_warehouse_not_found():
            return self.module.search_traces(
                locations=[experiment_id], max_results=limit, return_type="list"
            )

    def get_trace(self, trace_id: str) -> Any | None:
        with _clean_warehouse_not_found():
            return self.module.get_trace(trace_id)

    def resolve_warehouse_id(self, warehouse_id: Optional[str]) -> Optional[str]:
        return warehouse_id or os.environ.get(_SQL_WAREHOUSE_ENV)

    def require_warehouse_for_uc_read(self, experiment: Any, warehouse_id: Optional[str]) -> None:
        """Make sure a UC-backed read has a warehouse: flag/env, else the workspace default.

        A non-UC experiment returns before any default-warehouse lookup, and a failing lookup
        means "no default" (today's explicit-warehouse error), never a failed read. A default
        that exists but is unusable - a settings value can outlive its warehouse - is reported
        as such, since it would otherwise crash the read deep inside MLflow.
        """
        if _UC_TRACE_TAG not in (getattr(experiment, "tags", None) or {}):
            return
        why_not: Optional[str] = None
        if warehouse_id is None and self._default_warehouse_loader is not None:
            try:
                warehouse_id, why_not = self._default_warehouse_loader()
            except Exception:  # noqa: BLE001 - best-effort: a failing lookup means no default
                warehouse_id, why_not = None, None
        if warehouse_id is not None:
            os.environ[_SQL_WAREHOUSE_ENV] = warehouse_id
            return
        if why_not is not None:
            reason = why_not[0].upper() + why_not[1:].rstrip(".")
            hint = (
                f"{reason}. Pass `--warehouse <id>` or set {_SQL_WAREHOUSE_ENV} to an "
                "existing warehouse."
            )
        else:
            hint = (
                f"Pass --warehouse <id> (or set {_SQL_WAREHOUSE_ENV}); a workspace default SQL "
                "warehouse would also be used automatically."
            )
        raise AgentCliError(
            "Reading traces from a UC-backed experiment requires a SQL warehouse.",
            hint=hint,
        )

    def select_fallback_workspace(self, warehouse_id: Optional[str]) -> None:
        self.select_workspace()
        if warehouse_id:
            os.environ[_SQL_WAREHOUSE_ENV] = warehouse_id
