"""MLflow lookups and reads for the tracing command."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Optional

from databricks_agentbricks.clients.tracing_client import (
    _UC_TRACE_TAG,
    _mlflow,
    _workspace_uri,
)
from databricks_agentbricks.errors import AgentCliError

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


def _no_managed_compute_error(exc: Exception) -> Optional[AgentCliError]:
    """A clean error for a UC read the backend rejected for having no warehouse, else None.

    With no `--warehouse`, env var, or workspace default the read is sent with no warehouse,
    so the workspace's MLflow-managed compute serves it; a workspace without one rejects the
    read. MLflow surfaces that (or pre-maps it) as an MlflowException whose message names the
    SQL warehouse requirement, which is how it is told apart from unrelated errors.
    """
    text = str(exc)
    if not (
        "SQL warehouse ID is required for accessing traces in UC tables" in text
        or "sql_warehouse_id is required" in text
        or "Could not resolve a SQL warehouse ID" in text
    ):
        return None
    return AgentCliError(
        "This workspace has no default SQL warehouse or MLflow-managed compute for trace reads.",
        hint=f"Pass `--warehouse <id>` or set {_SQL_WAREHOUSE_ENV} to read UC-backed traces.",
    )


@contextmanager
def _clean_warehouse_errors() -> Iterator[None]:
    """Run one MLflow read, converting warehouse failures into clean CLI errors.

    A read fails over the warehouse in two ways: the configured warehouse does not exist (the
    SDK's NotFound escapes MLflow's warehouse check), or no warehouse was configured and the
    workspace has no MLflow-managed compute to serve the read (MLflow surfaces the backend's
    rejection). Only these convert; everything else passes through unchanged.
    """
    from databricks.sdk.errors import NotFound  # noqa: PLC0415
    from mlflow.exceptions import MlflowException  # noqa: PLC0415

    try:
        yield
    except NotFound as exc:
        error = _missing_warehouse_error(exc)
        if error is not None:
            raise error from exc
        raise
    except MlflowException as exc:
        error = _no_managed_compute_error(exc)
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
        default_warehouse_loader: Callable[[], Optional[str]] | None = None,
    ) -> None:
        """``default_warehouse_loader`` reads the workspace's default SQL warehouse, lazily.

        Only a UC-backed read with neither `--warehouse` nor the env var reaches it, so
        managed experiments and local reads never pay the lookup. A default that is missing,
        deleted, or unreadable is no default: the read keeps no warehouse and MLflow's
        managed compute serves it.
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
        with _clean_warehouse_errors():
            return self.module.search_traces(
                locations=[experiment_id], max_results=limit, return_type="list"
            )

    def get_trace(self, trace_id: str) -> Any | None:
        with _clean_warehouse_errors():
            return self.module.get_trace(trace_id)

    def resolve_warehouse_id(self, warehouse_id: Optional[str]) -> Optional[str]:
        """The read warehouse, mirroring MLflow's own resolution: the flag, else the env var.

        With neither, a UC-backed read falls back to the workspace's default SQL warehouse
        (:meth:`apply_default_warehouse`, once the experiment's UC-ness is known) and a read
        with no default either is sent with no warehouse, so the workspace's MLflow-managed
        compute serves it (or the backend rejects it, which the read boundary converts). An
        explicit flag is written back to the env var because that is the only channel MLflow's
        read APIs read.
        """
        if warehouse_id is None:
            return os.environ.get(_SQL_WAREHOUSE_ENV)
        os.environ[_SQL_WAREHOUSE_ENV] = warehouse_id
        return warehouse_id

    def apply_default_warehouse(self, experiment: Any) -> None:
        """Fall back to the workspace's default SQL warehouse for one UC-backed read.

        Reached after ``resolve_warehouse_id``, so only when neither the flag nor the env var
        set a warehouse, and only for a UC-backed experiment - the one read a warehouse can
        serve; a managed experiment never consults compute at all. The default is written to
        the same env var the flag uses, for this process only. A missing, deleted, or
        unreadable default is no default: the read keeps no warehouse and MLflow's managed
        compute serves it, with the read boundary reporting the backend's rejection when the
        workspace has none.
        """
        if os.environ.get(_SQL_WAREHOUSE_ENV) or self._default_warehouse_loader is None:
            return
        tags = getattr(experiment, "tags", None) or {}
        if _UC_TRACE_TAG not in tags:
            return
        try:
            warehouse_id = self._default_warehouse_loader()
        except Exception:  # noqa: BLE001 - best-effort: a failing lookup means no default
            return
        if warehouse_id:
            os.environ[_SQL_WAREHOUSE_ENV] = warehouse_id

    def select_fallback_workspace(self) -> None:
        self.select_workspace()
