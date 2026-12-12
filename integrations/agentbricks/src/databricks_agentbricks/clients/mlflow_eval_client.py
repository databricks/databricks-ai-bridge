"""MLflow GenAI evaluation and saved-trace operations for the CLI."""

from __future__ import annotations

import functools
import os
import time
from collections.abc import Callable, Sequence
from typing import Any, Optional

from databricks_agentbricks.clients import sdk_session_cache
from databricks_agentbricks.clients.mlflow_trace_client import MLflowTraceClient
from databricks_agentbricks.clients.mlflow_ui import MlflowUi, workspace_ui
from databricks_agentbricks.clients.tracing_client import _mlflow, _workspace_uri
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.telemetry import background


class MLflowEvalClient:
    """Lazy MLflow adapter for evaluation, trace lookup, and run comparison."""

    def __init__(
        self,
        profile: Optional[str],
        tracking_uri: str | None = None,
        *,
        warehouse_id: str | None = None,
        mlflow_loader: Callable[[], Any] = _mlflow,
    ) -> None:
        self._profile = profile
        self._requested_tracking_uri = tracking_uri
        self._warehouse_id = warehouse_id
        self._mlflow_loader = mlflow_loader
        self._module: Any | None = None

    @property
    def tracking_uri(self) -> str:
        return (
            self._requested_tracking_uri
            or os.environ.get("MLFLOW_TRACKING_URI")
            or _workspace_uri(self._profile)
        )

    @property
    def module(self) -> Any:
        if self._module is None:
            try:
                mlflow = self._mlflow_loader()
            except ImportError as error:
                raise AgentCliError(
                    "GenAI evaluation requires the full MLflow package.",
                    hint=(
                        "Run this command in the agent project's environment with MLflow installed, "
                        "or install `databricks-agentbricks[eval]`."
                    ),
                ) from error
            try:
                genai = getattr(mlflow, "genai", None)
            except ImportError as error:
                raise AgentCliError(
                    "GenAI evaluation requires the full MLflow package.",
                    hint=(
                        "Run this command in the agent project's environment with MLflow installed, "
                        "or install `databricks-agentbricks[eval]`."
                    ),
                ) from error
            if genai is None or not callable(getattr(genai, "evaluate", None)):
                raise AgentCliError(
                    "This MLflow installation does not provide GenAI evaluation.",
                    hint=(
                        "Run eval in the agent project's environment, or install "
                        "`databricks-agentbricks[eval]`."
                    ),
                )
            # Before any MLflow client exists: tracking stores capture the credential function.
            sdk_session_cache.install()
            if self._profile:
                # The Databricks-managed judge and the project's predictor build their own SDK
                # clients from the environment, not from the tracking URI. Without this they fall
                # back to the default profile, and a judge on another workspace fails per record.
                os.environ["DATABRICKS_CONFIG_PROFILE"] = self._profile
            mlflow.set_tracking_uri(self.tracking_uri)
            self._module = mlflow
        return self._module

    @staticmethod
    def _mlflow_call(message: str, callback: Callable[[], Any]) -> Any:
        from mlflow.exceptions import MlflowException

        try:
            return callback()
        except MlflowException as error:
            raise AgentCliError(f"{message}: {error}") from error

    def evaluate(
        self,
        data: Any,
        scorers: Sequence[Any],
        predict_fn: Callable[..., Any] | None = None,
        *,
        run_id: str | None = None,
    ) -> Any:
        """Run `mlflow.genai.evaluate`, in the existing run `run_id` when given."""
        kwargs: dict[str, Any] = {"data": data, "scorers": list(scorers)}
        if predict_fn is not None:
            kwargs["predict_fn"] = predict_fn
        _send_eval_usage_events_in_background()
        _skip_mlflow_results_banner()
        module = self.module

        def evaluate() -> Any:
            if run_id is None:
                return module.genai.evaluate(**kwargs)
            # MLflow scores into the active run, so its metrics and assessments join that run.
            with module.start_run(run_id=run_id):
                return module.genai.evaluate(**kwargs)

        return self._mlflow_call("MLflow evaluation failed", evaluate)

    @functools.cached_property
    def ui(self) -> MlflowUi | None:
        """Links into the workspace's MLflow UI, or `None` when tracking is not on Databricks."""
        self.module  # noqa: B018 - installs the sign-in caches the lookup reuses.
        return workspace_ui(self.tracking_uri)

    def _require_experiment_read_access(self, experiment_id: str) -> None:
        module = self.module
        experiment = self._mlflow_call(
            f"Could not read MLflow experiment {experiment_id!r}",
            lambda: module.get_experiment(experiment_id),
        )
        trace_client = MLflowTraceClient(self._profile, mlflow_loader=lambda: module)
        warehouse_id = trace_client.resolve_warehouse_id(self._warehouse_id)
        trace_client.require_warehouse_for_uc_read(experiment, warehouse_id)

    def get_trace(self, trace_id: str, *, experiment_id: str) -> Any:
        self._require_experiment_read_access(experiment_id)
        return self._mlflow_call(
            f"Could not read MLflow trace {trace_id!r}",
            lambda: self.module.MlflowClient(tracking_uri=self.tracking_uri).get_trace(trace_id),
        )

    def search_traces(
        self,
        experiment_id: str,
        *,
        run_id: str | None = None,
        max_results: int = 100,
    ) -> list[Any]:
        self._require_experiment_read_access(experiment_id)
        result = self._mlflow_call(
            f"Could not search traces in MLflow experiment {experiment_id!r}",
            lambda: self.module.MlflowClient(tracking_uri=self.tracking_uri).search_traces(
                locations=[experiment_id],
                run_id=run_id,
                max_results=max_results,
                include_spans=True,
            ),
        )
        return list(result)

    def set_experiment(
        self, *, name: str | None = None, experiment_id: str | None = None
    ) -> str | None:
        """Select the run's experiment and return its id, or `None` to keep MLflow's active one."""
        if name is not None:
            experiment = self._mlflow_call(
                f"Could not select MLflow experiment {name!r}",
                lambda: self.module.set_experiment(experiment_name=name),
            )
            return str(experiment.experiment_id)
        if experiment_id is not None:
            self._mlflow_call(
                f"Could not select MLflow experiment {experiment_id!r}",
                lambda: self.module.set_experiment(experiment_id=experiment_id),
            )
            return experiment_id
        return None

    def get_registered_scorer(self, name: str, experiment_id: str | None) -> Any | None:
        """Latest version of a scorer registered in the experiment, or `None` if there is none.

        `experiment_id=None` searches MLflow's active experiment.
        """
        from mlflow.exceptions import MlflowException
        from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST, ErrorCode

        module = self.module
        try:
            return module.genai.scorers.get_scorer(name=name, experiment_id=experiment_id)
        except MlflowException as error:
            # Tracking stores report a missing scorer differently; MLflow's own CLI matches the text.
            missing = error.error_code == ErrorCode.Name(RESOURCE_DOES_NOT_EXIST)
            if missing or "not found" in str(error).lower():
                return None
            raise AgentCliError(f"Could not read registered scorer {name!r}: {error}") from error

    def log_run_metrics(self, run_id: str, metrics: dict[str, float]) -> None:
        """Add metrics to an existing, possibly finished, run."""
        if not metrics:
            return
        from mlflow.entities import Metric

        timestamp = int(time.time() * 1000)
        batch = [Metric(key, float(value), timestamp, 0) for key, value in metrics.items()]
        self._mlflow_call(
            f"Could not log metrics to MLflow run {run_id!r}",
            lambda: self.module.MlflowClient(tracking_uri=self.tracking_uri).log_batch(
                run_id, metrics=batch
            ),
        )

    def get_run_experiment_id(self, run_id: str) -> str:
        run = self._mlflow_call(
            f"Could not read MLflow run {run_id!r}",
            lambda: self.module.MlflowClient(tracking_uri=self.tracking_uri).get_run(run_id),
        )
        return str(run.info.experiment_id)

    def get_run_metrics(self, run_id: str) -> dict[str, float]:
        return self.get_run_summary(run_id)[0]

    def get_run_summary(self, run_id: str) -> tuple[dict[str, float], str]:
        """The run's metrics and the ID of its experiment, from one read."""
        run = self._mlflow_call(
            f"Could not read MLflow run {run_id!r}",
            lambda: self.module.MlflowClient(tracking_uri=self.tracking_uri).get_run(run_id),
        )
        return dict(run.data.metrics), str(run.info.experiment_id)

    def get_trace_experiment_id(self, trace_id: str) -> str | None:
        """The experiment a trace was logged to, or `None` for a trace stored outside one."""
        self.module  # noqa: B018 - sets the tracking URI and sign-in caches first.
        from mlflow.tracing.client import TracingClient

        info = self._mlflow_call(
            f"Could not read MLflow trace {trace_id!r}",
            lambda: TracingClient(tracking_uri=self.tracking_uri).get_trace_info(trace_id),
        )
        experiment_id = getattr(info, "experiment_id", None)
        return str(experiment_id) if experiment_id else None

    @property
    def tracks_to_databricks(self) -> bool:
        return self.tracking_uri.split(":", 1)[0] == "databricks"

    def create_dataset_from_traces(
        self, name: str, experiment_id: str, traces: Sequence[Any]
    ) -> Any:
        dataset = self._dataset_call(
            f"Could not create MLflow evaluation dataset {name!r}",
            lambda: self.module.genai.datasets.create_dataset(
                name=name, experiment_id=experiment_id
            ),
        )
        return self._dataset_call(
            f"Could not add traces to MLflow evaluation dataset {name!r}",
            lambda: dataset.merge_records(list(traces)),
        )

    def _dataset_call(self, message: str, callback: Callable[[], Any]) -> Any:
        """Like `_mlflow_call`, also covering the errors Databricks-managed datasets raise.

        On a workspace, MLflow hands datasets to `databricks-agents`, which raises `ValueError` for
        a bad name and `requests.HTTPError` for a refused request rather than `MlflowException`.
        """
        import requests

        try:
            return self._mlflow_call(message, callback)
        except ValueError as error:
            raise AgentCliError(f"{message}: {error}", hint=_DATASET_NAME_HINT) from error
        except requests.HTTPError as error:
            detail = _http_error_message(error)
            hint = _DATASET_NAME_HINT if "PERMISSION_DENIED" in detail else None
            raise AgentCliError(f"{message}: {detail}", hint=hint) from error

    def mlflow_cli_environment(self) -> dict[str, str]:
        """Environment variables that point an MLflow CLI command at this client's destination."""
        environment = {"MLFLOW_TRACKING_URI": self.tracking_uri, "MLFLOW_DISABLE_AGENT_HINT": "1"}
        if self._profile:
            environment["DATABRICKS_CONFIG_PROFILE"] = self._profile
        if self._warehouse_id:
            environment["MLFLOW_TRACING_SQL_WAREHOUSE_ID"] = self._warehouse_id
        return environment


_DATASET_NAME_HINT = (
    "On a Databricks workspace the dataset is a Unity Catalog table: pass "
    "`--name catalog.schema.table` for a schema where you can create tables, or use "
    "`agentbricks eval datasets export-traces` to write a local JSONL file instead."
)


def _http_error_message(error: Exception) -> str:
    """The `message` from a Databricks JSON error body, else the error's own text."""
    response = getattr(error, "response", None)
    try:
        body = response.json() if response is not None else None
    except ValueError:
        body = None
    status = getattr(response, "status_code", None)
    if isinstance(body, dict) and (body.get("message") or body.get("error_code")):
        detail = str(body.get("message") or body["error_code"])
        return f"{detail} (HTTP {status})" if status else detail
    return str(error).split("\n", 1)[0]


def _send_eval_usage_events_in_background() -> None:
    """Keep MLflow's evaluation usage report from holding up the result.

    MLflow sends it with retries before `evaluate` returns: about 0.4 s per evaluation, and over
    eight minutes when the endpoint is unavailable. The report is still sent, with the same
    payload and session id, while the rest of the command runs.
    """
    try:
        from mlflow.genai.evaluation import harness
        from mlflow.genai.evaluation import telemetry as eval_telemetry

        original = harness.emit_metric_usage_event
        session_key = eval_telemetry._SESSION_KEY
        sessions = eval_telemetry._sessions
    except (ImportError, AttributeError):
        return
    if getattr(original, "__agentbricks_background__", False):
        return

    def emit_metric_usage_event(*args: Any, **kwargs: Any) -> None:
        session_id = eval_telemetry._get_or_create_session_id()

        def send() -> None:
            setattr(sessions, session_key, session_id)
            original(*args, **kwargs)

        background.start(send, name="mlflow-eval-usage-event")

    emit_metric_usage_event.__agentbricks_background__ = True  # ty: ignore[unresolved-attribute]
    harness.emit_metric_usage_event = emit_metric_usage_event  # ty: ignore[invalid-assignment]


def _skip_mlflow_results_banner() -> None:
    """Drop the summary MLflow prints after `evaluate`; Agent Bricks prints its own.

    MLflow's banner links to the experiment's evaluation-runs overview, not the run's page, and
    reads the run again to build it.
    """
    try:
        from mlflow.genai.evaluation import base
    except ImportError:
        return
    if callable(getattr(base, "display_evaluation_output", None)):
        base.display_evaluation_output = _no_results_banner  # ty: ignore[invalid-assignment]


def _no_results_banner(run_id: str) -> None:
    del run_id
