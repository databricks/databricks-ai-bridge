"""Dataset and saved-trace evaluation workflows."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
import math
import os
import pathlib
import re
import sys
from collections.abc import Callable, Sequence
from typing import Any

from databricks_agentbricks.clients.mlflow_eval_client import MLflowEvalClient
from databricks_agentbricks.errors import AgentCliError

# MLflow's `TraceMetadataKey.SOURCE_RUN`; named here so reading it does not import MLflow.
_SOURCE_RUN_KEY = "mlflow.sourceRun"


@dataclasses.dataclass(frozen=True)
class TraceScoring:
    result: Any
    traces: list[Any]
    experiment_id: str
    # Whether the scores joined the run the traces came from, rather than a new run.
    added_to_existing_run: bool


def source_run_id(trace: Any) -> str | None:
    """The run that logged `trace`, from its `mlflow.sourceRun` metadata."""
    info = trace.info
    metadata = getattr(info, "trace_metadata", None) or getattr(info, "request_metadata", None)
    value = metadata.get(_SOURCE_RUN_KEY) if isinstance(metadata, dict) else None
    return str(value) if value else None


class EvalService:
    """Coordinate evaluation data, project callables, and MLflow."""

    def __init__(self, client: MLflowEvalClient, source: pathlib.Path) -> None:
        self._client = client
        self._source = source.resolve()

    def evaluate_dataset(
        self,
        data_path: pathlib.Path,
        predict_ref: str,
        scorer_refs: Sequence[str],
        *,
        limit: int | None = None,
        experiment_name: str | None = None,
        records: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, int, str | None]:
        """Return the MLflow result, the record count, and the ID of the experiment written to.

        `records` are the already-loaded contents of `data_path`, if the caller has them.
        """
        if records is None:
            records = load_eval_records(data_path, limit=limit)
        predict_fn = load_python_reference(predict_ref, self._source)
        # Registered judges resolve in the experiment this run writes to, so select it first.
        experiment_id = self._client.set_experiment(name=experiment_name)
        scorers = self._load_scorers(scorer_refs, experiment_id)
        result = self._client.evaluate(records, scorers, predict_fn)
        run_id = getattr(result, "run_id", None)
        if experiment_id is None and run_id:
            # Without --experiment, MLflow chose the experiment; the run records which one.
            experiment_id = self._client.get_run_experiment_id(run_id)
        return result, len(records), experiment_id

    def score_traces(
        self,
        scorer_refs: Sequence[str],
        *,
        trace_ids: Sequence[str] = (),
        run_id: str | None = None,
        experiment_id: str | None = None,
        max_results: int = 100,
    ) -> TraceScoring:
        """Score saved traces, adding the scores to the run the traces came from when there is one.

        The experiment comes from the run or the first trace unless `experiment_id` is given.
        """
        if bool(trace_ids) == bool(run_id):
            raise AgentCliError(
                "Choose either --run-id or --trace-id.",
                hint="Pass --run-id to score every trace in a run, or --trace-id for specific traces.",
            )
        if run_id:
            run_experiment_id = self._client.get_run_experiment_id(run_id)
            if experiment_id is not None and experiment_id != run_experiment_id:
                raise AgentCliError(
                    f"Run {run_id!r} belongs to experiment {run_experiment_id!r}, not "
                    f"{experiment_id!r}."
                )
            experiment_id = run_experiment_id
            traces = self._client.search_traces(
                experiment_id, run_id=run_id, max_results=max_results
            )
            target_run_id: str | None = run_id
        else:
            unique_ids = list(dict.fromkeys(trace_ids))
            if experiment_id is None:
                experiment_id = self._client.get_trace_experiment_id(unique_ids[0])
                if experiment_id is None:
                    raise AgentCliError(
                        f"Trace {unique_ids[0]!r} is not stored in an MLflow experiment.",
                        hint="Pass --experiment-id with the experiment that holds the traces.",
                    )
            traces = [
                self._client.get_trace(trace_id, experiment_id=experiment_id)
                for trace_id in unique_ids
            ]
            for trace in traces:
                actual_experiment_id = trace.info.experiment_id
                if actual_experiment_id is not None and str(actual_experiment_id) != experiment_id:
                    raise AgentCliError(
                        f"Trace {trace.info.trace_id!r} belongs to experiment "
                        f"{actual_experiment_id!r}, not {experiment_id!r}.",
                        hint="Score traces from one experiment at a time.",
                    )
            # Traces from one run get their scores in that run; a mix gets a new run.
            source_runs = {source_run_id(trace) for trace in traces}
            target_run_id = source_runs.pop() if len(source_runs) == 1 else None
        if not traces:
            raise AgentCliError("No traces matched the selection.")
        self._client.set_experiment(experiment_id=experiment_id)
        scorers = self._load_scorers(scorer_refs, experiment_id)
        result = self._client.evaluate(traces, scorers, run_id=target_run_id)
        return TraceScoring(
            result=result,
            traces=traces,
            experiment_id=experiment_id,
            added_to_existing_run=target_run_id is not None,
        )

    def _load_scorers(self, references: Sequence[str], experiment_id: str | None) -> list[Any]:
        scorers = [
            with_yes_no_mean(self._load_scorer(reference, experiment_id))
            for reference in references
        ]
        # Sets the tracking URI that MLflow's default judge model depends on.
        self._client.module  # noqa: B018
        require_judge_backends(references, scorers)
        return scorers

    def _builtin_scorer(self, reference: str) -> Any | None:
        scorers_module = getattr(self._client.module.genai, "scorers", None)
        scorer_base = getattr(scorers_module, "Scorer", None)
        if scorers_module is None or scorer_base is None:
            return None
        names = (reference, "".join(part.capitalize() for part in reference.split("_")))
        for name in names:
            value = getattr(scorers_module, name, None)
            # The module also exports helpers such as `get_scorer`; only scorers count.
            if isinstance(value, scorer_base) or (
                isinstance(value, type) and issubclass(value, scorer_base)
            ):
                return value
        return None

    def _load_scorer(self, reference: str, experiment_id: str | None) -> Any:
        if ":" in reference:
            scorer = load_python_reference(reference, self._source)
        else:
            # Built-ins win over a registered judge with the same name, as in MLflow's
            # `traces evaluate`, so a name means the same scorer in both commands.
            scorer = self._builtin_scorer(reference)
            if scorer is None:
                scorer = self._client.get_registered_scorer(reference, experiment_id)
            if scorer is None:
                where = (
                    f"experiment {experiment_id}"
                    if experiment_id
                    else "the active MLflow experiment"
                )
                listed = experiment_id or "<id>"
                raise AgentCliError(
                    f"Unknown scorer {reference!r}: not a built-in scorer or a judge registered "
                    f"in {where}.",
                    hint=(
                        "Run `agentbricks eval scorers list --builtin` or `agentbricks eval scorers "
                        f"list --experiment-id {listed}`, or pass a Python scorer as "
                        "`module:callable`."
                    ),
                )
        if isinstance(scorer, type):
            try:
                scorer = scorer()
            except TypeError as error:
                raise AgentCliError(
                    f"Scorer {reference!r} requires constructor arguments.",
                    hint="Wrap it in a Python scorer callable and pass `module:callable`.",
                ) from error
        if not callable(scorer):
            raise AgentCliError(f"Scorer {reference!r} is not callable.")
        return scorer


# MLflow's name for the Databricks-managed judge, its default model under a Databricks tracking URI.
_DATABRICKS_JUDGE_MODEL = "databricks"


def _databricks_agents_installed() -> bool:
    try:
        return importlib.util.find_spec("databricks.agents") is not None
    except (ImportError, ValueError):
        return False


def with_yes_no_mean(scorer: Any) -> Any:
    """Give a text-verdict LLM judge a `<name>/mean` metric, so `--threshold` and `compare` work.

    `make_judge` (and so `agentbricks eval scorers register-llm-judge`) gives judges that return
    text no aggregations, so MLflow logs no run metric for them. It takes no aggregations
    argument, so the empty list is never a user's choice. MLflow's mean counts "yes" as 1 and
    "no" as 0 and leaves out other text, matching the built-in yes/no judges.
    """
    from mlflow.genai.judges.base import Judge

    if isinstance(scorer, Judge) and scorer.aggregations == []:
        return scorer.model_copy(update={"aggregations": ["mean"]})
    return scorer


def _judge_model(scorer: Any) -> str | None:
    """The model an LLM judge scores with, or `None` for code scorers."""
    from mlflow.genai.judges.base import Judge

    if not isinstance(scorer, Judge) or not hasattr(scorer, "model"):
        return None
    if scorer.model:
        return scorer.model
    from mlflow.genai.judges.utils import get_default_model

    return get_default_model()


def require_judge_backends(references: Sequence[str], scorers: Sequence[Any]) -> None:
    """Fail before the predictor runs when a judge's model backend is not installed.

    Without this, MLflow reports the missing backend only when the judge scores, after the
    predictor has already been called (and possibly billed) for every record.
    """
    if _databricks_agents_installed():
        return
    for reference, scorer in zip(references, scorers, strict=True):
        if _judge_model(scorer) == _DATABRICKS_JUDGE_MODEL:
            raise AgentCliError(
                f"Scorer {reference!r} uses the Databricks-managed judge model, which requires "
                "the `databricks-agents` package.",
                hint=(
                    "Install `databricks-agentbricks[eval]`, or add `databricks-agents` to the "
                    "agent project's dependencies (for example `uv add databricks-agents`)."
                ),
            )


def load_eval_records(path: pathlib.Path, *, limit: int | None = None) -> list[dict[str, Any]]:
    """Load JSONL records with MLflow's inputs and optional expectations shape."""
    if limit is not None and limit < 1:
        raise AgentCliError("--limit must be greater than zero.")
    if not path.is_file():
        raise AgentCliError(f"Evaluation data file does not exist: {path}")

    records: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise AgentCliError(
                        f"Invalid JSON on line {line_number} of {path}: {error.msg}."
                    ) from error
                if not isinstance(record, dict) or not isinstance(record.get("inputs"), dict):
                    raise AgentCliError(
                        f"Line {line_number} of {path} must be an object with an `inputs` object."
                    )
                expectations = record.get("expectations")
                if expectations is not None and not isinstance(expectations, dict):
                    raise AgentCliError(
                        f"Line {line_number} of {path} has a non-object `expectations` value."
                    )
                records.append(record)
                if limit is not None and len(records) >= limit:
                    break
    except OSError as error:
        raise AgentCliError(f"Could not read evaluation data file {path}: {error}") from error
    if not records:
        raise AgentCliError(f"Evaluation data file contains no records: {path}")
    return records


def load_python_reference(reference: str, source: pathlib.Path) -> Callable[..., Any]:
    """Load a project callable written as ``module.path:attribute``."""
    module_name, separator, attribute_path = reference.partition(":")
    if not separator or not module_name or not attribute_path:
        raise AgentCliError(
            f"Invalid Python reference {reference!r}.",
            hint="Use `module.path:callable`, for example `agent.eval:predict`.",
        )
    source_path = str(source.resolve())
    if source_path not in sys.path:
        sys.path.insert(0, source_path)
        importlib.invalidate_caches()
    try:
        value: Any = importlib.import_module(module_name)
        for attribute in attribute_path.split("."):
            value = getattr(value, attribute)
    except (ImportError, AttributeError) as error:
        raise AgentCliError(
            f"Could not load Python reference {reference!r}: {error}.",
            hint="Run from the agent project's Python environment so its modules and dependencies are available.",
        ) from error
    if not callable(value):
        raise AgentCliError(f"Python reference {reference!r} is not callable.")
    return value


def parse_thresholds(values: Sequence[str]) -> list[dict[str, Any]]:
    """Parse quality gates such as ``accuracy>=0.9`` and ``latency<=500``."""
    checks = []
    for value in values:
        match = re.fullmatch(r"(.+?)(>=|<=)(-?\d+(?:\.\d+)?)", value)
        if not match:
            raise AgentCliError(
                f"Invalid threshold {value!r}.",
                hint="Use `--threshold metric>=value` or `--threshold metric<=value`.",
            )
        metric, operator, raw_threshold = match.groups()
        threshold = float(raw_threshold)
        if not math.isfinite(threshold):
            raise AgentCliError(f"Threshold for {metric!r} must be finite.")
        checks.append({"metric": metric, "operator": operator, "threshold": threshold})
    return checks


# Run metric holding how many records a scorer failed on. MLflow's `<scorer>/mean` leaves those
# records out, so `compare` reads this to tell a real score from one that skipped failures.
ERROR_COUNT_SUFFIX = "/error_count"


def scorer_error_counts(result: Any) -> dict[str, int]:
    """Count the records each scorer failed on, from MLflow's per-record results.

    Every scorer in the results is included, with 0 when it never failed, so a logged count of 0
    means "checked, no errors" rather than "not recorded".
    """
    frame = getattr(result, "result_df", None)
    if frame is None:
        return {}
    # `<name>/value` columns also hold dataset expectations, so take scorer names from the run's
    # metrics, plus error columns for a scorer that failed on every record and logged no metric.
    metrics = getattr(result, "metrics", None) or {}
    counts = {name.rsplit("/", 1)[0]: 0 for name in metrics if "/" in name}
    for column in frame.columns:
        if column.endswith("/error_message"):
            failed = int(frame[column].fillna("").astype(str).str.len().gt(0).sum())
            counts[column.removesuffix("/error_message")] = failed
    return counts


def check_thresholds(
    specs: Sequence[dict[str, Any]],
    metrics: dict[str, Any],
    scorer_errors: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Check each gate; a gate also fails when its scorer errored on any record.

    MLflow aggregates only the records a scorer succeeded on, so a judge that fails on the hardest
    records (for example, on an auth error) can otherwise raise the metric and pass the gate.
    """
    errors = scorer_errors or {}
    checks = []
    for spec in specs:
        metric = spec["metric"]
        failed_records = errors.get(metric.rsplit("/", 1)[0], 0)
        error_fields = {"scorer_errors": failed_records} if failed_records else {}
        if metric not in metrics:
            checks.append(
                {**spec, "actual": None, "passed": False, "missing": True, **error_fields}
            )
            continue
        actual = float(metrics[metric])
        if failed_records or not math.isfinite(actual):
            passed = False
        elif spec["operator"] == ">=":
            passed = actual >= spec["threshold"]
        else:
            passed = actual <= spec["threshold"]
        checks.append({**spec, "actual": actual, "passed": passed, **error_fields})
    return checks


def validate_results_path(destination: pathlib.Path) -> None:
    """Prepare a results directory and reject an existing target before evaluation starts."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise AgentCliError(
            f"Could not create results directory {destination.parent}: {error}"
        ) from error
    if destination.exists() or destination.is_symlink():
        raise AgentCliError(f"Results file already exists: {destination}")


def write_results_csv(result: Any, destination: pathlib.Path) -> None:
    """Write per-record evaluation output to a private, new CSV file."""
    frame = getattr(result, "result_df", None)
    if frame is None:
        raise AgentCliError("MLflow did not return a per-record results table.")
    try:
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as error:
        raise AgentCliError(f"Results file already exists: {destination}") from error
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as output:
            frame.to_csv(output, index=False)
    except OSError as error:
        destination.unlink(missing_ok=True)
        raise AgentCliError(f"Could not write results file {destination}: {error}") from error
