"""Dataset and saved-trace evaluation workflows."""

from __future__ import annotations

import importlib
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
    ) -> tuple[Any, int]:
        records = load_eval_records(data_path, limit=limit)
        predict_fn = load_python_reference(predict_ref, self._source)
        scorers = [self._load_scorer(reference) for reference in scorer_refs]
        return self.evaluate_records(
            records,
            predict_fn,
            scorers,
            experiment_name=experiment_name,
        )

    def evaluate_records(
        self,
        records: Sequence[dict[str, Any]],
        predict_fn: Callable[..., Any],
        scorers: Sequence[Any],
        *,
        experiment_name: str | None = None,
    ) -> tuple[Any, int]:
        self._client.set_experiment(name=experiment_name)
        return self._client.evaluate(records, scorers, predict_fn), len(records)

    def evaluate_traces(
        self,
        experiment_id: str,
        scorer_refs: Sequence[str],
        *,
        trace_ids: Sequence[str] = (),
        run_id: str | None = None,
        max_results: int = 100,
    ) -> tuple[Any, list[Any]]:
        if bool(trace_ids) == bool(run_id):
            raise AgentCliError("Choose either --trace-id or --run-id.")
        if run_id:
            traces = self._client.search_traces(
                experiment_id, run_id=run_id, max_results=max_results
            )
        else:
            unique_ids = list(dict.fromkeys(trace_ids))
            traces = [
                self._client.get_trace(trace_id, experiment_id=experiment_id)
                for trace_id in unique_ids
            ]
            for trace in traces:
                actual_experiment_id = trace.info.experiment_id
                if actual_experiment_id is not None and str(actual_experiment_id) != experiment_id:
                    raise AgentCliError(
                        f"Trace {trace.info.trace_id!r} belongs to experiment "
                        f"{actual_experiment_id!r}, not {experiment_id!r}."
                    )
        if not traces:
            raise AgentCliError("No traces matched the selection.")
        scorers = [self._load_scorer(reference) for reference in scorer_refs]
        self._client.set_experiment(experiment_id=experiment_id)
        return self._client.evaluate(traces, scorers), traces

    def _load_scorer(self, reference: str) -> Any:
        if ":" in reference:
            scorer = load_python_reference(reference, self._source)
        else:
            scorers_module = getattr(self._client.module.genai, "scorers", None)
            if scorers_module is None:
                raise AgentCliError(
                    f"Unknown scorer {reference!r}.",
                    hint="Use a Python scorer as `module:callable` or list installed scorers.",
                )
            names = (reference, "".join(part.capitalize() for part in reference.split("_")))
            scorer = next(
                (getattr(scorers_module, name) for name in names if hasattr(scorers_module, name)),
                None,
            )
            if scorer is None:
                raise AgentCliError(
                    f"Unknown built-in scorer {reference!r}.",
                    hint="Run `agentbricks eval scorers list --builtin` to list installed scorers.",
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


def check_thresholds(
    specs: Sequence[dict[str, Any]], metrics: dict[str, Any]
) -> list[dict[str, Any]]:
    checks = []
    for spec in specs:
        metric = spec["metric"]
        if metric not in metrics:
            checks.append({**spec, "actual": None, "passed": False, "missing": True})
            continue
        actual = float(metrics[metric])
        if not math.isfinite(actual):
            passed = False
        elif spec["operator"] == ">=":
            passed = actual >= spec["threshold"]
        else:
            passed = actual <= spec["threshold"]
        checks.append({**spec, "actual": actual, "passed": passed})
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
