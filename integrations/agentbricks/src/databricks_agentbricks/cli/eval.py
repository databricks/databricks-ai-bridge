"""`agentbricks eval` dataset and saved-trace evaluation commands."""

from __future__ import annotations

import contextlib
import dataclasses
import json
import os
import pathlib
import subprocess
import sys
import tempfile
from typing import Any

import click

from databricks_agentbricks.clients.mlflow_eval_client import MLflowEvalClient
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.presentation import render
from databricks_agentbricks.presentation.group import AgentBricksPassthroughCommand
from databricks_agentbricks.services.eval_service import (
    EvalService,
    check_thresholds,
    load_eval_records,
    parse_thresholds,
    validate_results_path,
    write_results_csv,
)


@dataclasses.dataclass
class EvalContext:
    profile: str | None
    output: str
    source: pathlib.Path
    tracking_uri: str | None = None
    warehouse_id: str | None = None


_DEMO_EXPERIMENT = "agentbricks-eval-demo"
_DEMO_RECORDS = [
    {
        "inputs": {"order_id": "1001"},
        "expectations": {"status": "shipped", "delivery_date": "2026-12-01"},
    },
    {
        "inputs": {"order_id": "1002"},
        "expectations": {"status": "processing", "delivery_date": "2026-12-02"},
    },
    {
        "inputs": {"order_id": "1003"},
        "expectations": {"status": "delivered", "delivery_date": "2026-11-30"},
    },
    {
        "inputs": {"order_id": "1004"},
        "expectations": {"status": "delayed", "delivery_date": "2026-12-05"},
    },
]
_DEMO_PREDICTIONS = {
    "1001": {"status": "shipped", "delivery_date": "2026-12-01"},
    "1002": {"status": "processing", "delivery_date": "2026-12-03"},
    "1003": {"status": "delivered", "delivery_date": "2026-11-30"},
    "1004": {"status": "delayed", "delivery_date": "2026-12-05"},
}


def _demo_predict(order_id: str) -> dict[str, str]:
    return _DEMO_PREDICTIONS[order_id]


def _demo_order_status_matches(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    return outputs.get("status") == expectations.get("status")


def _demo_delivery_date_matches(outputs: dict[str, Any], expectations: dict[str, Any]) -> bool:
    return outputs.get("delivery_date") == expectations.get("delivery_date")


def _demo_tracking_uri() -> str:
    path = pathlib.Path(tempfile.gettempdir()) / "agentbricks-eval-demo.db"
    return f"sqlite:///{path.as_posix()}"


def _context(
    root_context: Any, *, tracking_uri: str | None = None, warehouse_id: str | None = None
) -> EvalContext:
    if isinstance(root_context, EvalContext):
        return dataclasses.replace(
            root_context,
            tracking_uri=tracking_uri or root_context.tracking_uri,
            warehouse_id=warehouse_id or root_context.warehouse_id,
        )
    return EvalContext(
        profile=root_context.profile,
        output=root_context.output,
        source=pathlib.Path("."),
        tracking_uri=tracking_uri,
        warehouse_id=warehouse_id,
    )


def _client(context: EvalContext) -> MLflowEvalClient:
    return MLflowEvalClient(
        context.profile,
        tracking_uri=context.tracking_uri,
        warehouse_id=context.warehouse_id,
    )


def _service(context: EvalContext) -> EvalService:
    return EvalService(_client(context), context.source)


def _result_metrics(result: Any) -> dict[str, Any]:
    return dict(getattr(result, "metrics", {}) or {})


def _render_evaluation(
    context: EvalContext,
    result: Any,
    *,
    record_count: int,
    trace_ids: list[str] | None = None,
    threshold_checks: list[dict[str, Any]] | None = None,
    results_csv: pathlib.Path | None = None,
    tracking_uri: str | None = None,
) -> bool:
    metrics = _result_metrics(result)
    checks = threshold_checks or []
    passed = all(check["passed"] for check in checks)
    payload: dict[str, Any] = {
        "run_id": getattr(result, "run_id", None),
        "record_count": record_count,
        "metrics": metrics,
        "passed": passed,
    }
    if trace_ids is not None:
        payload.update(
            {"mode": "existing_traces", "trace_ids": trace_ids, "prediction_rerun": False}
        )
    if checks:
        payload["threshold_checks"] = checks
    if results_csv is not None:
        payload["results_csv"] = str(results_csv)
    if tracking_uri is not None:
        payload["tracking_uri"] = tracking_uri

    if context.output == "json":
        render.emit_json(payload)
        return passed

    if metrics:
        render.resource_table(
            "Evaluation metrics",
            [("Metric", "left"), ("Score", "right")],
            [[name, value] for name, value in sorted(metrics.items())],
        )
    fields: dict[str, Any] = {"Run ID": payload["run_id"] or "-", "Records": record_count}
    if trace_ids is not None:
        fields["Traces"] = len(trace_ids)
    if results_csv is not None:
        fields["Results CSV"] = results_csv
    if tracking_uri is not None:
        fields["Tracking URI"] = tracking_uri
    if passed:
        render.success("Evaluation complete", fields=fields)
    else:
        render.detail("Agent Evaluation", "Quality gate failed", fields, status="FAILED")
    if checks:
        render.resource_table(
            "Quality gates",
            [
                ("Metric", "left"),
                ("Operator", "center"),
                ("Threshold", "right"),
                ("Actual", "right"),
                ("Passed", "center"),
            ],
            [
                [
                    check["metric"],
                    check["operator"],
                    check["threshold"],
                    check["actual"],
                    check["passed"],
                ]
                for check in checks
            ],
        )
    return passed


_MLFLOW_OUTPUT_COMMANDS = {
    ("traces", "search"),
    ("traces", "evaluate"),
    ("scorers", "list"),
    ("datasets", "list"),
}


def _run_mlflow_cli(context: EvalContext, command: list[str], arguments: tuple[str, ...]) -> None:
    forwarded = arguments
    has_output = any(arg == "--output" or arg.startswith("--output=") for arg in arguments)
    if (
        tuple(command) in _MLFLOW_OUTPUT_COMMANDS
        and context.output == "json"
        and not has_output
        and "--help" not in arguments
    ):
        forwarded = (*arguments, "--output", "json")
    try:
        result = subprocess.run(
            [sys.executable, "-m", "mlflow", *command, *forwarded],
            check=False,
            env=_client(context).subprocess_environment(),
        )
    except OSError as error:
        raise AgentCliError(f"Could not start the MLflow CLI: {error}") from error
    if result.returncode:
        raise click.exceptions.Exit(result.returncode)


def _mlflow_passthrough(group: click.Group, name: str, command: list[str], help_text: str) -> None:
    @group.command(
        name,
        cls=AgentBricksPassthroughCommand,
        add_help_option=False,
        context_settings={
            "allow_extra_args": True,
            "help_option_names": [],
            "ignore_unknown_options": True,
        },
        help=help_text,
    )
    @click.argument("mlflow_args", nargs=-1, type=click.UNPROCESSED)
    @click.pass_obj
    def delegated(context: EvalContext, mlflow_args: tuple[str, ...]) -> None:
        _run_mlflow_cli(context, command, mlflow_args)


@click.group(name="eval", invoke_without_command=True)
@click.option(
    "--data",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=pathlib.Path),
    default=None,
    help="JSONL file with one `inputs` / optional `expectations` record per line.",
)
@click.option(
    "--predict", "predict_ref", default=None, help="Project predictor as `module:callable`."
)
@click.option(
    "--scorer",
    "scorer_refs",
    multiple=True,
    help="Python scorer as `module:callable` or an MLflow built-in scorer. Repeat for multiple scorers.",
)
@click.option(
    "--experiment",
    "--experiment-name",
    "experiment_name",
    default=None,
    help="MLflow experiment name for this evaluation run.",
)
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.option(
    "--source",
    type=click.Path(exists=True, file_okay=False, path_type=pathlib.Path),
    default=pathlib.Path("."),
    show_default=True,
    help="Project directory used to import the predictor and scorers.",
)
@click.option(
    "--limit", type=click.IntRange(min=1), default=None, help="Evaluate only the first N records."
)
@click.option(
    "--results-csv",
    type=click.Path(dir_okay=False, path_type=pathlib.Path),
    default=None,
    help="Write per-record results to a new private CSV; existing files are not overwritten.",
)
@click.option(
    "--threshold",
    "threshold_values",
    multiple=True,
    help="Quality gate such as `accuracy>=0.9` or `latency<=500`; repeat for multiple metrics.",
)
@click.pass_context
def evaluation(
    ctx: click.Context,
    data: pathlib.Path | None,
    predict_ref: str | None,
    scorer_refs: tuple[str, ...],
    experiment_name: str | None,
    tracking_uri: str | None,
    source: pathlib.Path,
    limit: int | None,
    results_csv: pathlib.Path | None,
    threshold_values: tuple[str, ...],
) -> None:
    """Evaluate an agent against a dataset, or score saved traces without rerunning it.

    With no subcommand, pass the dataset, predictor, and scorers directly:

    \b
      agentbricks eval --data eval.jsonl --predict agent.eval:predict --scorer agent.eval:matches

    Run from the project's Python environment so agent dependencies are available. Evaluation writes
    an MLflow run. The predictor or judge scorers may call hosted models and incur cost.
    """
    root = ctx.obj
    context = EvalContext(
        profile=root.profile,
        output=root.output,
        source=source,
        tracking_uri=tracking_uri,
    )
    ctx.obj = context
    if ctx.invoked_subcommand is not None:
        return
    if data is None or predict_ref is None or not scorer_refs:
        raise AgentCliError(
            "Dataset evaluation requires --data, --predict, and at least one --scorer.",
            hint="Run `agentbricks eval --help` for the required options.",
        )

    threshold_specs = parse_thresholds(threshold_values)
    if results_csv is not None:
        validate_results_path(results_csv)
    service = _service(context)
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        result, record_count = service.evaluate_dataset(
            data,
            predict_ref,
            scorer_refs,
            limit=limit,
            experiment_name=experiment_name,
        )
    checks = check_thresholds(threshold_specs, _result_metrics(result))
    if results_csv is not None:
        write_results_csv(result, results_csv)
    if not _render_evaluation(
        context,
        result,
        record_count=record_count,
        threshold_checks=checks,
        results_csv=results_csv,
    ):
        raise click.exceptions.Exit(1)


@evaluation.command("demo")
@click.option(
    "--tracking-uri",
    default=None,
    help="Override the local SQLite tracking store used by the demo.",
)
@click.option(
    "--experiment",
    "experiment_name",
    default=_DEMO_EXPERIMENT,
    show_default=True,
    help="MLflow experiment name for demo results.",
)
@click.pass_obj
def demo(context: EvalContext, tracking_uri: str | None, experiment_name: str) -> None:
    """Run a deterministic, model-free sample evaluation using local SQLite by default."""
    context = dataclasses.replace(
        context,
        tracking_uri=tracking_uri or context.tracking_uri or _demo_tracking_uri(),
    )
    client = _client(context)
    scorer = client.module.genai.scorers.scorer
    scorers = [
        scorer(name="order_status_matches")(_demo_order_status_matches),
        scorer(name="delivery_date_matches")(_demo_delivery_date_matches),
    ]
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        result, record_count = _service(context).evaluate_records(
            _DEMO_RECORDS,
            _demo_predict,
            scorers,
            experiment_name=experiment_name,
        )
    _render_evaluation(
        context,
        result,
        record_count=record_count,
        tracking_uri=context.tracking_uri,
    )


@evaluation.command("validate")
@click.option(
    "--data",
    required=True,
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=pathlib.Path),
    help="JSONL file with one `inputs` / optional `expectations` record per line.",
)
@click.option(
    "--limit", type=click.IntRange(min=1), default=None, help="Validate only the first N records."
)
@click.pass_obj
def validate(context: EvalContext, data: pathlib.Path, limit: int | None) -> None:
    """Validate JSONL shape without importing project code or contacting MLflow."""
    records = load_eval_records(data, limit=limit)
    payload = {"valid": True, "record_count": len(records), "data": str(data)}
    if context.output == "json":
        render.emit_json(payload)
    else:
        render.success(
            "Evaluation dataset is valid", fields={"Records": len(records), "Data": data}
        )


@evaluation.group()
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.option(
    "--warehouse",
    "warehouse_id",
    default=None,
    help="SQL warehouse id for reads from Unity Catalog-backed trace experiments.",
)
@click.pass_context
def traces(ctx: click.Context, tracking_uri: str | None, warehouse_id: str | None) -> None:
    """Search, inspect, and score saved MLflow traces."""
    ctx.obj = _context(ctx.obj, tracking_uri=tracking_uri, warehouse_id=warehouse_id)


@traces.command("evaluate-local")
@click.option("--experiment-id", required=True, help="Experiment containing the saved traces.")
@click.option(
    "--trace-id", "trace_ids", multiple=True, help="Trace ID to score; repeat for multiple traces."
)
@click.option("--run-id", default=None, help="Score traces associated with this MLflow run.")
@click.option("--max-results", type=click.IntRange(min=1), default=100, show_default=True)
@click.option(
    "--scorer",
    "scorer_refs",
    multiple=True,
    required=True,
    help="Local scorer as `module:callable`.",
)
@click.pass_obj
def evaluate_local_traces(
    context: EvalContext,
    experiment_id: str,
    trace_ids: tuple[str, ...],
    run_id: str | None,
    max_results: int,
    scorer_refs: tuple[str, ...],
) -> None:
    """Score existing traces with local code without rerunning the predictor."""
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        result, selected = _service(context).evaluate_traces(
            experiment_id,
            scorer_refs,
            trace_ids=trace_ids,
            run_id=run_id,
            max_results=max_results,
        )
    failed = not _render_evaluation(
        context,
        result,
        record_count=len(selected),
        trace_ids=[trace.info.trace_id for trace in selected],
    )
    if failed:
        raise click.exceptions.Exit(1)


for _name, _command, _description in (
    ("search", ["traces", "search"], "Search traces using the installed MLflow CLI options."),
    ("get", ["traces", "get"], "Get a trace using the installed MLflow CLI options."),
    (
        "evaluate",
        ["traces", "evaluate"],
        "Evaluate traces using MLflow's installed scorer options.",
    ),
    ("log-feedback", ["traces", "log-feedback"], "Log feedback using MLflow's installed options."),
    (
        "log-expectation",
        ["traces", "log-expectation"],
        "Log expectations using MLflow's installed options.",
    ),
):
    _mlflow_passthrough(traces, _name, _command, _description)


@evaluation.group()
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.pass_context
def scorers(ctx: click.Context, tracking_uri: str | None) -> None:
    """Discover and register MLflow scorers."""
    ctx.obj = _context(ctx.obj, tracking_uri=tracking_uri)


_mlflow_passthrough(
    scorers, "list", ["scorers", "list"], "List registered or built-in MLflow scorers."
)
_mlflow_passthrough(
    scorers,
    "register-llm-judge",
    ["scorers", "register-llm-judge"],
    "Register an MLflow LLM judge scorer.",
)


@evaluation.group()
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.option(
    "--warehouse",
    "warehouse_id",
    default=None,
    help="SQL warehouse id for reads from Unity Catalog-backed trace experiments.",
)
@click.pass_context
def datasets(ctx: click.Context, tracking_uri: str | None, warehouse_id: str | None) -> None:
    """List and curate MLflow evaluation datasets."""
    ctx.obj = _context(ctx.obj, tracking_uri=tracking_uri, warehouse_id=warehouse_id)


_mlflow_passthrough(
    datasets, "list", ["datasets", "list"], "List evaluation datasets using MLflow options."
)


def _selected_traces(
    client: MLflowEvalClient,
    experiment_id: str,
    trace_ids: tuple[str, ...],
    run_id: str | None,
    max_results: int,
) -> list[Any]:
    if bool(trace_ids) == bool(run_id):
        raise AgentCliError("Choose either --trace-id or --run-id.")
    if run_id:
        selected = client.search_traces(experiment_id, run_id=run_id, max_results=max_results)
    else:
        selected = [
            client.get_trace(trace_id, experiment_id=experiment_id)
            for trace_id in dict.fromkeys(trace_ids)
        ]
    if not selected:
        raise AgentCliError("No traces matched the selection.")
    return selected


@datasets.command("create-from-traces")
@click.option("--name", required=True, help="Name for the new evaluation dataset.")
@click.option("--experiment-id", required=True, help="Experiment containing the source traces.")
@click.option(
    "--trace-id", "trace_ids", multiple=True, help="Trace ID to add; repeat for multiple traces."
)
@click.option("--run-id", default=None, help="Add traces associated with this MLflow run.")
@click.option("--max-results", type=click.IntRange(min=1), default=100, show_default=True)
@click.pass_obj
def create_dataset_from_traces(
    context: EvalContext,
    name: str,
    experiment_id: str,
    trace_ids: tuple[str, ...],
    run_id: str | None,
    max_results: int,
) -> None:
    """Create a dataset from selected traces, preserving their recorded data."""
    client = _client(context)
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        selected = _selected_traces(client, experiment_id, trace_ids, run_id, max_results)
        dataset = client.create_dataset_from_traces(name, experiment_id, selected)
    payload = {"dataset_name": getattr(dataset, "name", name), "trace_count": len(selected)}
    if context.output == "json":
        render.emit_json(payload)
    else:
        render.success(
            "Evaluation dataset created",
            fields={"Name": payload["dataset_name"], "Records": payload["trace_count"]},
        )


@datasets.command("export-traces")
@click.option("--experiment-id", required=True, help="Experiment containing the source traces.")
@click.option(
    "--trace-id",
    "trace_ids",
    multiple=True,
    required=True,
    help="Trace ID to export; repeat as needed.",
)
@click.option(
    "--output-file",
    required=True,
    type=click.Path(dir_okay=False, path_type=pathlib.Path),
    help="New private JSONL file. Existing files are not overwritten.",
)
@click.pass_obj
def export_traces(
    context: EvalContext, experiment_id: str, trace_ids: tuple[str, ...], output_file: pathlib.Path
) -> None:
    """Export selected trace inputs to JSONL for manual expectation curation."""
    if output_file.exists() or output_file.is_symlink():
        raise AgentCliError(f"Output file already exists: {output_file}")
    client = _client(context)
    records: list[dict[str, Any]] = []
    for trace_id in dict.fromkeys(trace_ids):
        trace = client.get_trace(trace_id, experiment_id=experiment_id)
        request = trace.data.request
        if isinstance(request, str):
            try:
                request = json.loads(request)
            except json.JSONDecodeError as error:
                raise AgentCliError(f"Trace {trace_id} does not contain a JSON request.") from error
        if not isinstance(request, dict):
            raise AgentCliError(f"Trace {trace_id} does not contain a JSON object request.")
        records.append({"inputs": request})
    if not records:
        raise AgentCliError("Provide at least one trace ID.")
    manifest = output_file.with_suffix(output_file.suffix + ".trace-ids.json")
    if manifest.exists() or manifest.is_symlink():
        raise AgentCliError(f"Trace manifest already exists: {manifest}")
    validate_results_path(output_file)
    validate_results_path(manifest)
    try:
        _write_private_text(
            output_file, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records)
        )
        _write_private_text(
            manifest,
            json.dumps(
                {"dataset_file": str(output_file), "trace_ids": list(dict.fromkeys(trace_ids))},
                indent=2,
            )
            + "\n",
        )
    except OSError as error:
        output_file.unlink(missing_ok=True)
        manifest.unlink(missing_ok=True)
        raise AgentCliError(f"Could not export trace inputs: {error}") from error
    payload = {
        "record_count": len(records),
        "dataset_file": str(output_file),
        "trace_manifest": str(manifest),
        "expectations_added": False,
    }
    if context.output == "json":
        render.emit_json(payload)
    else:
        render.success("Trace inputs exported for curation", fields=payload)


def _write_private_text(path: pathlib.Path, content: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        output.write(content)


@evaluation.command("compare")
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.option("--baseline-run-id", required=True, help="Baseline MLflow run ID.")
@click.option("--candidate-run-id", required=True, help="Candidate MLflow run ID.")
@click.option("--metric", required=True, help="Metric to compare.")
@click.option(
    "--direction",
    type=click.Choice(["higher", "lower"]),
    required=True,
    help="Whether higher or lower is better.",
)
@click.option(
    "--max-regression",
    type=float,
    default=0.0,
    show_default=True,
    help="Largest allowed regression.",
)
@click.pass_obj
def compare(
    context: EvalContext,
    tracking_uri: str | None,
    baseline_run_id: str,
    candidate_run_id: str,
    metric: str,
    direction: str,
    max_regression: float,
) -> None:
    """Compare one metric across MLflow runs and fail when regression exceeds the gate."""
    if max_regression < 0:
        raise AgentCliError("--max-regression must be zero or greater.")
    client = MLflowEvalClient(context.profile, tracking_uri=tracking_uri or context.tracking_uri)
    baseline_metrics = client.get_run_metrics(baseline_run_id)
    candidate_metrics = client.get_run_metrics(candidate_run_id)
    if metric not in baseline_metrics or metric not in candidate_metrics:
        raise AgentCliError(f"Metric {metric!r} must exist in both runs.")
    baseline = float(baseline_metrics[metric])
    candidate = float(candidate_metrics[metric])
    delta = candidate - baseline
    passed = delta >= -max_regression if direction == "higher" else delta <= max_regression
    payload = {
        "metric": metric,
        "direction": direction,
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "max_regression": max_regression,
        "passed": passed,
    }
    if context.output == "json":
        render.emit_json(payload)
    else:
        render.resource_table(
            "Evaluation run comparison",
            [("Metric", "left"), ("Baseline", "right"), ("Candidate", "right"), ("Delta", "right")],
            [[metric, baseline, candidate, delta]],
        )
        if passed:
            render.success(
                "Comparison passed",
                fields={"Direction": direction, "Max regression": max_regression},
            )
        else:
            render.detail(
                "Evaluation runs", "Regression threshold exceeded", payload, status="FAILED"
            )
    if not passed:
        raise click.exceptions.Exit(1)
