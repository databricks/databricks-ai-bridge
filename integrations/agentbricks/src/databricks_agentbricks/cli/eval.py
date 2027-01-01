"""`agentbricks eval` dataset and saved-trace evaluation commands."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import io
import json
import os
import pathlib
import re
import sys
from typing import Any

import click
from rich.text import Text

from databricks_agentbricks.clients import sdk_session_cache
from databricks_agentbricks.clients.mlflow_eval_client import MLflowEvalClient
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.presentation import render
from databricks_agentbricks.presentation.group import (
    AgentBricksCommand,
    AgentBricksPassthroughCommand,
)
from databricks_agentbricks.services.eval_service import (
    ERROR_COUNT_SUFFIX,
    EvalService,
    check_thresholds,
    load_eval_records,
    parse_thresholds,
    scorer_error_counts,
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


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def _announce(context: EvalContext, message: str) -> None:
    """Say what a slow command is doing before it first contacts MLflow, on stderr for JSON."""
    console = render.stderr_console() if context.output == "json" else render.console()
    console.print(Text(f"{message}...", style=render.SECONDARY), soft_wrap=True)


def _result_metrics(result: Any) -> dict[str, Any]:
    return dict(getattr(result, "metrics", {}) or {})


def _log_scorer_error_counts(context: EvalContext, result: Any) -> None:
    """Save `<scorer>/error_count` on the run for `compare`, which only sees run metrics."""
    run_id = getattr(result, "run_id", None)
    counts = scorer_error_counts(result)
    if run_id and counts:
        _client(context).log_run_metrics(
            run_id, {f"{name}{ERROR_COUNT_SUFFIX}": count for name, count in counts.items()}
        )


def _render_evaluation(
    context: EvalContext,
    result: Any,
    *,
    record_count: int,
    experiment_id: str | None = None,
    trace_ids: list[str] | None = None,
    threshold_checks: list[dict[str, Any]] | None = None,
    results_csv: pathlib.Path | None = None,
    added_to_existing_run: bool | None = None,
) -> bool:
    metrics = _result_metrics(result)
    checks = threshold_checks or []
    passed = all(check["passed"] for check in checks)
    payload: dict[str, Any] = {
        "run_id": getattr(result, "run_id", None),
        "experiment_id": experiment_id,
        "record_count": record_count,
        "metrics": metrics,
        "passed": passed,
    }
    if trace_ids is not None:
        payload.update(
            {"mode": "existing_traces", "trace_ids": trace_ids, "prediction_rerun": False}
        )
    if added_to_existing_run is not None:
        payload["added_to_existing_run"] = added_to_existing_run
    run_id = payload["run_id"]
    ui = _client(context).ui if run_id and experiment_id else None
    mlflow_url = (
        ui.evaluation_run(experiment_id, run_id) if ui and run_id and experiment_id else None
    )
    if mlflow_url:
        payload["mlflow_url"] = mlflow_url
    if checks:
        payload["threshold_checks"] = checks
    if results_csv is not None:
        payload["results_csv"] = str(results_csv)

    if context.output == "json":
        render.emit_json(payload)
        return passed

    if metrics:
        render.resource_table(
            "Evaluation metrics",
            [("Metric", "left"), ("Score", "right")],
            [[name, value] for name, value in sorted(metrics.items())],
        )
    # Follow-up commands (traces, datasets) take the experiment ID, not its name.
    fields: dict[str, Any] = {
        "Run ID": payload["run_id"] or "-",
        "Experiment ID": experiment_id or "-",
        "Records": record_count,
    }
    if trace_ids is not None:
        fields["Traces"] = len(trace_ids)
    if added_to_existing_run is not None:
        fields["Scores added to"] = "this existing run" if added_to_existing_run else "a new run"
    if results_csv is not None:
        fields["Results CSV"] = results_csv
    if passed:
        render.success("Evaluation complete", fields=fields)
    else:
        render.detail("Agent Evaluation", "Quality gate failed", fields, status="FAILED")
    render.link_line("View in MLflow", mlflow_url, style=render.MLFLOW_LINK)
    if checks:
        columns: list[tuple[str, Any]] = [
            ("Metric", "left"),
            ("Operator", "center"),
            ("Threshold", "right"),
            ("Actual", "right"),
            ("Passed", "center"),
        ]
        rows = [
            [
                check["metric"],
                check["operator"],
                check["threshold"],
                check["actual"],
                check["passed"],
            ]
            for check in checks
        ]
        footer = None
        if any(check.get("scorer_errors") for check in checks):
            columns.append(("Scorer errors", "right"))
            for row, check in zip(rows, checks, strict=True):
                row.append(check.get("scorer_errors", 0))
            footer = (
                "A gate fails when its scorer errored on any record, because the metric leaves "
                "those records out. See `<scorer>/error_message` in --results-csv or the MLflow run."
            )
        render.resource_table("Quality gates", columns, rows, footer=footer)
    return passed


_MLFLOW_OUTPUT_COMMANDS = {
    ("traces", "search"),
    ("scorers", "list"),
    ("datasets", "list"),
}


def _run_mlflow_cli(
    context: EvalContext,
    command: list[str],
    arguments: tuple[str, ...],
    *,
    capture: io.StringIO | None = None,
) -> None:
    """Run an MLflow CLI command in this process, as `agentbricks eval <group> <command>`.

    In-process, MLflow reuses this process's imports and Databricks sign-in. A separate `python -c`
    process cost about 3 s more per command: a second interpreter, a second import of MLflow and
    the SDK, and fresh sign-ins.
    """
    forwarded = arguments
    has_output = any(arg == "--output" or arg.startswith("--output=") for arg in arguments)
    if (
        tuple(command) in _MLFLOW_OUTPUT_COMMANDS
        and context.output == "json"
        and not has_output
        and "--help" not in arguments
    ):
        forwarded = (*arguments, "--output", "json")
    client = _client(context)
    environment = client.mlflow_cli_environment()
    saved = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    try:
        group = _mlflow_cli_group(command[0])
        from mlflow.exceptions import MlflowException

        sdk_session_cache.install()
        output = (
            contextlib.redirect_stdout(capture) if capture is not None else contextlib.nullcontext()
        )
        try:
            with output:
                result = group.main(
                    args=[command[1], *forwarded],
                    prog_name=f"{_MLFLOW_PROG_NAME} {command[0]}",
                    standalone_mode=False,
                )
        except MlflowException as error:
            raise _mlflow_failure_error(
                command, {"message": error.message, "error_code": error.error_code}
            ) from error
        except click.exceptions.Abort as error:
            raise click.exceptions.Exit(1) from error
        except click.exceptions.ClickException as error:
            # MLflow's usage errors render like agentbricks' own, naming the agentbricks command.
            error.show()
            raise click.exceptions.Exit(error.exit_code) from error
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    if isinstance(result, int) and result:
        raise click.exceptions.Exit(result)


def _mlflow_failure_error(command: list[str], failure: dict[str, Any]) -> AgentCliError:
    """Turn an MLflow API error into a one-line Agent Bricks error with a next step."""
    message = str(failure.get("message") or "MLflow request failed.")
    error_code = str(failure.get("error_code") or "")
    # Databricks prefixes the message with its code; the SQLite and file stores do not.
    message = message.removeprefix(f"{error_code}: ")
    hint = None
    # The trace store reports a missing trace as NOT_FOUND, the tracking store as RESOURCE_DOES_NOT_EXIST.
    if error_code in {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"}:
        if message.startswith("Run "):
            hint = (
                "Pass the run's ID, the 32-character `Run ID` that `agentbricks eval` prints, not "
                "its name."
            )
        elif message.startswith("Trace "):
            hint = "Copy the trace ID from `agentbricks eval traces search`."
        else:
            hint = "Check the ID. `agentbricks eval` prints the Run ID and Experiment ID it used."
    elif error_code == "PERMISSION_DENIED":
        hint = "Check that the selected profile can read and write this experiment."
    return AgentCliError(f"`agentbricks eval {' '.join(command)}` failed: {message}", hint=hint)


# Every delegated group (`traces`, `scorers`, `datasets`) has the same name under `agentbricks eval` as
# in MLflow, so this prog name makes MLflow's own usage errors name the command the user ran instead
# of `python -m mlflow`.
_MLFLOW_PROG_NAME = "agentbricks eval"
_HELP_TOKENS = ("-h", "--help")


@dataclasses.dataclass(frozen=True)
class _MLflowPassthrough:
    """An MLflow command exposed under `agentbricks eval`, with help written for agentbricks.

    MLflow's docstrings name `mlflow` commands and use Sphinx markup that Click rewraps, so help shows
    this description and the Agent Bricks examples while the option list still comes from the
    installed MLflow command.
    """

    name: str
    command: tuple[str, str]
    short_help: str
    help: str
    # Replacement help keyed by parameter name, for MLflow help that mis-renders or is missing.
    option_help: dict[str, str] = dataclasses.field(default_factory=dict)
    # Still forwarded but left out of help, such as deprecated options that agentbricks replaces.
    hidden_options: frozenset[str] = frozenset()


_ANNOTATED_TRACE_HELP = {"trace_id": "Trace to annotate."}

_PASSTHROUGHS: tuple[_MLflowPassthrough, ...] = (
    _MLflowPassthrough(
        "search",
        ("traces", "search"),
        "Search saved traces in an experiment.",
        "Search saved traces in an experiment by run, model, or filter expression.",
        option_help={
            "filter_string": (
                "Filter expression, for example \"run_id = 'abc' AND status = 'OK'\". Fields: "
                "run_id, status, timestamp_ms, execution_time_ms, name, metadata.<key>, and "
                "tags.<key>. Wrap keys that contain dots in backticks."
            ),
        },
        # Deprecated in MLflow; `agentbricks eval traces --warehouse` sets the same warehouse.
        hidden_options=frozenset({"sql_warehouse_id"}),
    ),
    _MLflowPassthrough(
        "get",
        ("traces", "get"),
        "Show one saved trace as JSON.",
        "Print one saved trace as JSON. Use `--extract-fields` to keep only selected fields.",
        option_help={
            "trace_id": "Trace to show.",
            "extract_fields": (
                "Comma-separated dot paths to keep; `*` matches every list item. "
                "`info.assessments` keeps every judge score, feedback, and expectation with its "
                "source and rationale. Narrower paths: `info.assessments.*.assessment_name`, "
                "`info.assessments.*.feedback.value`, and `info.assessments.*.expectation.value`. "
                "List and object expectations, such as `expected_facts`, have "
                "`expectation.serialized_value.value` instead of `expectation.value`. Also "
                "`info.request_preview`, `info.response_preview`, and `data.spans.*.name`. An "
                "unknown path lists the available ones; add `--verbose` to list all of them."
            ),
        },
    ),
    _MLflowPassthrough(
        "log-feedback",
        ("traces", "log-feedback"),
        "Attach feedback to a saved trace.",
        "Attach feedback, such as a score or label with a rationale, to a saved trace or one of "
        "its spans.",
        option_help=_ANNOTATED_TRACE_HELP,
    ),
    _MLflowPassthrough(
        "log-expectation",
        ("traces", "log-expectation"),
        "Attach a ground-truth label to a saved trace.",
        "Attach an expectation, a ground-truth label, to a saved trace or one of its spans.",
        option_help=_ANNOTATED_TRACE_HELP,
    ),
    _MLflowPassthrough(
        "list",
        ("scorers", "list"),
        "List registered or built-in scorers.",
        "List the scorers registered in an experiment, or every built-in scorer with `--builtin`. "
        "Pass a built-in scorer name to `agentbricks eval --scorer`.",
    ),
    _MLflowPassthrough(
        "register-llm-judge",
        ("scorers", "register-llm-judge"),
        "Register an LLM judge in an experiment.",
        "Register a named LLM judge, written as plain-language instructions, in an experiment. "
        "Registering an existing name adds a new version. Use it by name with "
        "`agentbricks eval --scorer <name>` or `agentbricks eval traces score --scorer <name>`.\n\n"
        "The judge model is saved at registration. Without `--model`, MLflow picks its default "
        "judge model for the tracking URI. A judge calls a hosted model when it scores and may "
        "incur cost.",
        option_help={
            "instructions": (
                "Grading instructions. Must reference at least one of `{{ inputs }}`, "
                "`{{ outputs }}`, `{{ expectations }}`, or `{{ trace }}`."
            ),
            "model": (
                "Judge model URI, for example `databricks` or `openai:/gpt-4`. Defaults to "
                "MLflow's default judge model."
            ),
            "extra_headers": (
                "JSON object of HTTP headers to send to the model provider, for example "
                '\'{"X-API-Key": "<key>"}\'. Not saved with the judge.'
            ),
        },
    ),
    _MLflowPassthrough(
        "list",
        ("datasets", "list"),
        "List evaluation datasets in an experiment.",
        "List the evaluation datasets associated with an experiment.",
    ),
)


_MLFLOW_CLI_GROUPS = {
    "traces": "mlflow.cli.traces",
    "scorers": "mlflow.cli.scorers",
    "datasets": "mlflow.cli.datasets",
}


def _import_mlflow_cli_module(name: str) -> Any:
    """Import one `mlflow.cli` submodule without running `mlflow/cli/__init__.py`.

    That `__init__` builds MLflow's whole CLI, importing its tracking server and assistant (about
    1 s), while `traces`, `scorers` and `datasets` need only MLflow's client APIs. A later
    `import mlflow.cli` still works: it finds this module in `sys.modules`.
    """
    import importlib
    import importlib.util

    if name in sys.modules:
        return sys.modules[name]
    if "mlflow.cli" in sys.modules:
        return importlib.import_module(name)
    import mlflow

    path = pathlib.Path(mlflow.__file__).parent / "cli" / f"{name.rsplit('.', 1)[1]}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        return importlib.import_module(name)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def _mlflow_cli_group(name: str) -> click.Group:
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    module_name = _MLFLOW_CLI_GROUPS.get(name)
    group = None
    try:
        if module_name is not None:
            group = getattr(_import_mlflow_cli_module(module_name), "commands", None)
        if not isinstance(group, click.Group) or group.name != name:
            from mlflow.cli import cli

            group = cli.commands.get(name)
    except ImportError as error:
        raise AgentCliError(
            "The MLflow CLI is not installed.",
            hint="Install `databricks-agentbricks[eval]` or run in the agent project's environment.",
        ) from error
    if not isinstance(group, click.Group):
        raise AgentCliError(
            f"The installed MLflow does not provide `{_MLFLOW_PROG_NAME} {name}`.",
            hint="Upgrade MLflow, or install `databricks-agentbricks[eval]`.",
        )
    return group


def _installed_mlflow_command(command: tuple[str, str]) -> click.Command:
    delegate = _mlflow_cli_group(command[0]).commands.get(command[1])
    if delegate is None:
        raise AgentCliError(
            f"The installed MLflow does not provide `{_MLFLOW_PROG_NAME} {' '.join(command)}`.",
            hint="Upgrade MLflow, or install `databricks-agentbricks[eval]`.",
        )
    return delegate


def _agentbricks_option_help(text: str | None) -> str | None:
    """Drop MLflow's reST literals and `mlflow` command names from option help."""
    if not text:
        return text
    text = text.replace("``", "`")
    return re.sub(r"\bmlflow (traces|scorers|datasets)\b", rf"{_MLFLOW_PROG_NAME} \1", text)


def _group_options_note(ctx: click.Context) -> str:
    note = "Options come from the installed MLflow version."
    group = ctx.parent
    if group is None:
        return note
    options = [
        option
        for param in group.command.params
        if isinstance(param, click.Option) and param.expose_value
        for option in param.opts
        if option.startswith("--")
    ]
    if not options:
        return note
    spelled = " or ".join(f"`{option}`" for option in options)
    return f"{note} Pass {spelled} on `{group.command_path}`, before `{ctx.info_name}`."


def _help_view(
    ctx: click.Context, spec: _MLflowPassthrough, delegate: click.Command
) -> click.Command:
    """A parse-only twin of `delegate` that renders agentbricks help and usage errors."""
    params = []
    for param in delegate.params:
        param = copy.copy(param)
        if isinstance(param, click.Option):
            param.help = _agentbricks_option_help(
                spec.option_help.get(param.name or "", param.help)
            )
            param.hidden = param.hidden or param.name in spec.hidden_options
        params.append(param)
    view = AgentBricksCommand(
        ctx.info_name,
        params=params,
        help=f"{spec.help}\n\n{_group_options_note(ctx)}",
        epilog=ctx.command.epilog,
        context_settings={"help_option_names": list(_HELP_TOKENS)},
    )
    view.context_class = ctx.command.context_class
    return view


def _requests_help(arguments: tuple[str, ...]) -> bool:
    for argument in arguments:
        if argument == "--":
            return False
        if argument in _HELP_TOKENS:
            return True
    return False


def _mlflow_passthrough(group: click.Group, spec: _MLflowPassthrough) -> None:
    @group.command(
        spec.name,
        cls=AgentBricksPassthroughCommand,
        add_help_option=False,
        context_settings={
            "allow_extra_args": True,
            "help_option_names": [],
            "ignore_unknown_options": True,
        },
        help=spec.help,
        short_help=spec.short_help,
    )
    @click.argument("mlflow_args", nargs=-1, type=click.UNPROCESSED)
    @click.pass_context
    def delegated(ctx: click.Context, mlflow_args: tuple[str, ...]) -> None:
        if _requests_help(mlflow_args):
            # Parsing with the twin prints its help and exits. When `--help` is an option's value
            # instead, parsing reports a usage error under the agentbricks command or succeeds and
            # the call is forwarded unchanged.
            view = _help_view(ctx, spec, _installed_mlflow_command(spec.command))
            view.make_context(ctx.info_name, list(mlflow_args), parent=ctx.parent)
        if spec.command not in _FINISHED_COMMANDS:
            _run_mlflow_cli(ctx.obj, list(spec.command), mlflow_args)
            return
        captured = io.StringIO()
        try:
            _run_mlflow_cli(ctx.obj, list(spec.command), mlflow_args, capture=captured)
        except BaseException:
            sys.stdout.write(captured.getvalue())
            raise
        _finish_mlflow_command(ctx.obj, spec.command, mlflow_args, captured.getvalue())


# MLflow commands whose output Agent Bricks finishes: JSON for `-o json`, and MLflow UI links.
_FINISHED_COMMANDS = {
    ("traces", "search"),
    ("traces", "get"),
    ("traces", "log-feedback"),
    ("traces", "log-expectation"),
    ("scorers", "register-llm-judge"),
}


def _mlflow_command_params(command: tuple[str, str], arguments: tuple[str, ...]) -> dict[str, Any]:
    """The option values MLflow parsed from `arguments`, by parameter name."""
    try:
        delegate = _installed_mlflow_command(command)
        parsed = delegate.make_context(command[1], list(arguments), resilient_parsing=True)
    except (AgentCliError, click.exceptions.ClickException, click.exceptions.Exit):
        return {}
    return dict(parsed.params)


def _trace_url(client: MLflowEvalClient, trace_id: str | None) -> str | None:
    """The trace opened in its experiment's traces table, or `None` off Databricks."""
    ui = client.ui
    if ui is None or not trace_id:
        return None
    try:
        experiment_id = client.get_trace_experiment_id(trace_id)
    except Exception:  # The command already succeeded; a missing link must not fail it.
        return None
    return ui.traces(experiment_id, trace_id) if experiment_id else None


def _finish_mlflow_command(
    context: EvalContext, command: tuple[str, str], arguments: tuple[str, ...], text: str
) -> None:
    """Print an MLflow command's output with links, or as JSON for `-o json`."""
    params = _mlflow_command_params(command, arguments)
    client = _client(context)
    as_json = context.output == "json"
    if command == ("scorers", "register-llm-judge"):
        if as_json:
            render.emit_json(
                {
                    "name": params.get("name"),
                    "experiment_id": params.get("experiment_id")
                    or os.environ.get("MLFLOW_EXPERIMENT_ID"),
                    "registered": True,
                    "message": text.strip(),
                }
            )
        else:
            sys.stdout.write(text)
        return
    if command == ("traces", "search"):
        experiment_id = params.get("experiment_id") or os.environ.get("MLFLOW_EXPERIMENT_ID")
        url = client.ui.traces(str(experiment_id)) if client.ui and experiment_id else None
        label = "View traces in MLflow"
    else:
        url = _trace_url(client, params.get("trace_id"))
        label = "View trace in MLflow"
    if command in {("traces", "log-feedback"), ("traces", "log-expectation")} and as_json:
        match = re.search(r"Assessment ID: (\S+)", text)
        payload: dict[str, Any] = {
            "trace_id": params.get("trace_id"),
            "name": params.get("name"),
            "kind": "feedback" if command[1] == "log-feedback" else "expectation",
            "assessment_id": match.group(1) if match else None,
        }
        if match is None:
            payload["message"] = text.strip()
        if url:
            payload["mlflow_url"] = url
        render.emit_json(payload)
        return
    if as_json:
        try:
            data = json.loads(text)
        except ValueError:
            sys.stdout.write(text)
            return
        if isinstance(data, dict) and url:
            data["mlflow_url"] = url
        render.emit_json(data)
        return
    sys.stdout.write(text)
    sys.stdout.flush()
    # `traces get` prints JSON even as text, so keep its stdout parseable.
    stream = render.stderr_console() if command == ("traces", "get") else None
    render.link_line(label, url, con=stream, style=render.MLFLOW_LINK)


def _register_passthroughs(group: click.Group) -> None:
    for spec in _PASSTHROUGHS:
        if spec.command[0] == group.name:
            _mlflow_passthrough(group, spec)


_DATASET_FORMAT = """\
Dataset format: a JSONL file with one JSON object per line.

\b
  inputs         Required object. Its keys are passed to --predict as keyword arguments.
  expectations   Optional object of ground truth for scorers. Built-in judges such as
                 `correctness` read `expected_response` or `expected_facts`; Python
                 scorers receive the whole object as `expectations`.

\b
  {"inputs": {"question": "What is the capital of France?"}, "expectations": {"expected_facts": ["Paris"]}}
  {"inputs": {"question": "Is 7 prime?"}, "expectations": {"expected_response": "Yes, 7 is prime."}}

For these records, the predictor is `def predict(question: str) -> str`."""

_EVAL_HELP = f"""Evaluate an agent against a dataset, or score saved traces without rerunning it.

With no subcommand, pass the dataset, predictor, and scorers directly:

\b
  agentbricks eval --data eval.jsonl --predict agent.eval:predict --scorer agent.eval:matches

Run from the project's Python environment so agent dependencies are available. Evaluation writes
an MLflow run. The predictor or judge scorers may call hosted models and incur cost.

{_DATASET_FORMAT}
"""

_DATA_OPTION_HELP = (
    'JSONL file, one record per line, such as `{"inputs": {"question": "..."}, '
    '"expectations": {"expected_facts": ["..."]}}`. See "Dataset format" above.'
)


@click.group(name="eval", invoke_without_command=True, help=_EVAL_HELP)
@click.option(
    "--data",
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=pathlib.Path),
    default=None,
    help=_DATA_OPTION_HELP,
)
@click.option(
    "--predict", "predict_ref", default=None, help="Project predictor as `module:callable`."
)
@click.option(
    "--scorer",
    "scorer_refs",
    multiple=True,
    help=(
        "Python scorer as `module:callable`, an MLflow built-in scorer, or a judge registered in "
        "the run's experiment. Repeat for multiple scorers."
    ),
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
    help=(
        "Quality gate such as `accuracy>=0.9` or `latency<=500`; repeat for multiple metrics. "
        "A gate also fails if its scorer errored on any record."
    ),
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
    records = load_eval_records(data, limit=limit)
    _announce(
        context,
        f"Evaluating {_count(len(records), 'record')} from {data} with {predict_ref} and "
        f"{_count(len(scorer_refs), 'scorer')}: {', '.join(scorer_refs)}",
    )
    service = _service(context)
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        result, record_count, experiment_id = service.evaluate_dataset(
            data,
            predict_ref,
            scorer_refs,
            limit=limit,
            experiment_name=experiment_name,
            records=records,
        )
    checks = check_thresholds(threshold_specs, _result_metrics(result), scorer_error_counts(result))
    if results_csv is not None:
        write_results_csv(result, results_csv)
    passed = _render_evaluation(
        context,
        result,
        record_count=record_count,
        experiment_id=experiment_id,
        threshold_checks=checks,
        results_csv=results_csv,
    )
    _log_scorer_error_counts(context, result)
    if not passed:
        raise click.exceptions.Exit(1)


@evaluation.command(
    "validate",
    short_help="Check dataset shape without running code.",
    help=f"Validate JSONL shape without importing project code or contacting MLflow.\n\n{_DATASET_FORMAT}",
)
@click.option(
    "--data",
    required=True,
    type=click.Path(exists=True, dir_okay=False, readable=True, path_type=pathlib.Path),
    help=_DATA_OPTION_HELP,
)
@click.option(
    "--limit", type=click.IntRange(min=1), default=None, help="Validate only the first N records."
)
@click.pass_obj
def validate(context: EvalContext, data: pathlib.Path, limit: int | None) -> None:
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


@traces.command("score", short_help="Score saved traces without rerunning the agent.")
@click.option(
    "--run-id",
    default=None,
    help="Score every trace in this run, such as the `Run ID` that `agentbricks eval` prints.",
)
@click.option(
    "--trace-id", "trace_ids", multiple=True, help="Trace to score; repeat for multiple traces."
)
@click.option(
    "--scorer",
    "scorer_refs",
    multiple=True,
    required=True,
    help=(
        "Python scorer as `module:callable`, an MLflow built-in scorer such as `correctness`, or "
        "a judge registered in the experiment. Repeat for multiple scorers."
    ),
)
@click.option(
    "--experiment-id",
    default=None,
    help="Experiment holding the traces. Defaults to the run's or the first trace's experiment.",
)
@click.option(
    "--max-results",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Most traces to read for `--run-id`.",
)
@click.pass_obj
def score_traces(
    context: EvalContext,
    run_id: str | None,
    trace_ids: tuple[str, ...],
    scorer_refs: tuple[str, ...],
    experiment_id: str | None,
    max_results: int,
) -> None:
    """Score saved traces with any scorer, without rerunning the agent.

    Scores are added to the run the traces came from: with `--run-id`, that run; with `--trace-id`,
    the traces' run when they all share one, otherwise a new run. Re-running a scorer on the same
    run replaces its metric, such as `correctness/mean`, with the new value. Judge scorers call a
    hosted model and may incur cost.
    """
    source = f"the traces in run {run_id}" if run_id else _count(len(set(trace_ids)), "trace")
    _announce(
        context,
        f"Scoring {source} with {_count(len(scorer_refs), 'scorer')}: {', '.join(scorer_refs)}",
    )
    output_context = (
        contextlib.redirect_stdout(sys.stderr)
        if context.output == "json"
        else contextlib.nullcontext()
    )
    with output_context:
        scoring = _service(context).score_traces(
            scorer_refs,
            trace_ids=trace_ids,
            run_id=run_id,
            experiment_id=experiment_id,
            max_results=max_results,
        )
    failed = not _render_evaluation(
        context,
        scoring.result,
        record_count=len(scoring.traces),
        experiment_id=scoring.experiment_id,
        trace_ids=[trace.info.trace_id for trace in scoring.traces],
        added_to_existing_run=scoring.added_to_existing_run,
    )
    _log_scorer_error_counts(context, scoring.result)
    if failed:
        raise click.exceptions.Exit(1)


_register_passthroughs(traces)


@evaluation.group()
@click.option(
    "--tracking-uri", default=None, help="MLflow tracking URI; defaults to the selected workspace."
)
@click.pass_context
def scorers(ctx: click.Context, tracking_uri: str | None) -> None:
    """Discover and register MLflow scorers."""
    ctx.obj = _context(ctx.obj, tracking_uri=tracking_uri)


_register_passthroughs(scorers)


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


_register_passthroughs(datasets)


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


@datasets.command("create-from-traces", short_help="Create a dataset from saved traces.")
@click.option(
    "--name",
    required=True,
    help=(
        "Name for the new evaluation dataset. On a Databricks workspace, a Unity Catalog table "
        "name (`catalog.schema.table`) in a schema where you can create tables."
    ),
)
@click.option("--experiment-id", required=True, help="Experiment containing the source traces.")
@click.option(
    "--trace-id", "trace_ids", multiple=True, help="Trace ID to add; repeat for multiple traces."
)
@click.option("--run-id", default=None, help="Add traces associated with this MLflow run.")
@click.option(
    "--max-results",
    type=click.IntRange(min=1),
    default=100,
    show_default=True,
    help="Most traces to read for `--run-id`.",
)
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
    if client.tracks_to_databricks and len(name.split(".")) != 3:
        # Checked before reading traces: the workspace rejects any other name only after that work.
        raise AgentCliError(
            f"Dataset name {name!r} is not a Unity Catalog table name.",
            hint=(
                "On a Databricks workspace, pass `--name catalog.schema.table` for a schema where "
                "you can create tables, or use `agentbricks eval datasets export-traces` to write a "
                "local JSONL file instead."
            ),
        )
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


@datasets.command("export-traces", short_help="Export trace inputs to JSONL for labeling.")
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


@evaluation.command("compare", short_help="Compare two runs and gate on regression.")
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
    baseline_metrics, baseline_experiment_id = client.get_run_summary(baseline_run_id)
    candidate_metrics, candidate_experiment_id = client.get_run_summary(candidate_run_id)
    links = _comparison_links(
        client,
        baseline=(baseline_experiment_id, baseline_run_id),
        candidate=(candidate_experiment_id, candidate_run_id),
    )
    if metric not in baseline_metrics or metric not in candidate_metrics:
        raise AgentCliError(f"Metric {metric!r} must exist in both runs.")
    baseline = float(baseline_metrics[metric])
    candidate = float(candidate_metrics[metric])
    delta = candidate - baseline
    within_limit = delta >= -max_regression if direction == "higher" else delta <= max_regression
    # A scorer metric leaves out the records the scorer failed on, so a run with failures can
    # look better or worse than it is. `eval` records those failures as `<scorer>/error_count`.
    error_key = f"{metric.rsplit('/', 1)[0]}{ERROR_COUNT_SUFFIX}" if "/" in metric else None
    scorer_errors: dict[str, int] = {}
    unchecked_runs = []
    if error_key is not None:
        for role, run_metrics in (("baseline", baseline_metrics), ("candidate", candidate_metrics)):
            if error_key not in run_metrics:
                unchecked_runs.append(role)
            elif run_metrics[error_key] > 0:
                scorer_errors[role] = int(run_metrics[error_key])
    passed = within_limit and not scorer_errors
    payload: dict[str, Any] = {
        "metric": metric,
        "direction": direction,
        "baseline": baseline,
        "candidate": candidate,
        "delta": delta,
        "max_regression": max_regression,
        "passed": passed,
    }
    if scorer_errors:
        payload["scorer_errors"] = scorer_errors
    warnings = [
        f"The {role} run has no {error_key} metric, so scorer errors in it could not be ruled "
        "out. Runs from `agentbricks eval` record it."
        for role in unchecked_runs
    ]
    if warnings:
        payload["warnings"] = warnings
    payload.update(links)
    if context.output == "json":
        render.emit_json(payload)
    else:
        render.resource_table(
            "Evaluation run comparison",
            [("Metric", "left"), ("Baseline", "right"), ("Candidate", "right"), ("Delta", "right")],
            [[metric, baseline, candidate, delta]],
        )
        for message in warnings:
            render.warning(message)
        if passed:
            render.success(
                "Comparison passed",
                fields={"Direction": direction, "Max regression": max_regression},
            )
        elif scorer_errors:
            failed_runs = ", ".join(
                f"{role} ({count} records)" for role, count in scorer_errors.items()
            )
            render.detail(
                "Evaluation runs",
                "Scorer errors make the comparison unreliable",
                {
                    "Metric": metric,
                    "Runs with errors": failed_runs,
                    "Next step": "Fix the scorer errors and re-run `agentbricks eval`.",
                },
                status="FAILED",
            )
        else:
            render.detail(
                "Evaluation runs",
                "Regression threshold exceeded",
                {key: value for key, value in payload.items() if key not in links},
                status="FAILED",
            )
        render.link_line("Compare in MLflow", links.get("mlflow_url"), style=render.MLFLOW_LINK)
        render.link_line(
            "Baseline in MLflow", links.get("baseline_mlflow_url"), style=render.MLFLOW_LINK
        )
        render.link_line(
            "Candidate in MLflow", links.get("candidate_mlflow_url"), style=render.MLFLOW_LINK
        )
    if not passed:
        raise click.exceptions.Exit(1)


def _comparison_links(
    client: MLflowEvalClient, *, baseline: tuple[str, str], candidate: tuple[str, str]
) -> dict[str, str]:
    """The MLflow comparison view, or each run's page when the runs are in different experiments."""
    ui = client.ui
    if ui is None:
        return {}
    if baseline[0] == candidate[0]:
        # The comparison view lists runs from the baseline's experiment only.
        return {"mlflow_url": ui.evaluation_run(*baseline, compared_with=(candidate[1],))}
    return {
        "baseline_mlflow_url": ui.evaluation_run(*baseline),
        "candidate_mlflow_url": ui.evaluation_run(*candidate),
    }
