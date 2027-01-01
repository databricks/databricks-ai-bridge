"""Tests for local dataset evaluation and saved-trace scoring."""

from __future__ import annotations

import importlib
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import click
import mlflow
import mlflow.genai.judges.utils as judge_utils
import pytest
from click.testing import CliRunner
from mlflow.genai.judges import make_judge
from mlflow.genai.scorers import Correctness, Safety

import databricks_agentbricks.cli.eval as eval_cli
import databricks_agentbricks.services.eval_service as eval_service
from databricks_agentbricks.clients.mlflow_eval_client import MLflowEvalClient
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.services.eval_service import (
    EvalService,
    load_eval_records,
    parse_thresholds,
)


class _Context:
    def __init__(self, output: str = "json") -> None:
        self.profile = None
        self.output = output


def _project(tmp_path: pathlib.Path) -> tuple[str, pathlib.Path]:
    module_name = f"eval_fixture_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module_name}.py").write_text(
        "from mlflow.genai.scorers import scorer\n"
        "\n"
        "def predict(date):\n"
        "    return {'date': date}\n"
        "\n"
        "@scorer\n"
        "def date_matches(outputs, expectations):\n"
        "    return outputs['date'] == expectations['date']\n",
        encoding="utf-8",
    )
    data = tmp_path / "eval.jsonl"
    data.write_text(
        '{"inputs":{"date":"2026-11-30"},"expectations":{"date":"2026-11-30"}}\n'
        '{"inputs":{"date":"2026-12-01"},"expectations":{"date":"2026-12-02"}}\n',
        encoding="utf-8",
    )
    return module_name, data


def _tracking_uri(tmp_path: pathlib.Path) -> str:
    return f"sqlite:///{tmp_path / 'tracking.db'}"


def test_eval_help_shows_explicit_data_predictor_and_scorer_options():
    result = CliRunner().invoke(eval_cli.evaluation, ["--help"], obj=_Context())

    assert result.exit_code == 0, result.output
    assert "--data" in result.stdout
    assert "--predict" in result.stdout
    assert "--scorer" in result.stdout
    assert "--config" not in result.stdout


def test_dataset_eval_requires_data_predictor_and_scorer():
    result = CliRunner().invoke(eval_cli.evaluation, [], obj=_Context())

    assert result.exit_code != 0
    assert "requires --data, --predict, and at least one --scorer" in result.output


def test_validate_jsonl_does_not_import_agent_or_contact_mlflow(tmp_path: pathlib.Path):
    data = tmp_path / "eval.jsonl"
    data.write_text('{"inputs":{"question":"hello"}}\n', encoding="utf-8")

    result = CliRunner().invoke(
        eval_cli.evaluation, ["validate", "--data", str(data)], obj=_Context()
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"valid": True, "record_count": 1, "data": str(data)}


def test_validate_reports_malformed_jsonl_line(tmp_path: pathlib.Path):
    data = tmp_path / "eval.jsonl"
    data.write_text('{"inputs":{}}\nnot-json\n', encoding="utf-8")

    result = CliRunner().invoke(
        eval_cli.evaluation, ["validate", "--data", str(data)], obj=_Context()
    )

    assert result.exit_code != 0
    assert "Invalid JSON on line 2" in result.output
    assert "Traceback" not in result.output


def test_load_eval_records_checks_inputs_expectations_and_limit(tmp_path: pathlib.Path):
    data = tmp_path / "eval.jsonl"
    data.write_text(
        '{"inputs":{"question":"one"}}\n{"inputs":{"question":"two"}}\n',
        encoding="utf-8",
    )
    assert len(load_eval_records(data, limit=1)) == 1

    data.write_text('{"inputs":{},"expectations":[]}\n', encoding="utf-8")
    with pytest.raises(AgentCliError, match="non-object `expectations`"):
        load_eval_records(data)


def test_dataset_eval_runs_predictor_and_code_scorer_in_local_mlflow(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    result_file = tmp_path / "results.csv"
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "local-eval-test",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "--results-csv",
            str(result_file),
            "--threshold",
            "date_matches/mean>=0.4",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["record_count"] == 2
    assert payload["metrics"]["date_matches/mean"] == pytest.approx(0.5)
    assert payload["threshold_checks"][0]["passed"] is True
    assert payload["run_id"]
    run = mlflow.MlflowClient(tracking_uri=_tracking_uri(tmp_path)).get_run(payload["run_id"])
    assert payload["experiment_id"] == run.info.experiment_id
    assert result_file.read_text(encoding="utf-8")
    assert result_file.stat().st_mode & 0o777 == 0o600


def test_dataset_eval_fails_quality_gate_with_nonzero_exit(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "local-eval-failed-gate",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "--threshold",
            "date_matches/mean>=0.9",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["passed"] is False


def test_missing_threshold_metric_preserves_evaluation_results(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    result_file = tmp_path / "results.csv"
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "local-eval-missing-threshold",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "--results-csv",
            str(result_file),
            "--threshold",
            "misspelled_metric>=0.5",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["run_id"]
    assert payload["metrics"]["date_matches/mean"] == pytest.approx(0.5)
    assert payload["threshold_checks"] == [
        {
            "metric": "misspelled_metric",
            "operator": ">=",
            "threshold": 0.5,
            "actual": None,
            "passed": False,
            "missing": True,
        }
    ]
    assert result_file.is_file()


def test_invalid_threshold_and_existing_csv_fail_before_predictor(tmp_path: pathlib.Path):
    _, data = _project(tmp_path)
    first = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            "bad:ref",
            "--scorer",
            "bad:score",
            "--threshold",
            "broken",
        ],
        obj=_Context(),
    )
    assert first.exit_code != 0
    assert "Invalid threshold" in first.output

    result_file = tmp_path / "kept.csv"
    result_file.write_text("leave me", encoding="utf-8")
    second = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            "bad:ref",
            "--scorer",
            "bad:score",
            "--results-csv",
            str(result_file),
        ],
        obj=_Context(),
    )
    assert second.exit_code != 0
    assert "already exists" in second.output
    assert result_file.read_text(encoding="utf-8") == "leave me"


def test_saved_traces_can_be_rescored_without_predictor(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    tracking_uri = _tracking_uri(tmp_path)
    initial = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "local-trace-eval",
            "--tracking-uri",
            tracking_uri,
        ],
        obj=_Context(),
    )
    assert initial.exit_code == 0, initial.output
    initial_payload = json.loads(initial.stdout)
    experiment_id = (
        mlflow.MlflowClient(tracking_uri=tracking_uri)
        .get_run(initial_payload["run_id"])
        .info.experiment_id
    )

    rescored = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "traces",
            "--tracking-uri",
            tracking_uri,
            "score",
            "--run-id",
            initial_payload["run_id"],
            "--scorer",
            f"{module_name}:date_matches",
        ],
        obj=_Context(),
    )

    assert rescored.exit_code == 0, rescored.output
    payload = json.loads(rescored.stdout)
    assert payload["trace_ids"]
    assert payload["prediction_rerun"] is False
    # The scores join the run the traces came from, and the experiment comes from that run.
    assert payload["run_id"] == initial_payload["run_id"]
    assert payload["added_to_existing_run"] is True
    assert initial_payload["experiment_id"] == payload["experiment_id"] == experiment_id
    run = mlflow.MlflowClient(tracking_uri=tracking_uri).get_run(initial_payload["run_id"])
    assert "date_matches/mean" in run.data.metrics
    assert run.info.status == "FINISHED"
    runs = mlflow.MlflowClient(tracking_uri=tracking_uri).search_runs([experiment_id])
    assert len(runs) == 1


def _evaluate_locally(tmp_path: pathlib.Path, module_name: str, data: pathlib.Path) -> dict:
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "local-trace-eval",
            "--tracking-uri",
            _tracking_uri(tmp_path),
        ],
        obj=_Context(),
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _score(tmp_path: pathlib.Path, *arguments: str) -> dict:
    result = CliRunner().invoke(
        eval_cli.evaluation,
        ["traces", "--tracking-uri", _tracking_uri(tmp_path), "score", *arguments],
        obj=_Context(),
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def _run_trace_ids(tmp_path: pathlib.Path, experiment_id: str, run_id: str) -> list[str]:
    traces = mlflow.MlflowClient(tracking_uri=_tracking_uri(tmp_path)).search_traces(
        locations=[experiment_id], run_id=run_id
    )
    return [trace.info.trace_id for trace in traces]


def test_scoring_traces_from_one_run_adds_to_that_run(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    initial = _evaluate_locally(tmp_path, module_name, data)
    trace_id = _run_trace_ids(tmp_path, initial["experiment_id"], initial["run_id"])[0]

    payload = _score(tmp_path, "--trace-id", trace_id, "--scorer", f"{module_name}:date_matches")

    assert payload["run_id"] == initial["run_id"]
    assert payload["added_to_existing_run"] is True
    assert payload["experiment_id"] == initial["experiment_id"]


def test_scoring_traces_from_different_runs_writes_a_new_run(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    first = _evaluate_locally(tmp_path, module_name, data)
    second = _evaluate_locally(tmp_path, module_name, data)
    trace_ids = [
        _run_trace_ids(tmp_path, run["experiment_id"], run["run_id"])[0] for run in (first, second)
    ]

    payload = _score(
        tmp_path,
        "--trace-id",
        trace_ids[0],
        "--trace-id",
        trace_ids[1],
        "--scorer",
        f"{module_name}:date_matches",
    )

    assert payload["added_to_existing_run"] is False
    assert payload["run_id"] not in {first["run_id"], second["run_id"]}


def test_score_rejects_an_experiment_that_does_not_hold_the_run(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    initial = _evaluate_locally(tmp_path, module_name, data)

    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "traces",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "score",
            "--run-id",
            initial["run_id"],
            "--experiment-id",
            "999",
            "--scorer",
            f"{module_name}:date_matches",
        ],
        obj=_Context(),
    )

    assert result.exit_code != 0
    assert f"belongs to experiment {initial['experiment_id']!r}" in result.output


def test_score_needs_exactly_one_trace_selector():
    result = CliRunner().invoke(
        eval_cli.evaluation, ["traces", "score", "--scorer", "correctness"], obj=_Context()
    )

    assert result.exit_code != 0
    assert "Choose either --run-id or --trace-id." in result.output


def test_mlflow_passthrough_forwards_mlflow_options(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[list[str], tuple[str, ...]]] = []
    monkeypatch.setattr(
        eval_cli,
        "_run_mlflow_cli",
        lambda _context, command, args, **_kwargs: calls.append((command, args)),
    )

    result = CliRunner().invoke(
        eval_cli.evaluation,
        ["traces", "search", "--experiment-id", "123", "--output", "json"],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    assert calls == [(["traces", "search"], ("--experiment-id", "123", "--output", "json"))]


@pytest.mark.parametrize("spec", eval_cli._PASSTHROUGHS, ids=lambda spec: " ".join(spec.command))
@pytest.mark.parametrize("help_flag", ["--help", "-h"])
def test_mlflow_passthrough_help_names_only_agentbricks_commands(
    monkeypatch: pytest.MonkeyPatch, spec, help_flag: str
):
    import databricks_agentbricks.cli.app as app

    calls: list[object] = []
    monkeypatch.setattr(eval_cli, "_run_mlflow_cli", lambda *args: calls.append(args))
    command_path = ["eval", *spec.command]

    result = CliRunner().invoke(app.agentbricks, [*command_path, help_flag])

    assert result.exit_code == 0, result.output
    assert calls == []
    assert f"Usage: agentbricks {' '.join(command_path)} [OPTIONS]" in result.output
    assert spec.help.split("\n\n")[0][:40] in result.output
    assert "EXAMPLES" in result.output
    # The option list still comes from MLflow, but not MLflow's command names or reST markup.
    assert "--experiment-id" in result.output or "--trace-id" in result.output
    for leaked in ("mlflow traces", "mlflow scorers", "mlflow datasets", "python -m mlflow"):
        assert leaked not in result.output
    assert "``" not in result.output
    assert "code-block" not in result.output


def test_mlflow_passthrough_help_hides_options_agentbricks_replaces(
    monkeypatch: pytest.MonkeyPatch,
):
    import databricks_agentbricks.cli.app as app

    monkeypatch.setattr(eval_cli, "_run_mlflow_cli", lambda *args: None)

    result = CliRunner().invoke(app.agentbricks, ["eval", "traces", "search", "--help"])

    assert result.exit_code == 0, result.output
    assert "--sql-warehouse-id" not in result.output
    assert "`--warehouse` on `agentbricks eval traces`, before `search`" in result.output


def test_mlflow_passthrough_forwards_help_token_used_as_option_value(
    monkeypatch: pytest.MonkeyPatch,
):
    calls: list[tuple[list[str], tuple[str, ...]]] = []
    monkeypatch.setattr(
        eval_cli,
        "_run_mlflow_cli",
        lambda _context, command, args, **_kwargs: calls.append((command, args)),
    )
    arguments = ("--name", "--help", "--instructions", "Is {{ outputs }} polite?", "-x", "1")

    result = CliRunner().invoke(
        eval_cli.evaluation, ["scorers", "register-llm-judge", *arguments], obj=_Context()
    )

    assert result.exit_code == 0, result.output
    assert calls == [(["scorers", "register-llm-judge"], arguments)]


def test_root_json_output_is_forwarded_to_mlflow(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    calls: list[list[str]] = []

    class _Group:
        def main(self, args, **_kwargs):
            calls.append(list(args))
            return 0

    monkeypatch.setattr(eval_cli, "_mlflow_cli_group", lambda _name: _Group())
    context = eval_cli.EvalContext(None, "json", tmp_path, tracking_uri="sqlite:///eval.db")

    eval_cli._run_mlflow_cli(context, ["traces", "search"], ("--experiment-id", "123"))

    assert calls == [["search", "--experiment-id", "123", "--output", "json"]]


def test_mlflow_commands_run_in_process_against_the_selected_tracking_uri(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    seen: dict[str, str | None] = {}

    class _Group:
        def main(self, args, prog_name, standalone_mode):
            seen["tracking_uri"] = os.environ.get("MLFLOW_TRACKING_URI")
            seen["prog_name"] = prog_name
            assert standalone_mode is False
            return 0

    monkeypatch.setattr(eval_cli, "_mlflow_cli_group", lambda _name: _Group())
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    context = eval_cli.EvalContext(None, "text", tmp_path, tracking_uri="sqlite:///eval.db")

    eval_cli._run_mlflow_cli(context, ["traces", "get"], ("--trace-id", "tr-1"))

    assert seen == {"tracking_uri": "sqlite:///eval.db", "prog_name": "agentbricks eval traces"}
    # The command's environment does not leak into the rest of the process.
    assert "MLFLOW_TRACKING_URI" not in os.environ


def test_mlflow_cli_groups_load_without_mlflow_cli_package():
    # `mlflow/cli/__init__.py` imports MLflow's server; the eval groups need only its client APIs.
    script = (
        "import sys\n"
        "import databricks_agentbricks.cli.eval as eval_cli\n"
        "for name in ('traces', 'scorers', 'datasets'):\n"
        "    assert eval_cli._mlflow_cli_group(name).name == name\n"
        "assert 'mlflow.cli' not in sys.modules\n"
        "assert 'mlflow.server' not in sys.modules\n"
        "import mlflow.cli\n"
        "assert mlflow.cli.cli.commands['traces'] is sys.modules['mlflow.cli.traces'].commands\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=300
    )

    assert result.returncode == 0, result.stderr


def test_mlflow_usage_errors_name_the_agentbricks_command(
    capfd: pytest.CaptureFixture[str], tmp_path: pathlib.Path
):
    context = eval_cli.EvalContext(None, "text", tmp_path, tracking_uri=_tracking_uri(tmp_path))

    with pytest.raises(click.exceptions.Exit) as exited:
        eval_cli._run_mlflow_cli(context, ["traces", "get"], ())

    stderr = capfd.readouterr().err
    assert exited.value.exit_code == 2
    assert "Missing option '--trace-id'" in stderr
    assert "agentbricks eval traces get --help" in stderr
    assert "python -m mlflow" not in stderr


def test_compare_checks_one_metric_and_returns_failure_for_regression(
    monkeypatch: pytest.MonkeyPatch,
):
    class _RunsClient:
        def __init__(self, *_args, **_kwargs):
            pass

        ui = None

        def get_run_summary(self, run_id: str) -> tuple[dict[str, float], str]:
            return self.get_run_metrics(run_id), "experiment"

        def get_run_metrics(self, run_id: str) -> dict[str, float]:
            return {"quality/mean": 0.9 if run_id == "baseline" else 0.7}

    monkeypatch.setattr(eval_cli, "MLflowEvalClient", _RunsClient)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "compare",
            "--baseline-run-id",
            "baseline",
            "--candidate-run-id",
            "candidate",
            "--metric",
            "quality/mean",
            "--direction",
            "higher",
            "--max-regression",
            "0.1",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 1, result.output
    assert json.loads(result.stdout)["passed"] is False


def test_genai_dependency_error_is_actionable():
    mlflow_stub = SimpleNamespace(set_tracking_uri=lambda _uri: None)
    client = MLflowEvalClient(
        None,
        tracking_uri="sqlite:///eval.db",
        mlflow_loader=lambda: mlflow_stub,
    )

    with pytest.raises(AgentCliError, match="does not provide GenAI evaluation"):
        _ = client.module


def test_saved_trace_reads_use_warehouse_from_environment(monkeypatch: pytest.MonkeyPatch):
    trace = object()
    calls = []

    class _MLflowClient:
        def __init__(self, *, tracking_uri: str):
            calls.append(("client", tracking_uri))

        def get_trace(self, trace_id: str):
            calls.append(("trace", trace_id))
            return trace

    module = SimpleNamespace(
        set_tracking_uri=lambda _uri: None,
        genai=SimpleNamespace(evaluate=lambda **_kwargs: None),
        get_experiment=lambda _experiment_id: SimpleNamespace(
            tags={"mlflow.experiment.databricksTraceDestinationPath": "cat.schema.traces"}
        ),
        MlflowClient=_MLflowClient,
    )
    monkeypatch.setenv("MLFLOW_TRACING_SQL_WAREHOUSE_ID", "warehouse-123")
    client = MLflowEvalClient(None, tracking_uri="databricks", mlflow_loader=lambda: module)

    assert client.get_trace("tr-1", experiment_id="experiment-1") is trace
    assert calls == [("client", "databricks"), ("trace", "tr-1")]


def test_threshold_parser_rejects_invalid_specs():
    with pytest.raises(AgentCliError, match="Invalid threshold"):
        parse_thresholds(["accuracy=0.9"])


def _experiment(tmp_path: pathlib.Path, name: str) -> str:
    mlflow.set_tracking_uri(_tracking_uri(tmp_path))
    return mlflow.create_experiment(name)


def _service(tmp_path: pathlib.Path) -> EvalService:
    return EvalService(MLflowEvalClient(None, tracking_uri=_tracking_uri(tmp_path)), tmp_path)


def test_dataset_eval_scores_with_scorer_registered_in_run_experiment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    module_name, data = _project(tmp_path)
    experiment_id = _experiment(tmp_path, "registered-scorer-eval")
    # Local tracking stores only run registered code scorers when this is enabled.
    monkeypatch.setenv("MLFLOW_SERVER_ENABLE_CUSTOM_SCORERS", "true")
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.import_module(module_name).date_matches.register(experiment_id=experiment_id)

    # A fresh process, as in real use: MLflow refuses to run registered scorer code in a process it
    # has classified as a tracking server, and it classifies once, when `mlflow.server` is first
    # imported with uvicorn already loaded. Other tests in this process can leave both behind.
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from databricks_agentbricks.cli import main; main()",
            "--output",
            "json",
            "eval",
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            "date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "registered-scorer-eval",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "--threshold",
            "date_matches/mean>=0.4",
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**os.environ, "AGENTBRICKS_DISABLE_AGENT_HINT": "1"},
        timeout=300,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    payload = json.loads(result.stdout)
    assert payload["metrics"]["date_matches/mean"] == pytest.approx(0.5)
    assert payload["threshold_checks"][0]["passed"] is True


def test_scorer_names_resolve_built_ins_before_registered_judges(tmp_path: pathlib.Path):
    experiment_id = _experiment(tmp_path, "registered-judges")
    for name in ("polite", "safety"):
        make_judge(
            name=name,
            instructions="Is {{ outputs }} polite? Answer yes or no.",
            model="openai:/gpt-4.1-mini",
            feedback_value_type=str,
        ).register(experiment_id=experiment_id)

    polite, safety = _service(tmp_path)._load_scorers(["polite", "safety"], experiment_id)

    assert polite.name == "polite"
    assert polite.instructions == "Is {{ outputs }} polite? Answer yes or no."
    assert isinstance(safety, Safety)


def test_unknown_scorer_name_points_at_experiment(tmp_path: pathlib.Path):
    experiment_id = _experiment(tmp_path, "no-judges")

    with pytest.raises(AgentCliError, match=f"judge registered in experiment {experiment_id}"):
        _service(tmp_path)._load_scorers(["missing_judge"], experiment_id)


def test_databricks_judge_without_databricks_agents_fails_before_predictor(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    calls = tmp_path / "predictor-calls.txt"
    module_name = f"eval_backend_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module_name}.py").write_text(
        "def predict(question):\n"
        f"    open({str(calls)!r}, 'a').write(question)\n"
        "    return question\n",
        encoding="utf-8",
    )
    data = tmp_path / "eval.jsonl"
    data.write_text('{"inputs":{"question":"hi"}}\n', encoding="utf-8")
    monkeypatch.setattr(eval_service, "_databricks_agents_installed", lambda: False)
    # The Databricks-managed judge is MLflow's default model when tracking to a workspace.
    monkeypatch.setattr(judge_utils, "get_default_model", lambda: "databricks")

    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            "correctness",
            "--source",
            str(tmp_path),
            "--tracking-uri",
            _tracking_uri(tmp_path),
        ],
        obj=_Context(),
    )

    assert result.exit_code != 0
    assert "requires the `databricks-agents` package" in result.output
    assert "databricks-agentbricks[eval]" in result.output
    assert not calls.exists()


def test_judge_backend_check_ignores_code_scorers_and_other_models(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    module_name, _data = _project(tmp_path)
    monkeypatch.syspath_prepend(str(tmp_path))
    code_scorer = importlib.import_module(module_name).date_matches
    monkeypatch.setattr(eval_service, "_databricks_agents_installed", lambda: False)

    eval_service.require_judge_backends(
        ["code", "openai_judge"], [code_scorer, Correctness(model="openai:/gpt-4.1-mini")]
    )
    with pytest.raises(AgentCliError, match="'pinned' uses the Databricks-managed judge"):
        eval_service.require_judge_backends(["pinned"], [Correctness(model="databricks")])


def test_text_verdict_judge_yields_a_thresholdable_mean_metric(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    import mlflow.genai.judges.instructions_judge as instructions_judge
    from mlflow.entities import Feedback

    experiment_id = _experiment(tmp_path, "text-verdict-judge")
    # `register-llm-judge` registers text-verdict judges, which MLflow gives no aggregations.
    make_judge(
        name="polite",
        instructions="Is {{ outputs }} polite? Answer yes or no.",
        model="openai:/gpt-4.1-mini",
        feedback_value_type=str,
    ).register(experiment_id=experiment_id)
    # Stands in for the hosted judge model so the test makes no network call.
    monkeypatch.setattr(
        instructions_judge,
        "invoke_judge_model",
        lambda *args, **kwargs: Feedback(
            name="polite", value="no" if "rude" in str(args) + str(kwargs) else "yes"
        ),
    )
    module_name = f"eval_verdict_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module_name}.py").write_text(
        "def predict(question):\n    return 'rude' if 'rude' in question else 'thanks'\n",
        encoding="utf-8",
    )
    data = tmp_path / "eval.jsonl"
    data.write_text(
        '{"inputs":{"question":"hi"}}\n{"inputs":{"question":"be rude"}}\n', encoding="utf-8"
    )

    def run(threshold: str):
        return CliRunner().invoke(
            eval_cli.evaluation,
            [
                "--data",
                str(data),
                "--predict",
                f"{module_name}:predict",
                "--scorer",
                "polite",
                "--source",
                str(tmp_path),
                "--experiment",
                "text-verdict-judge",
                "--tracking-uri",
                _tracking_uri(tmp_path),
                "--threshold",
                threshold,
            ],
            obj=_Context(),
        )

    passing, failing = run("polite/mean>=0.5"), run("polite/mean>=0.9")

    assert passing.exit_code == 0, passing.output
    assert json.loads(passing.stdout)["metrics"] == {"polite/mean": pytest.approx(0.5)}
    assert failing.exit_code == 1, failing.output
    assert json.loads(failing.stdout)["threshold_checks"][0]["actual"] == pytest.approx(0.5)


def test_yes_no_mean_leaves_other_scorers_unchanged():
    numeric_judge = make_judge(
        name="score",
        instructions="Rate {{ outputs }} from 1 to 5.",
        model="openai:/gpt-4.1-mini",
        feedback_value_type=int,
    )
    built_in = Correctness(model="openai:/gpt-4.1-mini")

    assert eval_service.with_yes_no_mean(numeric_judge).aggregations == ["mean"]
    assert eval_service.with_yes_no_mean(built_in).aggregations is None


def test_selected_profile_reaches_in_process_sdk_clients(monkeypatch: pytest.MonkeyPatch):
    # The Databricks-managed judge builds its SDK client from the environment, not the tracking URI.
    monkeypatch.setenv("DATABRICKS_CONFIG_PROFILE", "stale-default")
    module = SimpleNamespace(
        set_tracking_uri=lambda _uri: None,
        genai=SimpleNamespace(evaluate=lambda **_kwargs: None),
    )
    client = MLflowEvalClient(
        "selected", tracking_uri="databricks://selected", mlflow_loader=lambda: module
    )

    _ = client.module

    assert os.environ["DATABRICKS_CONFIG_PROFILE"] == "selected"


def test_quality_gate_fails_when_its_scorer_errors_on_a_record(tmp_path: pathlib.Path):
    module_name = f"eval_erroring_{tmp_path.name.replace('-', '_')}"
    (tmp_path / f"{module_name}.py").write_text(
        "from mlflow.genai.scorers import scorer\n"
        "\n"
        "def predict(question):\n"
        "    return question\n"
        "\n"
        "@scorer\n"
        "def flaky(outputs):\n"
        "    if outputs == 'hard':\n"
        "        raise RuntimeError('judge backend unavailable')\n"
        "    return True\n",
        encoding="utf-8",
    )
    data = tmp_path / "eval.jsonl"
    data.write_text(
        '{"inputs":{"question":"easy"}}\n{"inputs":{"question":"hard"}}\n', encoding="utf-8"
    )

    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:flaky",
            "--source",
            str(tmp_path),
            "--experiment",
            "erroring-scorer-gate",
            "--tracking-uri",
            _tracking_uri(tmp_path),
            "--threshold",
            "flaky/mean>=0.5",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    # MLflow averages only the record that scored, so the metric alone would pass the gate.
    assert payload["metrics"]["flaky/mean"] == pytest.approx(1.0)
    assert payload["threshold_checks"][0]["scorer_errors"] == 1
    assert payload["threshold_checks"][0]["passed"] is False
    # Saved on the run so `compare` can see it later.
    run = mlflow.MlflowClient(tracking_uri=_tracking_uri(tmp_path)).get_run(payload["run_id"])
    assert run.data.metrics["flaky/error_count"] == 1


def test_dataset_eval_records_zero_error_count_for_a_clean_scorer(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "clean-scorer-error-count",
            "--tracking-uri",
            _tracking_uri(tmp_path),
        ],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    run_id = json.loads(result.stdout)["run_id"]
    run = mlflow.MlflowClient(tracking_uri=_tracking_uri(tmp_path)).get_run(run_id)
    assert run.data.metrics["date_matches/error_count"] == 0
    # The dataset's `date` expectation also appears as a `/value` column but is not a scorer.
    assert "date/error_count" not in run.data.metrics


def _compare(monkeypatch: pytest.MonkeyPatch, metrics_by_run: dict[str, dict[str, float]]):
    class _RunsClient:
        def __init__(self, *_args, **_kwargs):
            pass

        ui = None

        def get_run_summary(self, run_id: str) -> tuple[dict[str, float], str]:
            return self.get_run_metrics(run_id), "experiment"

        def get_run_metrics(self, run_id: str) -> dict[str, float]:
            return metrics_by_run[run_id]

    monkeypatch.setattr(eval_cli, "MLflowEvalClient", _RunsClient)
    return CliRunner().invoke(
        eval_cli.evaluation,
        [
            "compare",
            "--baseline-run-id",
            "baseline",
            "--candidate-run-id",
            "candidate",
            "--metric",
            "quality/mean",
            "--direction",
            "higher",
        ],
        obj=_Context(),
    )


def test_compare_fails_when_a_run_has_scorer_errors_even_without_regression(
    monkeypatch: pytest.MonkeyPatch,
):
    result = _compare(
        monkeypatch,
        {
            "baseline": {"quality/mean": 0.7, "quality/error_count": 0},
            # Higher only because the scorer failed on, and so left out, the hardest record.
            "candidate": {"quality/mean": 0.9, "quality/error_count": 1},
        },
    )

    assert result.exit_code == 1, result.output
    payload = json.loads(result.stdout)
    assert payload["passed"] is False
    assert payload["scorer_errors"] == {"candidate": 1}
    assert "warnings" not in payload


def test_compare_warns_when_a_run_has_no_error_count(monkeypatch: pytest.MonkeyPatch):
    result = _compare(
        monkeypatch,
        {
            "baseline": {"quality/mean": 0.7},
            "candidate": {"quality/mean": 0.8, "quality/error_count": 0},
        },
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["passed"] is True
    assert payload["warnings"] == [
        "The baseline run has no quality/error_count metric, so scorer errors in it could not be "
        "ruled out. Runs from `agentbricks eval` record it."
    ]


def test_compare_text_output_names_runs_with_scorer_errors(monkeypatch: pytest.MonkeyPatch):
    class _TextContext(_Context):
        def __init__(self) -> None:
            super().__init__(output="text")

    class _RunsClient:
        def __init__(self, *_args, **_kwargs):
            pass

        ui = None

        def get_run_summary(self, run_id: str) -> tuple[dict[str, float], str]:
            return self.get_run_metrics(run_id), "experiment"

        def get_run_metrics(self, run_id: str) -> dict[str, float]:
            return {"quality/mean": 0.8, "quality/error_count": 2 if run_id == "baseline" else 0}

    monkeypatch.setattr(eval_cli, "MLflowEvalClient", _RunsClient)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "compare",
            "--baseline-run-id",
            "baseline",
            "--candidate-run-id",
            "candidate",
            "--metric",
            "quality/mean",
            "--direction",
            "higher",
        ],
        obj=_TextContext(),
    )

    assert result.exit_code == 1, result.output
    assert "Scorer errors make the comparison unreliable" in result.output
    assert "baseline (2 records)" in result.output


def test_dataset_eval_without_experiment_reports_the_run_experiment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
):
    import mlflow.tracking.fluent as fluent

    # Without --experiment MLflow uses its process-wide active experiment, which an earlier test
    # may have set to one in a different tracking store.
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_ID", raising=False)
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME", raising=False)
    module_name, data = _project(tmp_path)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--tracking-uri",
            _tracking_uri(tmp_path),
        ],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    run = mlflow.MlflowClient(tracking_uri=_tracking_uri(tmp_path)).get_run(payload["run_id"])
    assert payload["experiment_id"] == run.info.experiment_id


def test_text_summary_shows_experiment_id_next_to_run_id(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    experiment_id = _experiment(tmp_path, "summary-experiment-id")
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "--data",
            str(data),
            "--predict",
            f"{module_name}:predict",
            "--scorer",
            f"{module_name}:date_matches",
            "--source",
            str(tmp_path),
            "--experiment",
            "summary-experiment-id",
            "--tracking-uri",
            _tracking_uri(tmp_path),
        ],
        obj=_Context(output="text"),
    )

    assert result.exit_code == 0, result.output
    assert "Experiment ID" in result.output
    assert experiment_id in result.output


def test_mlflow_api_error_is_one_line_with_hint_for_a_run_name(
    capfd: pytest.CaptureFixture[str], tmp_path: pathlib.Path
):
    context = eval_cli.EvalContext(None, "text", tmp_path, tracking_uri=_tracking_uri(tmp_path))

    # Real MLflow against a local store: its MlflowException becomes a one-line agentbricks error.
    with pytest.raises(AgentCliError) as raised:
        eval_cli._run_mlflow_cli(
            context, ["traces", "search"], ("--experiment-id", "0", "--run-id", "silent-bat-25")
        )

    assert "`agentbricks eval traces search` failed" in raised.value.message
    assert "silent-bat-25" in raised.value.message
    assert "32-character `Run ID`" in (raised.value.hint or "")
    assert "Traceback" not in capfd.readouterr().err


@pytest.mark.parametrize(
    ("failure", "hint_part"),
    [
        (
            {
                "error_code": "RESOURCE_DOES_NOT_EXIST",
                "message": "RESOURCE_DOES_NOT_EXIST: Run 'x' not found.",
            },
            "32-character `Run ID`",
        ),
        (
            {"error_code": "NOT_FOUND", "message": "NOT_FOUND: Trace 'tr-x' not found."},
            "traces search",
        ),
        ({"error_code": "PERMISSION_DENIED", "message": "denied"}, "selected profile"),
    ],
)
def test_mlflow_failure_hints_match_databricks_error_codes(failure: dict, hint_part: str):
    error = eval_cli._mlflow_failure_error(["traces", "get"], failure)

    # Databricks repeats the code at the start of the message; the one-liner drops it.
    assert failure["error_code"] not in error.message
    assert hint_part in (error.hint or "")


def test_create_from_traces_rejects_a_non_unity_catalog_name_before_reading_traces(
    monkeypatch: pytest.MonkeyPatch,
):
    reads = []
    monkeypatch.setattr(
        MLflowEvalClient, "get_trace", lambda *args, **kwargs: reads.append(args) or object()
    )
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "datasets",
            "--tracking-uri",
            "databricks://workspace",
            "create-from-traces",
            "--name",
            "my_dataset",
            "--experiment-id",
            "1",
            "--trace-id",
            "tr-1",
        ],
        obj=_Context(),
    )

    assert result.exit_code != 0
    assert "not a Unity Catalog table name" in result.output
    assert "catalog.schema.table" in result.output
    assert reads == []


def test_dataset_permission_error_from_databricks_is_one_line_with_hint():
    import requests

    response = requests.Response()
    response.status_code = 403
    response._content = (
        b'{"error_code":"PERMISSION_DENIED","message":"PERMISSION_DENIED: Failed to create '
        b'UC-native dataset main.default.x. PERMISSION_DENIED: Permission denied."}'
    )

    def create_dataset(**_kwargs):
        # What `databricks-agents` raises for a refused dataset create, not an MlflowException.
        raise requests.HTTPError("403 Client Error: Forbidden", response=response)

    module = SimpleNamespace(
        set_tracking_uri=lambda _uri: None,
        genai=SimpleNamespace(
            evaluate=lambda **_kwargs: None,
            datasets=SimpleNamespace(create_dataset=create_dataset),
        ),
    )
    client = MLflowEvalClient(None, tracking_uri="databricks", mlflow_loader=lambda: module)

    with pytest.raises(AgentCliError) as raised:
        client.create_dataset_from_traces("main.default.x", "1", [])

    assert "Permission denied" in raised.value.message
    assert "(HTTP 403)" in raised.value.message
    assert "catalog.schema.table" in (raised.value.hint or "")


def test_traces_get_help_lists_the_assessment_field_paths():
    import databricks_agentbricks.cli.app as app

    result = CliRunner().invoke(app.agentbricks, ["eval", "traces", "get", "--help"])

    assert result.exit_code == 0, result.output
    assert "`info.assessments`" in result.output
    assert "`expectation.serialized_value.value`" in result.output


def test_dataset_eval_says_what_it_is_evaluating_before_it_starts(tmp_path: pathlib.Path):
    module_name, data = _project(tmp_path)
    arguments = [
        "--data",
        str(data),
        "--predict",
        f"{module_name}:predict",
        "--scorer",
        f"{module_name}:date_matches",
        "--source",
        str(tmp_path),
        "--experiment",
        "announce",
        "--tracking-uri",
        _tracking_uri(tmp_path),
    ]
    announcement = f"Evaluating 2 records from {data} with {module_name}:predict and 1 scorer"

    as_text = CliRunner().invoke(eval_cli.evaluation, arguments, obj=_Context("text"))
    as_json = CliRunner().invoke(eval_cli.evaluation, arguments, obj=_Context("json"))

    assert as_text.exit_code == 0, as_text.output
    assert as_text.stdout.lstrip().startswith(announcement)
    # JSON output stays parseable; the line goes to stderr.
    assert as_json.exit_code == 0, as_json.output
    assert announcement in as_json.stderr
    assert json.loads(as_json.stdout)["record_count"] == 2
