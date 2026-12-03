"""Tests for local dataset evaluation and saved-trace scoring."""

from __future__ import annotations

import json
import pathlib
from types import SimpleNamespace

import click
import mlflow
import pytest
from click.testing import CliRunner

import databricks_agentbricks.cli.eval as eval_cli
from databricks_agentbricks.clients.mlflow_eval_client import MLflowEvalClient
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.services.eval_service import load_eval_records, parse_thresholds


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
            "evaluate-local",
            "--experiment-id",
            experiment_id,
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
    assert payload["run_id"] != initial_payload["run_id"]


def test_mlflow_passthrough_forwards_mlflow_options(monkeypatch: pytest.MonkeyPatch):
    calls: list[tuple[list[str], tuple[str, ...]]] = []
    monkeypatch.setattr(
        eval_cli,
        "_run_mlflow_cli",
        lambda _context, command, args: calls.append((command, args)),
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
        lambda _context, command, args: calls.append((command, args)),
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
    monkeypatch.setattr(
        eval_cli.subprocess,
        "run",
        lambda command, **_kwargs: calls.append(command) or SimpleNamespace(returncode=0),
    )
    context = eval_cli.EvalContext(None, "json", tmp_path, tracking_uri="sqlite:///eval.db")

    eval_cli._run_mlflow_cli(context, ["traces", "search"], ("--experiment-id", "123"))

    assert calls[0][-4:] == ["--experiment-id", "123", "--output", "json"]


def test_mlflow_usage_errors_name_the_agentbricks_command(
    capfd: pytest.CaptureFixture[str], tmp_path: pathlib.Path
):
    context = eval_cli.EvalContext(None, "text", tmp_path, tracking_uri=_tracking_uri(tmp_path))

    with pytest.raises(click.exceptions.Exit) as exited:
        eval_cli._run_mlflow_cli(context, ["traces", "get"], ())

    stderr = capfd.readouterr().err
    assert exited.value.exit_code == 2
    assert "Try 'agentbricks eval traces get --help' for help." in stderr
    assert "python -m mlflow" not in stderr


def test_compare_checks_one_metric_and_returns_failure_for_regression(
    monkeypatch: pytest.MonkeyPatch,
):
    class _RunsClient:
        def __init__(self, *_args, **_kwargs):
            pass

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
