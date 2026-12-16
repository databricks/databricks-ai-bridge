"""Tests for MLflow UI links and JSON output across `agentbricks eval` commands."""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

import databricks_agentbricks.cli.eval as eval_cli
from databricks_agentbricks.clients import mlflow_eval_client, mlflow_ui, sdk_session_cache

_HOST = "https://workspace.example.com"
_UI = mlflow_ui.MlflowUi(host=_HOST, org_id="42")


class _Context:
    def __init__(self, output: str = "json") -> None:
        self.profile = None
        self.output = output


def test_links_open_the_run_page_the_traces_table_and_the_comparison():
    assert _UI.evaluation_run("7", "run1") == (
        f"{_HOST}/ml/experiments/7/evaluation-runs/run1/details?o=42"
    )
    assert _UI.evaluation_run("7", "run1", compared_with=("run2",)) == (
        f"{_HOST}/ml/experiments/7/evaluation-runs/run1/details?o=42&compare=true&compareRuns=run2"
    )
    assert _UI.traces("7") == f"{_HOST}/ml/experiments/7/traces?o=42"
    assert (
        _UI.traces("7", "tr-1") == f"{_HOST}/ml/experiments/7/traces?o=42&selectedEvaluationId=tr-1"
    )
    assert mlflow_ui.MlflowUi(host=_HOST + "/").traces("7") == f"{_HOST}/ml/experiments/7/traces"


def test_no_links_off_databricks(tmp_path):
    assert mlflow_ui.workspace_ui(f"sqlite:///{tmp_path / 'mlflow.db'}") is None


def test_workspace_id_comes_from_the_response_header_and_is_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTBRICKS_CONFIG_HOME", str(tmp_path))
    calls = []

    def http_request(**kwargs):
        calls.append(kwargs["endpoint"])
        return SimpleNamespace(ok=True, headers={"X-Databricks-Org-Id": "3231502055005233"})

    import mlflow.utils.databricks_utils as databricks_utils
    import mlflow.utils.rest_utils as rest_utils

    monkeypatch.setattr(rest_utils, "http_request", http_request)
    # The profile's own workspace_id can name another workspace; the link must not use it.
    credentials = SimpleNamespace(host=_HOST, workspace_id="1965859176160743")
    monkeypatch.setattr(databricks_utils, "get_databricks_host_creds", lambda uri: credentials)

    first = mlflow_ui.workspace_ui("databricks://profile")
    second = mlflow_ui.workspace_ui("databricks://profile")

    assert first == second == mlflow_ui.MlflowUi(host=_HOST, org_id="3231502055005233")
    assert calls == ["/api/2.0/preview/scim/v2/Me"]


def test_a_failed_lookup_is_not_cached(monkeypatch, tmp_path):
    monkeypatch.setenv("AGENTBRICKS_CONFIG_HOME", str(tmp_path))
    values = iter([None, "42"])

    assert sdk_session_cache.cached_host_value("kind", _HOST, lambda: next(values)) is None
    assert sdk_session_cache.cached_host_value("kind", _HOST, lambda: next(values)) == "42"
    assert sdk_session_cache.cached_host_value("kind", _HOST, lambda: "other") == "42"


def test_eval_drops_mlflows_overview_banner(monkeypatch):
    from mlflow.genai.evaluation import base

    monkeypatch.setattr(base, "display_evaluation_output", lambda run_id: "overview link")
    mlflow_eval_client._skip_mlflow_results_banner()

    assert base.display_evaluation_output("run") is None


@pytest.mark.parametrize("command", [["--help"], ["validate", "--help"]])
def test_help_shows_the_dataset_format(command):
    result = CliRunner().invoke(eval_cli.evaluation, command, obj=_Context())

    assert result.exit_code == 0, result.output
    assert "Dataset format" in result.output
    assert '{"inputs": {"question": "What is the capital of France?"}' in result.output
    assert "expected_facts" in result.output and "expected_response" in result.output


class _LinkedClient:
    ui = _UI

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def get_trace_experiment_id(self, trace_id: str) -> str:
        return "7"


def _mlflow_prints(monkeypatch, text: str) -> None:
    def run(_context, _command, _arguments, *, capture: io.StringIO | None = None):
        (capture or __import__("sys").stdout).write(text)

    monkeypatch.setattr(eval_cli, "_run_mlflow_cli", run)
    monkeypatch.setattr(eval_cli, "_client", lambda _context: _LinkedClient())


def test_log_feedback_prints_json_with_the_trace_link(monkeypatch):
    _mlflow_prints(monkeypatch, "Logged feedback 'thumbs' to trace tr-1. Assessment ID: a-9\n")

    result = CliRunner().invoke(
        eval_cli.evaluation,
        ["traces", "log-feedback", "--trace-id", "tr-1", "--name", "thumbs", "--value", "false"],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "trace_id": "tr-1",
        "name": "thumbs",
        "kind": "feedback",
        "assessment_id": "a-9",
        "mlflow_url": _UI.traces("7", "tr-1"),
    }


def test_register_llm_judge_prints_json(monkeypatch):
    _mlflow_prints(
        monkeypatch, "Successfully created and registered judge scorer 'j' in experiment 7\n"
    )

    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "scorers",
            "register-llm-judge",
            "--name",
            "j",
            "--instructions",
            "{{ outputs }}",
            "-x",
            "7",
        ],
        obj=_Context(),
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["name"] == "j" and payload["experiment_id"] == "7" and payload["registered"]


def test_search_json_gains_the_traces_table_link(monkeypatch):
    _mlflow_prints(monkeypatch, '{"traces": []}\n')

    result = CliRunner().invoke(
        eval_cli.evaluation, ["traces", "search", "--experiment-id", "7"], obj=_Context()
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"traces": [], "mlflow_url": _UI.traces("7")}


def test_traces_get_text_keeps_stdout_as_json_and_links_on_stderr(monkeypatch):
    _mlflow_prints(monkeypatch, '{"info": {}}\n')

    result = CliRunner().invoke(
        eval_cli.evaluation, ["traces", "get", "--trace-id", "tr-1"], obj=_Context("text")
    )

    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"info": {}}
    assert _UI.traces("7", "tr-1") in result.stderr


def test_a_failed_link_lookup_keeps_the_command_successful(monkeypatch):
    _mlflow_prints(monkeypatch, "Logged expectation 'e' to trace tr-1. Assessment ID: a-1\n")

    class _Broken(_LinkedClient):
        def get_trace_experiment_id(self, trace_id: str) -> str:
            raise RuntimeError("no network")

    monkeypatch.setattr(eval_cli, "_client", lambda _context: _Broken())
    result = CliRunner().invoke(
        eval_cli.evaluation,
        ["traces", "log-expectation", "--trace-id", "tr-1", "--name", "e", "--value", "x"],
        obj=_Context("text"),
    )

    assert result.exit_code == 0, result.output
    assert "Assessment ID: a-1" in result.stdout


def _compare(monkeypatch, experiments: dict[str, str]):
    class _RunsClient(_LinkedClient):
        def get_run_summary(self, run_id: str) -> tuple[dict[str, float], str]:
            return {"quality/mean": 0.8, "quality/error_count": 0}, experiments[run_id]

    monkeypatch.setattr(eval_cli, "MLflowEvalClient", _RunsClient)
    result = CliRunner().invoke(
        eval_cli.evaluation,
        [
            "compare",
            "--baseline-run-id",
            "base",
            "--candidate-run-id",
            "cand",
            "--metric",
            "quality/mean",
            "--direction",
            "higher",
        ],
        obj=_Context(),
    )
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


def test_compare_links_the_comparison_view_with_the_baseline_first(monkeypatch):
    payload = _compare(monkeypatch, {"base": "7", "cand": "7"})

    assert payload["mlflow_url"] == (
        f"{_HOST}/ml/experiments/7/evaluation-runs/base/details?o=42&compare=true&compareRuns=cand"
    )


def test_compare_links_each_run_when_they_are_in_different_experiments(monkeypatch):
    payload = _compare(monkeypatch, {"base": "7", "cand": "8"})

    assert "mlflow_url" not in payload
    assert payload["baseline_mlflow_url"] == _UI.evaluation_run("7", "base")
    assert payload["candidate_mlflow_url"] == _UI.evaluation_run("8", "cand")


def test_mlflow_links_keep_mlflows_bright_yellow_and_stay_clickable():
    from rich.console import Console

    from databricks_agentbricks.presentation import render

    output = io.StringIO()
    console = Console(file=output, force_terminal=True, color_system="standard", width=200)
    render.link_line("View in MLflow", f"{_HOST}/x", con=console, style=render.MLFLOW_LINK)

    # The same SGR code MLflow's own "View the evaluation results at" line uses.
    assert f"\x1b[93m{_HOST}/x" in output.getvalue()
    assert f"\x1b]8;id=" in output.getvalue()
