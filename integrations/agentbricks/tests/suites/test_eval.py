"""`agentbricks eval` evaluates a project predictor with a deterministic code scorer."""

from __future__ import annotations

import json
import pathlib

from harness.agentbricks_cli import AgentbricksCli
from harness.project import Project


def test_eval_dataset_runs_local_predictor_and_scorer(
    agentbricks_cli: AgentbricksCli,
    project: Project,
) -> None:
    agentbricks_cli.run(f"init --framework langgraph {project.path}", timeout=600)
    project.pin_runtime()
    project.write_files(
        {
            "eval.jsonl": (
                '{"inputs":{"date":"2026-11-30"},"expectations":{"date":"2026-11-30"}}\n'
                '{"inputs":{"date":"2026-12-01"},"expectations":{"date":"2026-12-02"}}\n'
            ),
            "agent/eval.py": (
                "from mlflow.genai.scorers import scorer\n"
                "\n"
                "def predict(date):\n"
                "    return {'date': date}\n"
                "\n"
                "@scorer\n"
                "def date_matches(outputs, expectations):\n"
                "    return outputs['date'] == expectations['date']\n"
            ),
        }
    )
    tracking_uri = f"sqlite:///{project.path / '.agentbricks' / 'eval.db'}"

    result = agentbricks_cli.run(
        f"--output json eval --data {project.path / 'eval.jsonl'} "
        f"--source {project.path} --predict agent.eval:predict "
        f"--scorer agent.eval:date_matches --experiment local-eval "
        f"--tracking-uri {tracking_uri}",
        timeout=600,
    )

    payload = json.loads(result.stdout)
    assert payload["record_count"] == 2
    assert payload["metrics"]["date_matches/mean"] == 0.5
    assert payload["run_id"]


def test_eval_demo_uses_deterministic_code_and_local_tracking(
    agentbricks_cli: AgentbricksCli,
    tmp_path: pathlib.Path,
) -> None:
    tracking_uri = f"sqlite:///{tmp_path / 'demo.db'}"
    result = agentbricks_cli.run(
        f"--output json eval demo --tracking-uri {tracking_uri}",
        timeout=600,
    )

    payload = json.loads(result.stdout)
    assert payload["record_count"] == 4
    assert payload["metrics"]["order_status_matches/mean"] == 1.0
    assert payload["metrics"]["delivery_date_matches/mean"] == 0.75
    assert payload["tracking_uri"] == tracking_uri
