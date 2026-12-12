"""Tests for running best-effort reporting work off the command's critical path."""

from __future__ import annotations

import threading
import time

import pytest

from databricks_agentbricks.clients import mlflow_eval_client
from databricks_agentbricks.telemetry import background


@pytest.fixture(autouse=True)
def fresh_background(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(background, "_deferred", None)
    monkeypatch.setattr(background, "_started", [])


def test_started_work_overlaps_the_command_and_is_waited_for_at_exit():
    release = threading.Event()
    done = []

    def work():
        release.wait(timeout=5)
        done.append(True)

    started = time.monotonic()
    background.start(work, name="test-work")
    assert time.monotonic() - started < 0.5
    assert done == []

    release.set()
    background._wait_for_started()
    assert done == [True]


def test_wait_at_exit_is_bounded_for_unreachable_endpoints(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(background, "MAX_FOREGROUND_WAIT_S", 0.2)
    release = threading.Event()
    background.start(lambda: release.wait(timeout=5), name="test-blocked")

    started = time.monotonic()
    background._wait_for_started()
    release.set()

    assert time.monotonic() - started < 1


def test_deferred_work_runs_only_on_flush_and_failures_are_swallowed():
    ran = []
    background.defer()
    background.start(lambda: ran.append("start"), name="a")
    background.run(lambda: 1 / 0, name="b")
    background.run(lambda: ran.append("run"), name="c")
    assert ran == []

    background.flush()

    assert ran == ["start", "run"]
    assert background._deferred is None


def test_mlflow_eval_usage_event_keeps_its_session_and_does_not_block_evaluate(
    monkeypatch: pytest.MonkeyPatch,
):
    from mlflow.genai.evaluation import harness
    from mlflow.genai.evaluation import telemetry as eval_telemetry

    release = threading.Event()
    sent = []

    def emit(scorers, trace_count, *args, **kwargs):
        release.wait(timeout=5)
        sent.append((scorers, trace_count, eval_telemetry._get_or_create_session_id()))

    monkeypatch.setattr(harness, "emit_metric_usage_event", emit)
    mlflow_eval_client._send_eval_usage_events_in_background()
    mlflow_eval_client._send_eval_usage_events_in_background()  # Wraps only once.

    started = time.monotonic()
    harness.emit_metric_usage_event(["scorer"], 3, 0, {})  # ty: ignore[invalid-argument-type]
    assert time.monotonic() - started < 0.5

    release.set()
    background._wait_for_started()
    assert sent == [(["scorer"], 3, eval_telemetry._get_or_create_session_id())]
