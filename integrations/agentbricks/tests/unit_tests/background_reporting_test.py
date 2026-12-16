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


def test_deferred_run_work_waits_for_flush_and_started_work_starts_at_once():
    ran = []
    background.defer()
    started = threading.Event()
    background.start(lambda: (ran.append("start"), started.set()), name="a")
    background.run(lambda: 1 / 0, name="b")
    background.run(lambda: ran.append("run"), name="c")
    # Started work can need state the command holds while it runs, so it does not wait for flush.
    assert started.wait(timeout=5)
    assert ran == ["start"]

    background.flush()

    assert ran == ["start", "run"]
    assert background._deferred is None


def test_flush_never_waits_longer_than_the_bound(monkeypatch: pytest.MonkeyPatch):
    # A warm-mode process flushes after the caller has its result; a hung send must not keep it.
    monkeypatch.setattr(background, "MAX_FOREGROUND_WAIT_S", 0.2)
    release = threading.Event()
    background.defer()
    background.run(lambda: release.wait(timeout=5), name="hung-run")
    background.start(lambda: release.wait(timeout=5), name="hung-start")

    started = time.monotonic()
    background.flush()
    release.set()

    assert time.monotonic() - started < 1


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
