"""Unit tests for the local deploy record and the server-state classifier behind `deployments wait`."""

from __future__ import annotations

import errno
import json
import os
import pathlib
import sys
import threading
import time
import types
from contextlib import nullcontext
from unittest import mock

import pytest

from databricks_agentbricks.clients.workspace_identity import WorkspaceIdentity
from databricks_agentbricks.reporting import Reporter
from databricks_agentbricks.services.deployment import deploy_state
from databricks_agentbricks.services.deployment.deploy_state import (
    DeployStateReporter,
    DeployStateTracker,
    classify_app,
)

_T0 = 1_800_000_000.0


def _tracker(*, background: bool = False, pid: int = 4242, now: list[float] | None = None):
    clock = now if now is not None else [_T0]
    return DeployStateTracker(
        result_payload=lambda result: {"deployment": result, "url": "https://agent.example"},
        background=background,
        pid=pid,
        clock=lambda: clock[0],
    )


def test_state_and_log_live_under_the_project_state_dir(tmp_path: pathlib.Path):
    assert deploy_state.state_path(tmp_path, "agent-bricks-x") == (
        tmp_path / ".agentbricks" / "deploy-agent-bricks-x.json"
    )
    assert deploy_state.log_path(tmp_path, "agent-bricks-x") == (
        tmp_path / ".agentbricks" / "deploy-agent-bricks-x.log"
    )


def test_tracker_records_each_phase_and_the_successful_result(tmp_path: pathlib.Path):
    clock = [_T0]
    tracker = _tracker(now=clock)
    path = deploy_state.state_path(tmp_path, "agent-bricks-x")

    tracker.start(tmp_path, "agent-bricks-x")
    started = deploy_state.read_state(path)
    assert started is not None
    assert started["status"] == "running"
    assert started["pid"] == 4242
    assert started["phase"] == deploy_state.STARTING_PHASE
    assert started["error"] is None
    assert started["log"] is None  # a foreground deploy writes no log

    clock[0] = _T0 + 30
    tracker.phase("Waiting for agent compute to start…")
    waiting = deploy_state.read_state(path)
    assert waiting is not None
    assert waiting["phase"] == "Waiting for agent compute to start"
    assert waiting["phase_started_at"] == deploy_state.timestamp(_T0 + 30)
    assert waiting["started_at"] == deploy_state.timestamp(_T0)

    tracker.succeeded("agent-bricks-x")
    done = deploy_state.read_state(path)
    assert done is not None
    assert done["status"] == "succeeded"
    assert done["result"] == {"deployment": "agent-bricks-x", "url": "https://agent.example"}
    # No temp file is left beside the record.
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_tracker_records_failure_and_ignores_phases_once_finished(tmp_path: pathlib.Path):
    tracker = _tracker()
    tracker.start(tmp_path, "agent-bricks-x")
    tracker.failed("Could not deploy 'agent-bricks-x'.")
    tracker.phase("Deleting Runtime Store…")  # a later, unrelated step

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert state["status"] == "failed"
    assert state["error"] == "Could not deploy 'agent-bricks-x'."
    assert state["phase"] == deploy_state.STARTING_PHASE


def test_unstarted_tracker_records_nothing(tmp_path: pathlib.Path):
    tracker = _tracker()
    tracker.phase("Reconciling Runtime Store…")
    tracker.succeeded("x")
    assert not (tmp_path / ".agentbricks").exists()


def test_background_child_inherits_the_parents_record(tmp_path: pathlib.Path):
    deploy_state.record_background_start(tmp_path, "agent-bricks-x", pid=4242, now=_T0)
    tracker = _tracker(background=True, pid=4242, now=[_T0 + 5])

    tracker.start(tmp_path, "agent-bricks-x")

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert state["started_at"] == deploy_state.timestamp(_T0)
    assert state["log"] == str(deploy_state.log_path(tmp_path, "agent-bricks-x"))


def test_workspace_identity_survives_handoff_phases_and_completion(tmp_path: pathlib.Path):
    workspace = WorkspaceIdentity("https://workspace.example", "123")
    deploy_state.record_background_start(
        tmp_path, "agent-bricks-x", pid=4242, now=_T0, workspace=workspace
    )
    tracker = _tracker(background=True, now=[_T0 + 5])
    tracker.start(tmp_path, "agent-bricks-x")
    tracker.phase("Reconciling Runtime Store…")
    path = deploy_state.state_path(tmp_path, "agent-bricks-x")
    state = deploy_state.read_state(path)
    assert state is not None
    assert state["workspace"] == {"host": workspace.host, "workspace_id": workspace.workspace_id}
    tracker.set_workspace(None)
    state = deploy_state.read_state(path)
    assert state is not None
    assert state["workspace"] is None
    tracker.set_workspace(workspace)
    tracker.succeeded("agent-bricks-x")
    state = deploy_state.read_state(path)
    assert state is not None
    assert state["workspace"] == {"host": workspace.host, "workspace_id": workspace.workspace_id}


def test_record_background_start_records_an_absolute_log_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "proj").mkdir()

    deploy_state.record_background_start(pathlib.Path("proj"), "agent-bricks-x", pid=4242, now=_T0)

    state = deploy_state.read_state(
        tmp_path / "proj" / ".agentbricks" / "deploy-agent-bricks-x.json"
    )
    assert state is not None
    assert state["log"] == str(tmp_path / "proj" / ".agentbricks" / "deploy-agent-bricks-x.log")


def test_record_background_start_does_not_overwrite_a_child_that_already_started(
    tmp_path: pathlib.Path,
):
    tracker = _tracker(background=True, pid=4242)
    tracker.start(tmp_path, "agent-bricks-x")
    tracker.phase("Reconciling Runtime Store…")

    deploy_state.record_background_start(tmp_path, "agent-bricks-x", pid=4242, now=_T0 + 1)

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert state["phase"] == "Reconciling Runtime Store"


_OPERATION = "0f8fad5b-d9cb-469f-a165-70867728950e"
_OTHER_OPERATION = "7c9e6679-7425-40de-944b-e07fc1f90ae7"


def _live_record(tmp_path: pathlib.Path, *, operation_id: str = _OTHER_OPERATION) -> dict:
    record = {
        "operation_id": operation_id,
        "pid": os.getppid(),  # a live process that isn't this one
        "status": "running",
        "started_at": deploy_state.timestamp(_T0),
        "phase_started_at": deploy_state.timestamp(time.time()),
    }
    deploy_state.write_state(deploy_state.state_path(tmp_path, "agent-bricks-x"), record)
    return record


def _claimer(**kwargs) -> DeployStateTracker:
    return DeployStateTracker(result_payload=lambda result: {}, **kwargs)


def test_claim_refuses_another_live_deploy_and_writes_nothing(tmp_path: pathlib.Path):
    record = _live_record(tmp_path)

    running = _claimer(pid=os.getpid(), operation_id=_OPERATION).claim(tmp_path, "agent-bricks-x")

    assert running == record
    assert deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x")) == record


def test_second_claim_is_refused_once_the_first_holds_the_record(tmp_path: pathlib.Path):
    first = _claimer(pid=os.getppid(), operation_id=_OPERATION)
    second = _claimer(pid=os.getpid(), operation_id=_OTHER_OPERATION)

    assert first.claim(tmp_path, "agent-bricks-x") is None
    running = second.claim(tmp_path, "agent-bricks-x")

    assert running is not None
    assert running["pid"] == os.getppid()


def test_background_child_claims_the_record_its_parent_claimed_for_it(tmp_path: pathlib.Path):
    _live_record(tmp_path, operation_id=_OPERATION)
    child = _claimer(background=True, pid=os.getpid(), operation_id=_OPERATION)

    assert child.claim(tmp_path, "agent-bricks-x") is None

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert (state["pid"], state["operation_id"]) == (os.getpid(), _OPERATION)
    assert state["started_at"] == deploy_state.timestamp(_T0)
    assert state["log"] == str(deploy_state.log_path(tmp_path, "agent-bricks-x"))


def test_release_puts_back_the_record_the_claim_replaced(tmp_path: pathlib.Path):
    path = deploy_state.state_path(tmp_path, "agent-bricks-x")
    finished = {"pid": 7, "status": "succeeded", "result": {"url": "https://agent.example"}}
    deploy_state.write_state(path, finished)
    tracker = _claimer(pid=os.getpid())

    assert tracker.claim(tmp_path, "agent-bricks-x") is None
    tracker.release()

    assert deploy_state.read_state(path) == finished


def test_release_removes_a_claim_that_replaced_nothing(tmp_path: pathlib.Path):
    tracker = _claimer(pid=os.getpid())
    tracker.claim(tmp_path, "agent-bricks-x")

    tracker.release()

    assert not deploy_state.state_path(tmp_path, "agent-bricks-x").exists()


def test_release_keeps_a_record_another_process_wrote_since(tmp_path: pathlib.Path):
    tracker = _claimer(pid=os.getpid(), operation_id=_OPERATION)
    tracker.claim(tmp_path, "agent-bricks-x")
    deploy_state.record_background_start(
        tmp_path, "agent-bricks-x", pid=4242, now=_T0, operation_id=_OPERATION
    )

    tracker.release()

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert state["pid"] == 4242


def test_background_child_records_its_own_preflight_failure(tmp_path: pathlib.Path):
    _live_record(tmp_path, operation_id=_OPERATION)
    child = _claimer(background=True, pid=os.getpid(), operation_id=_OPERATION)
    child.claim(tmp_path, "agent-bricks-x")

    child.release("app.yaml has a placeholder command")

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert (state["status"], state["error"]) == ("failed", "app.yaml has a placeholder command")


def test_claim_waits_for_a_claim_in_progress_and_then_sees_it(tmp_path: pathlib.Path):
    path = deploy_state.state_path(tmp_path, "agent-bricks-x")
    results: list = []
    claimer = threading.Thread(
        target=lambda: results.append(_claimer(pid=os.getpid()).claim(tmp_path, "agent-bricks-x"))
    )

    with deploy_state._claim_lock(path):
        claimer.start()
        claimer.join(timeout=0.3)
        assert claimer.is_alive()  # blocked on the lock, so it hasn't checked the record yet
        record = _live_record(tmp_path)
    claimer.join(timeout=5)

    assert results == [record]


def test_claim_refuses_another_deploy_in_the_same_process(tmp_path: pathlib.Path):
    first = _claimer(pid=os.getpid(), operation_id=_OPERATION)
    second = _claimer(pid=os.getpid(), operation_id=_OTHER_OPERATION)

    assert first.claim(tmp_path, "agent-bricks-x") is None
    running = second.claim(tmp_path, "agent-bricks-x")

    assert running is not None
    assert running["operation_id"] == _OPERATION


def test_claim_goes_ahead_where_files_cannot_be_locked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(deploy_state, "_lock_exclusive", lambda handle: False)

    assert _claimer(pid=os.getpid()).claim(tmp_path, "agent-bricks-x") is None


def test_claim_lock_on_windows_locks_and_unlocks_the_first_byte(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[tuple[int, int, int]] = []

    def locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append((mode, nbytes, os.lseek(fd, 0, os.SEEK_CUR)))

    fake = types.SimpleNamespace(LK_LOCK=1, LK_UNLCK=0, locking=locking)
    monkeypatch.setattr(deploy_state.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake)

    with deploy_state._claim_lock(deploy_state.state_path(tmp_path, "agent-bricks-x")):
        assert calls == [(fake.LK_LOCK, 1, 0)]
    assert calls == [(fake.LK_LOCK, 1, 0), (fake.LK_UNLCK, 1, 0)]


def test_claim_lock_on_windows_waits_out_a_lock_another_process_holds(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    held = [getattr(errno, "EDEADLOCK", errno.EDEADLK), errno.EACCES]
    calls: list[int] = []

    def locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append(mode)
        if mode == fake.LK_LOCK and held:
            raise OSError(held.pop(0), "locking violation")

    fake = types.SimpleNamespace(LK_LOCK=1, LK_UNLCK=0, locking=locking)
    monkeypatch.setattr(deploy_state.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake)

    with deploy_state._claim_lock(deploy_state.state_path(tmp_path, "agent-bricks-x")):
        assert calls == [fake.LK_LOCK] * 3
    assert calls == [fake.LK_LOCK] * 3 + [fake.LK_UNLCK]


def test_claim_lock_on_windows_goes_ahead_unlocked_where_files_cannot_be_locked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
):
    calls: list[int] = []

    def locking(fd: int, mode: int, nbytes: int) -> None:
        calls.append(mode)
        raise OSError(errno.EINVAL, "invalid argument")

    fake = types.SimpleNamespace(LK_LOCK=1, LK_UNLCK=0, locking=locking)
    monkeypatch.setattr(deploy_state.sys, "platform", "win32")
    monkeypatch.setitem(sys.modules, "msvcrt", fake)

    with deploy_state._claim_lock(deploy_state.state_path(tmp_path, "agent-bricks-x")):
        assert calls == [fake.LK_LOCK]
    assert calls == [fake.LK_LOCK]


def test_claim_is_not_blocked_by_a_leftover_lock_file(tmp_path: pathlib.Path):
    lock = tmp_path / ".agentbricks" / "deploy-agent-bricks-x.json.lock"
    lock.parent.mkdir(parents=True)
    lock.touch()

    assert _claimer(pid=os.getpid()).claim(tmp_path, "agent-bricks-x") is None


def test_atomic_write_cleans_up_when_serialization_fails(tmp_path: pathlib.Path):
    path = tmp_path / ".agentbricks" / "deploy-x.json"
    deploy_state.write_state(path, {"status": "running"})

    with mock.patch.object(deploy_state.json, "dump", side_effect=RuntimeError("boom")):
        with pytest.raises(RuntimeError):
            deploy_state.write_state(path, {"status": "succeeded"})

    assert json.loads(path.read_text()) == {"status": "running"}
    assert [p.name for p in path.parent.iterdir()] == [path.name]


def test_state_reporter_records_phases_and_delegates(tmp_path: pathlib.Path):
    inner = mock.Mock(spec=Reporter)
    inner.progress.return_value = nullcontext()
    inner.status.return_value = nullcontext()
    tracker = _tracker()
    tracker.start(tmp_path, "agent-bricks-x")
    reporter = DeployStateReporter(inner, tracker)

    with reporter.progress("Deploying the agent source…"):
        pass
    reporter.note("App is busy (another operation in progress); retrying in 5s…")
    reporter.echo("out", add_newline=False)

    state = deploy_state.read_state(deploy_state.state_path(tmp_path, "agent-bricks-x"))
    assert state is not None
    assert state["phase"] == "Deploying the agent source"
    inner.progress.assert_called_once_with("Deploying the agent source…", done_message=None)
    inner.note.assert_called_once()
    inner.echo.assert_called_once_with("out", add_newline=False)


def test_pid_alive():
    assert deploy_state.pid_alive(os.getpid()) is True
    assert deploy_state.pid_alive(None) is False
    assert deploy_state.pid_alive(0) is False
    with mock.patch.object(deploy_state.os, "kill", side_effect=ProcessLookupError):
        assert deploy_state.pid_alive(12345) is False
    with mock.patch.object(deploy_state.os, "kill", side_effect=PermissionError):
        assert deploy_state.pid_alive(12345) is True


def test_pid_alive_on_windows_queries_the_process_instead_of_signaling_it():
    # On Windows, signal 0 is CTRL_C_EVENT, so os.kill must never be used as the probe.
    with (
        mock.patch.object(deploy_state.os, "name", "nt"),
        mock.patch.object(deploy_state.os, "kill") as kill,
        mock.patch.object(deploy_state, "_windows_pid_alive", return_value=True) as query,
    ):
        assert deploy_state.pid_alive(12345) is True
    kill.assert_not_called()
    query.assert_called_once_with(12345)


def _running(**overrides):
    state = {
        "pid": 99,
        "status": "running",
        "phase": "Deploying the agent source",
        "started_at": deploy_state.timestamp(_T0),
        "phase_started_at": deploy_state.timestamp(_T0),
        "error": None,
    }
    state.update(overrides)
    return state


def test_running_record_with_dead_pid_counts_as_failed():
    resolved = deploy_state.resolve_state(_running(), now=_T0 + 10, is_alive=lambda pid: False)
    assert resolved["status"] == "failed"
    assert resolved["error"] == "deploy process exited unexpectedly"


def test_running_record_that_has_not_moved_for_too_long_is_stale():
    now = _T0 + deploy_state.STALE_AFTER_S + 1
    resolved = deploy_state.resolve_state(_running(), now=now, is_alive=lambda pid: True)
    assert resolved["status"] == "failed"


def test_live_running_record_is_left_alone():
    state = _running()
    assert deploy_state.resolve_state(state, now=_T0 + 60, is_alive=lambda pid: True) == state


def test_running_deploy_excludes_the_caller_and_dead_processes(tmp_path: pathlib.Path):
    path = tmp_path / "deploy.json"
    deploy_state.write_state(path, _running(pid=99))

    live = deploy_state.running_deploy(path, now=_T0 + 1, is_alive=lambda pid: True, own_pid=1)
    assert live is not None and live["pid"] == 99
    assert (
        deploy_state.running_deploy(path, now=_T0 + 1, is_alive=lambda pid: True, own_pid=99)
        is None
    )
    assert (
        deploy_state.running_deploy(path, now=_T0 + 1, is_alive=lambda pid: False, own_pid=1)
        is None
    )
    assert deploy_state.running_deploy(tmp_path / "missing.json", now=_T0) is None


def test_log_tail_returns_the_last_lines(tmp_path: pathlib.Path):
    log = tmp_path / "deploy.log"
    log.write_text("".join(f"line {i}\n" for i in range(30)))

    assert deploy_state.log_tail(log) == [f"line {i}" for i in range(10, 30)]
    assert deploy_state.log_tail(tmp_path / "missing.log") == []
    assert deploy_state.log_tail(None) == []


# --- server-side classification -----------------------------------------------------------


def _app(compute="ACTIVE", *, pending=None, active=None, url="https://agent.example"):
    payload: dict = {"name": "agent-bricks-x", "url": url, "compute_status": {"state": compute}}
    if pending is not None:
        payload["pending_deployment"] = {"status": {"state": pending, "message": f"{pending} msg"}}
    if active is not None:
        payload["active_deployment"] = {"status": {"state": active, "message": f"{active} msg"}}
    return payload


@pytest.mark.parametrize(
    ("payload", "status", "phase"),
    [
        (_app("STARTING"), "running", "Waiting for agent compute to start"),
        (_app("ACTIVE", pending="IN_PROGRESS"), "running", "Deploying the agent source"),
        (_app("STARTING", pending="IN_PROGRESS"), "running", "Deploying the agent source"),
        (_app("ACTIVE", active="IN_PROGRESS"), "running", "Deploying the agent source"),
        (_app("ACTIVE", active="SUCCEEDED"), "succeeded", "Deployed"),
        (
            _app("ACTIVE", pending="FAILED", active="SUCCEEDED"),
            "failed",
            "Deploying the agent source",
        ),
        (_app("ACTIVE", active="FAILED"), "failed", "Deploying the agent source"),
        (_app("STOPPED", active="SUCCEEDED"), "failed", "Waiting for agent compute to start"),
        (_app("ERROR"), "failed", "Waiting for agent compute to start"),
        (_app("ACTIVE"), "failed", "Deploying the agent source"),
    ],
)
def test_classify_app(payload, status, phase):
    outcome = classify_app("agent-bricks-x", payload)
    assert (outcome.status, outcome.phase) == (status, phase)
    if status == "succeeded":
        assert outcome.url == "https://agent.example"
    if status == "failed":
        assert outcome.error


def test_classify_missing_app_as_failed():
    outcome = classify_app("agent-bricks-x", None)
    assert outcome.status == "failed"
    assert outcome.error == "Deployment 'agent-bricks-x' does not exist."


def test_classify_reads_camel_case_payloads():
    payload = {
        "computeStatus": {"state": "ACTIVE"},
        "activeDeployment": {"status": {"state": "SUCCEEDED"}},
        "url": "https://agent.example",
    }
    assert classify_app("agent-bricks-x", payload).status == "succeeded"


def test_classify_reports_the_failed_deployment_message():
    outcome = classify_app("agent-bricks-x", _app("ACTIVE", pending="FAILED"))
    assert outcome.message == "FAILED msg"
