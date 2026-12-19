"""DurableInvocationExecutor claims, runs and stops durable attempts over a scripted store."""

import asyncio
import logging
from typing import Any, cast

import pytest
from durable_loop_fakes import Gate, LoopClock, Script, ScriptedDurableStore, until

from databricks_agentkit.runtime.durability.execution import DurableInvocationExecutor
from databricks_agentkit.runtime.types import Invocation, InvocationStatus

_HEARTBEAT_SECONDS = 1.0
_STALE_SECONDS = 3.0
_SCAN_SECONDS = 2.0


class _RecordingExecution:
    """Stands in for the agent's attempt execution, which these tests don't exercise."""

    def __init__(self) -> None:
        self.started: list[str] = []
        self.cancelled: list[str] = []
        self.release = asyncio.Event()
        self.blocking: set[str] = set()

    async def run(self, claimed: Invocation) -> None:
        self.started.append(claimed.invocation_id)
        if claimed.invocation_id in self.blocking:
            try:
                await self.release.wait()
            except asyncio.CancelledError:
                self.cancelled.append(claimed.invocation_id)
                raise


def _invocation(
    invocation_id: str,
    status: InvocationStatus = InvocationStatus.QUEUED,
    *,
    attempt: int = 0,
    session_id: str | None = None,
) -> Invocation:
    return Invocation(invocation_id, status, attempt, {"input": invocation_id}, None, session_id)


def _executor(
    store: ScriptedDurableStore,
    execution: _RecordingExecution,
    *,
    heartbeat_seconds: float = _HEARTBEAT_SECONDS,
    stale_seconds: float = _STALE_SECONDS,
) -> DurableInvocationExecutor:
    return DurableInvocationExecutor(
        cast(Any, execution),
        runtime_store=cast(Any, store),
        recovery_enabled=lambda: False,
        heartbeat_seconds=heartbeat_seconds,
        stale_seconds=stale_seconds,
        scan_seconds=_SCAN_SECONDS,
    )


async def _stop(executor: DurableInvocationExecutor) -> None:
    await asyncio.wait_for(executor.stop(), timeout=5)


@pytest.mark.parametrize("stale_seconds", [_HEARTBEAT_SECONDS, _HEARTBEAT_SECONDS - 0.5])
def test_a_stale_threshold_not_above_the_heartbeat_interval_is_rejected(
    stale_seconds: float,
) -> None:
    with pytest.raises(ValueError, match="stale_seconds must be greater than heartbeat_seconds"):
        _executor(ScriptedDurableStore(), _RecordingExecution(), stale_seconds=stale_seconds)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status",
    [InvocationStatus.ACTIVE, InvocationStatus.COMPLETED, InvocationStatus.FAILED],
)
async def test_ensure_scheduled_ignores_an_invocation_that_is_not_queued(
    status: InvocationStatus,
) -> None:
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    executor = _executor(store, execution)

    executor.ensure_scheduled(_invocation("a", status, attempt=1))
    for _ in range(10):
        await asyncio.sleep(0)

    assert store.claim.calls == []
    assert executor._tasks == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "logged"),
    [(RuntimeError("store down"), True), (None, False)],
    ids=["claim-error", "not-claimable"],
)
async def test_a_claim_that_fails_or_is_refused_never_runs_the_invocation(
    caplog: pytest.LogCaptureFixture, answer: Any, logged: bool
) -> None:
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    store.claim = Script(answer)
    executor = _executor(store, execution)

    with caplog.at_level(logging.ERROR):
        executor.ensure_scheduled(_invocation("a"))
        await until(lambda: not executor._tasks)

    assert store.claim.calls == [("a",)]
    assert execution.started == []
    assert store.heartbeat.calls == []
    messages = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert messages == (["Failed to claim durable invocation: a"] if logged else [])


@pytest.mark.asyncio
async def test_a_failed_queued_scan_is_logged_and_the_next_scan_still_schedules_work(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = LoopClock.install(monkeypatch)
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    store.queued_invocation_ids = Script(RuntimeError("store down"), ["q1"])
    store.claim = Script(_invocation("q1", InvocationStatus.ACTIVE, attempt=1))
    store.heartbeat = Script(True)
    executor = _executor(store, execution)

    with caplog.at_level(logging.ERROR):
        await executor.start()
        try:
            await until(lambda: execution.started == ["q1"] and not executor._tasks)
            await until(lambda: len(store.queued_invocation_ids.calls) == 3)
        finally:
            await _stop(executor)

    assert store.claim.calls == [("q1",)]
    assert clock.delays.count(_SCAN_SECONDS) == 2
    assert store.stale_invocation_ids.calls == []
    messages = [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]
    assert messages == ["Databricks durable runtime queued invocation scan failed"]


@pytest.mark.asyncio
async def test_a_refused_recovery_claim_is_not_repeated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    LoopClock.install(monkeypatch)
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    refused = Gate(None)
    store.claim_recoverable = Script(refused)
    store.claim = Script(_invocation("a", InvocationStatus.ACTIVE, attempt=1, session_id="s"))
    store.heartbeat = Script(True)
    store.get = Script(_invocation("b", session_id="s"))
    executor = _executor(store, execution)
    try:
        executor.ensure_recovery_scheduled("b")
        await until(lambda: len(store.claim_recoverable.calls) == 1)
        recovery = executor._tasks["b"]

        # A's session handoff finds b queued while b's recovery claim is still deciding.
        executor.ensure_scheduled(_invocation("a", session_id="s"))
        await until(
            lambda: store.get.calls == [(("session_id", "s"),)] and "a" not in executor._tasks
        )
        assert executor._claim_retries == {"b"}
        # Today's behavior, not a contract: the handoff's retry request is dropped once b's recovery
        # attempt ends, so b waits for the next queued scan.
        # TODO: assert b's first-attempt claim runs right after once a retry requested while a
        # recovery attempt is in flight is rescheduled (open draft PR #859 does this).

        refused.open()
        await until(recovery.done)

        assert store.claim_recoverable.calls == [("b", _STALE_SECONDS)]
        assert execution.started == ["a"]
    finally:
        await _stop(executor)


@pytest.mark.asyncio
async def test_a_second_schedule_of_a_running_invocation_starts_no_second_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    LoopClock.install(monkeypatch)
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    execution.blocking.add("a")
    store.claim = Script(_invocation("a", InvocationStatus.ACTIVE, attempt=1))
    store.heartbeat = Script(True)
    executor = _executor(store, execution)
    try:
        executor.ensure_scheduled(_invocation("a"))
        await until(lambda: execution.started == ["a"])
        running = executor._tasks["a"]

        executor.ensure_scheduled(_invocation("a"))
        executor.ensure_recovery_scheduled("a")
        for _ in range(10):
            await asyncio.sleep(0)

        assert executor._tasks == {"a": running}
        assert store.claim.calls == [("a",)]
        assert store.claim_recoverable.calls == []
        assert execution.started == ["a"]
    finally:
        await _stop(executor)


@pytest.mark.asyncio
async def test_stop_cancels_in_flight_attempts_their_heartbeats_and_the_scanner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    LoopClock.install(monkeypatch)
    store, execution = ScriptedDurableStore(), _RecordingExecution()
    execution.blocking.update({"a", "b"})
    store.claim = Script(
        _invocation("a", InvocationStatus.ACTIVE, attempt=3),
        _invocation("b", InvocationStatus.ACTIVE, attempt=1),
    )
    store.heartbeat = Script(True, True)
    executor = _executor(store, execution)
    await executor.start()
    executor.ensure_scheduled(_invocation("a"))
    executor.ensure_scheduled(_invocation("b"))
    await until(lambda: len(store.heartbeat.calls) == 4)

    await _stop(executor)

    assert sorted(execution.cancelled) == ["a", "b"]
    assert sorted(store.heartbeat.calls) == [("a", 3), ("a", 3), ("b", 1), ("b", 1)]
    assert store.heartbeat.cancelled == 2
    assert store.queued_invocation_ids.cancelled == 1
    assert executor._tasks == {}
    assert executor._queued_scanner is None
    assert executor._claim_retries == set()
