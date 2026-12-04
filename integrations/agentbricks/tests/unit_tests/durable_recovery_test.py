"""RecoveryScheduler scans for stale work only when recovery is on and survives scan errors."""

import asyncio
import logging
from typing import Any, cast

import pytest
from durable_loop_fakes import LoopClock, Script, ScriptedDurableStore, until

from databricks_agentkit.runtime.durability.recovery import RecoveryScheduler

_STALE_SECONDS = 30.0
_SCAN_SECONDS = 5.0


class _RecordingTarget:
    def __init__(self) -> None:
        self.scheduled: list[str] = []

    def ensure_recovery_scheduled(self, invocation_id: str) -> None:
        self.scheduled.append(invocation_id)


def _scheduler(
    store: ScriptedDurableStore, target: _RecordingTarget, scan_seconds: float = _SCAN_SECONDS
) -> RecoveryScheduler:
    return RecoveryScheduler(
        target,
        runtime_store=cast(Any, store),
        stale_seconds=_STALE_SECONDS,
        scan_seconds=scan_seconds,
    )


@pytest.mark.parametrize("scan_seconds", [0, -1.0])
def test_a_non_positive_scan_interval_is_rejected(scan_seconds: float) -> None:
    with pytest.raises(ValueError, match="scan_seconds must be positive"):
        _scheduler(ScriptedDurableStore(), _RecordingTarget(), scan_seconds)


@pytest.mark.asyncio
async def test_each_scan_schedules_every_stale_invocation_for_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = LoopClock.install(monkeypatch)
    store, target = ScriptedDurableStore(), _RecordingTarget()
    store.stale_invocation_ids = Script(["a", "b"], [], ["c"])
    scheduler = _scheduler(store, target)

    scheduler.start(recover=True)
    try:
        await until(lambda: len(store.stale_invocation_ids.calls) == 4)
    finally:
        await asyncio.wait_for(scheduler.stop(), timeout=5)

    assert target.scheduled == ["a", "b", "c"]
    assert store.stale_invocation_ids.calls == [(_STALE_SECONDS,)] * 4
    assert clock.delays == [_SCAN_SECONDS] * 3


@pytest.mark.asyncio
async def test_a_failed_scan_is_logged_and_the_next_scan_still_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = LoopClock.install(monkeypatch)
    store, target = ScriptedDurableStore(), _RecordingTarget()
    store.stale_invocation_ids = Script(RuntimeError("store down"), ["a"])
    scheduler = _scheduler(store, target)

    with caplog.at_level(logging.ERROR):
        scheduler.start(recover=True)
        try:
            await until(lambda: len(store.stale_invocation_ids.calls) == 3)
        finally:
            await asyncio.wait_for(scheduler.stop(), timeout=5)

    assert target.scheduled == ["a"]
    assert clock.delays == [_SCAN_SECONDS] * 2
    errors = [record for record in caplog.records if record.levelno == logging.ERROR]
    assert [record.getMessage() for record in errors] == [
        "Databricks durable runtime recovery scan failed"
    ]


@pytest.mark.asyncio
async def test_starting_without_recovery_never_scans() -> None:
    store, target = ScriptedDurableStore(), _RecordingTarget()
    scheduler = _scheduler(store, target)

    scheduler.start(recover=False)
    for _ in range(10):
        await asyncio.sleep(0)
    await asyncio.wait_for(scheduler.stop(), timeout=5)

    assert scheduler._scanner is None
    assert store.stale_invocation_ids.calls == []
    assert target.scheduled == []


@pytest.mark.asyncio
async def test_stop_cancels_an_in_flight_scan_and_a_second_stop_does_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    LoopClock.install(monkeypatch)
    store, target = ScriptedDurableStore(), _RecordingTarget()
    scheduler = _scheduler(store, target)
    scheduler.start(recover=True)
    await until(lambda: len(store.stale_invocation_ids.calls) == 1)
    scanner = scheduler._scanner
    assert scanner is not None

    await asyncio.wait_for(scheduler.stop(), timeout=5)
    await asyncio.wait_for(scheduler.stop(), timeout=5)

    assert scanner.cancelled()
    assert scheduler._scanner is None
    assert store.stale_invocation_ids.cancelled == 1
    assert target.scheduled == []
