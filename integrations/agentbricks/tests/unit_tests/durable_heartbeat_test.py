"""Heartbeat refreshes an attempt's lease until ownership ends, surviving store errors."""

import asyncio
import logging
from typing import Any, cast

import pytest
from durable_loop_fakes import LoopClock, Script, until

from databricks_agentkit.runtime.durability.heartbeat import Heartbeat

_SECONDS = 7.0


def _heartbeat(store_heartbeat: Script, seconds: float = _SECONDS) -> Heartbeat:
    store = cast(Any, type("Store", (), {"heartbeat": store_heartbeat})())
    return Heartbeat(
        runtime_store=store,
        invocation_id="invocation-1",
        attempt=2,
        heartbeat_seconds=seconds,
    )


def _task(heartbeat: Heartbeat) -> asyncio.Task[None]:
    task = heartbeat._task
    assert task is not None
    return task


@pytest.mark.parametrize("seconds", [0, -1.0])
def test_a_non_positive_interval_is_rejected(seconds: float) -> None:
    with pytest.raises(ValueError, match="heartbeat_seconds must be positive"):
        _heartbeat(Script(), seconds)


@pytest.mark.asyncio
async def test_the_loop_ends_once_the_store_reports_the_attempt_is_no_longer_owned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = LoopClock.install(monkeypatch)
    store_heartbeat = Script(True, True, False)

    async with _heartbeat(store_heartbeat) as heartbeat:
        await until(lambda: _task(heartbeat).done())
        assert _task(heartbeat).exception() is None

    assert store_heartbeat.calls == [("invocation-1", 2)] * 3
    assert clock.delays == [_SECONDS, _SECONDS]
    assert store_heartbeat.cancelled == 0


@pytest.mark.asyncio
async def test_a_store_error_is_logged_and_the_next_heartbeat_still_runs(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    clock = LoopClock.install(monkeypatch)
    store_heartbeat = Script(RuntimeError("store unavailable"), True, False)

    with caplog.at_level(logging.WARNING):
        async with _heartbeat(store_heartbeat) as heartbeat:
            await until(lambda: _task(heartbeat).done())

    assert store_heartbeat.calls == [("invocation-1", 2)] * 3
    assert clock.delays == [_SECONDS, _SECONDS]
    failures = [record for record in caplog.records if record.levelno == logging.WARNING]
    assert [record.getMessage() for record in failures] == [
        "Durable heartbeat failed: invocation-1 attempt=2"
    ]
    exc_info = failures[0].exc_info
    assert exc_info is not None and isinstance(exc_info[1], RuntimeError)


@pytest.mark.asyncio
async def test_leaving_the_context_cancels_a_running_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    LoopClock.install(monkeypatch)
    store_heartbeat = Script(True)

    heartbeat = await _heartbeat(store_heartbeat).__aenter__()
    await until(lambda: len(store_heartbeat.calls) == 2)
    task = _task(heartbeat)

    await asyncio.wait_for(heartbeat.__aexit__(None, None, None), timeout=5)

    assert task.cancelled()
    assert heartbeat._task is None
    assert store_heartbeat.cancelled == 1
    assert len(store_heartbeat.calls) == 2


@pytest.mark.asyncio
async def test_leaving_without_entering_does_nothing() -> None:
    store_heartbeat = Script()

    await _heartbeat(store_heartbeat).__aexit__(None, None, None)

    assert store_heartbeat.calls == []
