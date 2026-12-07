"""Deterministic stand-ins for the durable runtime's loop waits and Runtime Store calls.

The durable loops wait with ``asyncio.sleep`` between iterations. ``LoopClock`` records each wait
and returns at once, and ``Script`` answers each store call from a fixed list and then waits until
cancelled, so a test controls exactly how many iterations run without real time passing.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import pytest

_REAL_SLEEP = asyncio.sleep


class LoopClock:
    """Record every loop wait and return at once instead of sleeping."""

    def __init__(self) -> None:
        self.delays: list[float] = []

    @classmethod
    def install(cls, monkeypatch: pytest.MonkeyPatch) -> LoopClock:
        clock = cls()
        monkeypatch.setattr(asyncio, "sleep", clock.sleep)
        return clock

    async def sleep(self, delay: float, result: Any = None) -> Any:
        self.delays.append(delay)
        await _REAL_SLEEP(0)
        return result


async def until(predicate: Callable[[], bool], timeout: float = 5.0) -> None:
    """Yield to the event loop until ``predicate`` holds, failing after ``timeout`` seconds."""

    async def wait() -> None:
        while not predicate():
            await _REAL_SLEEP(0)

    await asyncio.wait_for(wait(), timeout)


class Gate:
    """An answer that waits for ``open()`` before it is returned."""

    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self._opened = asyncio.Event()

    def open(self) -> None:
        self._opened.set()

    async def wait(self) -> Any:
        await self._opened.wait()
        return self.answer


class Script:
    """Answer successive calls from a list; once it runs out, each further call waits until cancelled.

    An exception answer is raised and a ``Gate`` answer waits until it is opened. Each call is
    recorded as its positional arguments followed by ``(name, value)`` pairs for keyword arguments.
    """

    def __init__(self, *answers: Any) -> None:
        self.calls: list[tuple[Any, ...]] = []
        self.cancelled = 0
        self._answers = list(answers)

    async def __call__(self, *args: Any, **kwargs: Any) -> Any:
        self.calls.append((*args, *kwargs.items()))
        try:
            if not self._answers:
                await asyncio.Event().wait()
            answer = self._answers.pop(0)
            if isinstance(answer, Gate):
                answer = await answer.wait()
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        if isinstance(answer, BaseException):
            raise answer
        return answer


class ScriptedDurableStore:
    """The durable Runtime Store calls the executor, heartbeat and recovery loops make."""

    def __init__(self) -> None:
        self.queued_invocation_ids = Script()
        self.stale_invocation_ids = Script()
        self.claim = Script()
        self.claim_recoverable = Script()
        self.heartbeat = Script()
        self.get = Script()
