"""Run best-effort reporting work, such as usage uploads, without holding up the command's result.

Work runs in a daemon thread that the process waits on for at most `MAX_FOREGROUND_WAIT_S`, so an
unavailable endpoint cannot hold it open: `run` waits right away, `start` waits at exit so the work
overlaps the rest of the command. Warm mode calls `defer()`: `run` work is queued, and `flush()` runs
it after the caller already has its exit code. `start` work still starts at once, because it can
depend on state the command holds while it runs, such as free connections in an HTTP pool.
"""

from __future__ import annotations

import atexit
import threading
import time
from collections.abc import Callable
from typing import Any

MAX_FOREGROUND_WAIT_S = 2.0

_deferred: list[Callable[[], Any]] | None = None
_started: list[threading.Thread] = []
_lock = threading.Lock()


def run(work: Callable[[], Any], *, name: str) -> None:
    """Run `work` now with a bounded wait, or queue it if `defer()` was called."""
    if _deferred is not None:
        _deferred.append(work)
        return
    worker = threading.Thread(target=_quietly, args=(work,), name=name, daemon=True)
    worker.start()
    worker.join(MAX_FOREGROUND_WAIT_S)


def start(work: Callable[[], Any], *, name: str) -> None:
    """Start `work` now, and wait for it, bounded, at exit or in `flush()` after `defer()`."""
    worker = threading.Thread(target=_quietly, args=(work,), name=name, daemon=True)
    with _lock:
        if not _started and _deferred is None:
            atexit.register(_wait_for_started)
        _started.append(worker)
    worker.start()


def _wait_for_started() -> None:
    deadline = time.monotonic() + MAX_FOREGROUND_WAIT_S
    with _lock:
        workers = list(_started)
    for worker in workers:
        worker.join(max(0.0, deadline - time.monotonic()))


def defer() -> None:
    """Queue work until `flush()`, instead of running it before the command returns."""
    global _deferred
    _deferred = []


def flush() -> None:
    """Run the queued work and finish started work, waiting at most `MAX_FOREGROUND_WAIT_S` in all."""
    global _deferred
    queued, _deferred = _deferred or [], None

    def run_queued() -> None:
        for work in queued:
            _quietly(work)

    worker = threading.Thread(target=run_queued, name="deferred-reporting", daemon=True)
    with _lock:
        _started.append(worker)
    worker.start()
    _wait_for_started()


def _quietly(work: Callable[[], Any]) -> None:
    try:
        work()
    except Exception:  # Reporting is best effort and never changes the command's result.
        pass
