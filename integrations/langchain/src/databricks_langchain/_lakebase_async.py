from __future__ import annotations

import asyncio
import importlib
import time
from concurrent.futures import Future
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Coroutine, Protocol, TypeVar

from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

Result = TypeVar("Result")


class EngineProvider(Protocol):
    @property
    def engine(self) -> AsyncEngine: ...


class SyncLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        ready = Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            ready.set()
            self.loop.run_forever()
            self.loop.close()

        self.thread = Thread(target=run, name="databricks-langchain-lakebase", daemon=True)
        self.thread.start()
        ready.wait()

    def submit(self, coroutine: Coroutine[Any, Any, Result]) -> Future[Result]:
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def run(self, coroutine: Coroutine[Any, Any, Result]) -> Result:
        return self.submit(coroutine).result()

    def close(self) -> None:
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join()


def make_lakebase(**options: Any) -> AsyncLakebaseSQLAlchemy:
    try:
        importlib.import_module("asyncpg")
        importlib.import_module("sqlalchemy.ext.asyncio")
    except ImportError as error:
        raise ImportError(
            "Lakebase checkpoint and memory require databricks-langchain[memory]"
        ) from error
    pool_options = dict(options)
    min_size = pool_options.pop("min_size", 1)
    max_size = pool_options.pop("max_size", 10)
    timeout = pool_options.pop("timeout", None)
    max_idle = pool_options.pop("max_idle", 600.0)
    max_lifetime = pool_options.pop("max_lifetime", None)
    pool_size = max(min_size, 1)
    if max_size is None:
        max_size = min_size
    if min_size < 0 or max_size < pool_size:
        raise ValueError("max_size must be positive and at least min_size")
    if "pool_size" in pool_options or "max_overflow" in pool_options:
        raise TypeError("Use min_size and max_size instead of pool_size and max_overflow")
    pool_options["pool_size"] = pool_size
    pool_options["max_overflow"] = max_size - pool_size
    if timeout is not None:
        pool_options["pool_timeout"] = timeout
    if max_lifetime is not None:
        if max_lifetime <= 0:
            raise ValueError("max_lifetime must be positive")
        if "pool_recycle" in pool_options:
            raise TypeError("Use max_lifetime or pool_recycle, not both")
        pool_options["pool_recycle"] = min(max_lifetime, 14 * 60)
    if max_idle <= 0:
        raise ValueError("max_idle must be positive")
    supported = {
        "instance_name",
        "autoscaling_endpoint",
        "project",
        "branch",
        "workspace_client",
        "schema",
        "database",
        "username",
        "token_cache_duration_seconds",
        "pool_recycle",
        "pool_size",
        "max_overflow",
        "pool_timeout",
        "connect_args",
        "echo",
        "pool_pre_ping",
    }
    unknown = sorted(set(pool_options) - supported)
    if unknown:
        raise TypeError(f"Unsupported Lakebase pool options: {', '.join(unknown)}")
    lakebase = AsyncLakebaseSQLAlchemy(driver="asyncpg", **pool_options)
    _configure_idle_timeout(lakebase, max_idle, close_on_checkin=min_size == 0)
    return lakebase


def _configure_idle_timeout(
    lakebase: EngineProvider, max_idle: float, *, close_on_checkin: bool = False
) -> None:
    from sqlalchemy import event
    from sqlalchemy.exc import DisconnectionError

    @event.listens_for(lakebase.engine.sync_engine, "checkin")
    def record_checkin(connection: Any, record: Any) -> None:
        if close_on_checkin:
            record.invalidate()
        else:
            record.info["langchain_last_checkin"] = time.monotonic()

    @event.listens_for(lakebase.engine.sync_engine, "checkout")
    def expire_idle(connection: Any, record: Any, proxy: Any) -> None:
        last_checkin = record.info.get("langchain_last_checkin")
        if last_checkin is not None and time.monotonic() - last_checkin >= max_idle:
            raise DisconnectionError("Lakebase connection exceeded max_idle")
