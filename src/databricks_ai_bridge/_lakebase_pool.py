from __future__ import annotations

import asyncio
import re
import time
from concurrent.futures import Future
from threading import Event, Thread
from typing import Any, Coroutine, TypeVar

Result = TypeVar("Result")


class SyncLoop:
    def __init__(self) -> None:
        self.loop = asyncio.new_event_loop()
        self.closed = False
        ready = Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            ready.set()
            self.loop.run_forever()
            self.loop.close()

        self.thread = Thread(target=run, name="lakebase-sync-pool", daemon=True)
        self.thread.start()
        ready.wait()

    def submit(self, coroutine: Coroutine[Any, Any, Result]) -> Future[Result]:
        if self.closed:
            coroutine.close()
            raise RuntimeError("Lakebase pool is closed")
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop)

    def run(self, coroutine: Coroutine[Any, Any, Result]) -> Result:
        return self.submit(coroutine).result()

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()


class SyncConnection:
    def __init__(self, connection: Any, loop: SyncLoop) -> None:
        self._connection = connection
        self._loop = loop

    def execute(self, statement: Any, parameters: Any = None) -> Any:
        return self._loop.run(self._connection.execute(statement, parameters))

    def exec_driver_sql(self, statement: str, parameters: Any = None) -> Any:
        return self._loop.run(self._connection.exec_driver_sql(statement, parameters))


def pool_options(options: dict[str, Any]) -> tuple[dict[str, Any], float, bool]:
    result = dict(options)
    minimum = result.pop("min_size", 1)
    maximum = result.pop("max_size", 10)
    timeout = result.pop("timeout", 30.0)
    max_idle = result.pop("max_idle", 600.0)
    max_lifetime = result.pop("max_lifetime", None)
    if maximum is None:
        maximum = minimum
    if minimum < 0 or maximum < max(minimum, 1):
        raise ValueError("max_size must be positive and at least min_size")
    if max_idle <= 0:
        raise ValueError("max_idle must be positive")
    if "pool_size" in result or "max_overflow" in result:
        raise TypeError("Use min_size and max_size instead of pool_size and max_overflow")
    result["pool_size"] = max(minimum, 1)
    result["max_overflow"] = maximum - result["pool_size"]
    result["pool_timeout"] = timeout
    if max_lifetime is not None:
        if max_lifetime <= 0:
            raise ValueError("max_lifetime must be positive")
        if "pool_recycle" in result:
            raise TypeError("Use max_lifetime or pool_recycle, not both")
        result["pool_recycle"] = min(max_lifetime, 14 * 60)
    supported = {
        "pool_size",
        "max_overflow",
        "pool_timeout",
        "pool_recycle",
        "pool_pre_ping",
        "connect_args",
        "echo",
    }
    unknown = sorted(set(result) - supported)
    if unknown:
        raise TypeError(f"Unsupported Lakebase pool options: {', '.join(unknown)}")
    return result, max_idle, minimum == 0


def configure_idle_timeout(engine: Any, max_idle: float, close_on_checkin: bool) -> None:
    from sqlalchemy import event
    from sqlalchemy.exc import DisconnectionError

    @event.listens_for(engine.sync_engine, "checkin")
    def record_checkin(connection: Any, record: Any) -> None:
        if close_on_checkin:
            record.invalidate()
        else:
            record.info["lakebase_last_checkin"] = time.monotonic()

    @event.listens_for(engine.sync_engine, "checkout")
    def expire_idle(connection: Any, record: Any, proxy: Any) -> None:
        last_checkin = record.info.get("lakebase_last_checkin")
        if last_checkin is not None and time.monotonic() - last_checkin >= max_idle:
            raise DisconnectionError("Lakebase connection exceeded max_idle")


def prepare_driver_sql(statement: str, params: tuple | dict | None) -> tuple[str, tuple]:
    if params is None:
        return statement, ()
    positional = isinstance(params, tuple)
    result: list[str] = []
    values: list[Any] = []
    index = 0
    while index < len(statement):
        char = statement[index]
        if char in ("'", '"'):
            escape_string = (
                char == "'"
                and index > 0
                and statement[index - 1] in "eE"
                and (
                    index == 1
                    or not (statement[index - 2].isalnum() or statement[index - 2] in "_$")
                )
            )
            end = index + 1
            while end < len(statement):
                if statement[end] == char:
                    if end + 1 < len(statement) and statement[end + 1] == char:
                        end += 2
                        continue
                    end += 1
                    break
                if escape_string and statement[end] == "\\" and end + 1 < len(statement):
                    end += 2
                else:
                    end += 1
            result.append(statement[index:end])
            index = end
            continue
        if statement.startswith("--", index):
            end = statement.find("\n", index)
            end = len(statement) if end < 0 else end
            result.append(statement[index:end])
            index = end
            continue
        if statement.startswith("/*", index):
            end = index + 2
            depth = 1
            while end < len(statement) and depth:
                if statement.startswith("/*", end):
                    depth += 1
                    end += 2
                elif statement.startswith("*/", end):
                    depth -= 1
                    end += 2
                else:
                    end += 1
            if depth:
                raise ValueError("Unterminated SQL comment")
            result.append(statement[index:end])
            index = end
            continue
        if char == "$":
            match = re.match(r"\$[A-Za-z_][A-Za-z_0-9]*\$|\$\$", statement[index:])
            if match:
                delimiter = match.group()
                end = statement.find(delimiter, index + len(delimiter))
                if end < 0:
                    raise ValueError("Unterminated dollar-quoted SQL string")
                end += len(delimiter)
                result.append(statement[index:end])
                index = end
                continue
        if char == "%" and statement.startswith("%%", index):
            result.append("%")
            index += 2
            continue
        if char == "%" and statement.startswith("%s", index):
            if not positional:
                raise ValueError("Positional SQL placeholders require tuple parameters")
            if len(values) >= len(params):
                raise ValueError("Not enough SQL parameters")
            values.append(params[len(values)])
            result.append(f"${len(values)}")
            index += 2
            continue
        if char == "%" and statement.startswith("%(", index):
            end = statement.find(")s", index + 2)
            if end < 0 or not isinstance(params, dict):
                raise ValueError("Named SQL placeholders require dictionary parameters")
            name = statement[index + 2 : end]
            values.append(params[name])
            result.append(f"${len(values)}")
            index = end + 2
            continue
        result.append(char)
        index += 1
    if positional and len(values) != len(params):
        raise ValueError("SQL parameter count does not match placeholders")
    return "".join(result), tuple(values)
