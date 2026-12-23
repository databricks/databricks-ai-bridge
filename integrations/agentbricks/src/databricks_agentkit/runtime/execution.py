"""Process-local scheduling and shared agent attempt execution."""

from __future__ import annotations

import asyncio
import copy
import json
import logging
from typing import Protocol, cast

from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.errors import describe_failure
from databricks_agentkit.runtime.store import RuntimeStore, SuspensionRuntimeStore
from databricks_agentkit.runtime.types import (
    Invocation,
    InvocationAttemptContext,
    InvocationExecutorFn,
    InvocationStatus,
    InvocationSuspension,
    JsonObject,
    JsonValue,
)

logger = logging.getLogger(__name__)

# A transient Runtime Store error (a dropped connection, a lock conflict) while committing a finished
# agent's response is retried with a short linear backoff before the attempt is recorded as failed.
_COMPLETE_ATTEMPTS = 3
_COMPLETE_RETRY_DELAY_SECONDS = 0.5


def copy_json_value(value: JsonValue, name: str) -> JsonValue:
    """Return a detached JSON value or reject a value that cannot be persisted."""
    try:
        return cast(JsonValue, json.loads(json.dumps(value, allow_nan=False)))
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be JSON serializable") from exc


def _copy_json_object(value: JsonObject, name: str) -> JsonObject:
    copied = copy_json_value(value, name)
    if not isinstance(copied, dict):
        raise TypeError(f"{name} must be a JSON object")
    return copied


def _describe(error: Exception) -> JsonValue:
    """Describe a failure, never letting a describe bug leave the invocation running."""
    try:
        return describe_failure(error).response()
    except Exception:
        logger.exception("Failed to describe invocation failure")
        return None


class InvocationExecutor(Protocol):
    """Schedule invocation attempts for one runtime process."""

    async def start(self) -> None:
        """Start any background scheduling owned by this executor."""
        ...

    async def stop(self) -> None:
        """Stop scheduled work and release executor resources."""
        ...

    def ensure_scheduled(self, state: Invocation) -> None:
        """Arrange for a newly accepted invocation to run on this process."""
        ...


class AttemptExecution:
    """Call the agent hook and commit one already-claimed attempt."""

    def __init__(self, execute_fn: InvocationExecutorFn, *, runtime_store: RuntimeStore) -> None:
        self._execute_fn = execute_fn
        self._runtime_store = runtime_store

    async def run(self, claimed: Invocation) -> None:
        invocation_id = claimed.invocation_id
        try:

            async def emit(event: JsonObject) -> int:
                sequence_number = await self._runtime_store.append_event(
                    invocation_id,
                    claimed.attempt,
                    _copy_json_object(event, "event"),
                )
                if sequence_number is None:
                    raise RuntimeError(
                        f"invocation {invocation_id!r} no longer owns attempt {claimed.attempt}"
                    )
                return sequence_number

            response = await self._execute_fn(
                copy.deepcopy(claimed.request),
                InvocationAttemptContext(
                    invocation_id=invocation_id,
                    attempt=claimed.attempt,
                    session_id=claimed.session_id,
                    continuation=copy.deepcopy(claimed.continuation),
                    _emit=emit,
                ),
            )
            if isinstance(response, InvocationSuspension):
                if not isinstance(self._runtime_store, SuspensionRuntimeStore):
                    raise TypeError("This Runtime Store does not support invocation suspension")
                continuation = _copy_json_object(response.continuation, "continuation")
                try:
                    suspended = await self._runtime_store.suspend(
                        invocation_id, claimed.attempt, continuation
                    )
                except asyncio.CancelledError:
                    raise
                except Exception:
                    # A write may have committed before its acknowledgment was lost. Failing the
                    # attempt here would turn a durable pause into a terminal failure.
                    logger.exception(
                        "Could not confirm invocation suspension: %s attempt=%d",
                        invocation_id,
                        claimed.attempt,
                    )
                    return
                if not suspended:
                    logger.info(
                        "Skipped suspension after Runtime Store ownership changed: %s attempt=%d",
                        invocation_id,
                        claimed.attempt,
                    )
                return
            response = copy_json_value(response, "executor response")
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception(
                "Invocation execution failed: %s attempt=%d",
                invocation_id,
                claimed.attempt,
            )
            await self._fail(claimed, error)
            return
        try:
            completed = await self._complete(claimed, response)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception(
                "Failed to persist invocation completion: %s attempt=%d",
                invocation_id,
                claimed.attempt,
            )
            await self._fail(claimed, error)
            return
        if not completed:
            logger.info(
                "Skipped completion after Runtime Store ownership changed: %s attempt=%d",
                invocation_id,
                claimed.attempt,
            )

    async def _complete(self, claimed: Invocation, response: JsonValue) -> bool:
        """Commit the agent's response, retrying store errors so a blip doesn't fail the agent's work.

        A retry after a commit that applied but reported an error matches no ACTIVE row and returns
        False. TypeError and ValueError mean the response can't be stored, so they aren't retried.
        """
        for try_number in range(1, _COMPLETE_ATTEMPTS + 1):
            try:
                return await self._runtime_store.complete(
                    claimed.invocation_id,
                    claimed.attempt,
                    response,
                )
            except (TypeError, ValueError):
                raise
            except Exception:
                if try_number == _COMPLETE_ATTEMPTS:
                    raise
                logger.warning(
                    "Retrying invocation completion after a Runtime Store error: %s attempt=%d",
                    claimed.invocation_id,
                    claimed.attempt,
                    exc_info=True,
                )
                await asyncio.sleep(_COMPLETE_RETRY_DELAY_SECONDS * try_number)
        raise AssertionError("unreachable")

    async def _fail(self, claimed: Invocation, error: Exception) -> None:
        try:
            failure_response: JsonValue
            if isinstance(error, AuthError):
                failure_response = {
                    "error": error.payload(),
                    "status_code": error.status_code,
                }
            else:
                failure_response = _describe(error)
            await self._runtime_store.fail(
                claimed.invocation_id,
                claimed.attempt,
                failure_response,
            )
        except Exception:
            logger.exception(
                "Failed to persist invocation failure: %s attempt=%d",
                claimed.invocation_id,
                claimed.attempt,
            )


class LocalInvocationExecutor(InvocationExecutor):
    """Run background invocations inside the current process without heartbeats."""

    def __init__(self, execution: AttemptExecution, *, runtime_store: RuntimeStore) -> None:
        self._execution = execution
        self._runtime_store = runtime_store
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._claim_retries: set[str] = set()

    async def start(self) -> None:
        pass

    async def stop(self) -> None:
        self._claim_retries.clear()
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    def ensure_scheduled(self, state: Invocation) -> None:
        if state.status != InvocationStatus.QUEUED:
            return
        self._schedule(state.invocation_id, retry_if_running=True)

    def _schedule(self, invocation_id: str, *, retry_if_running: bool) -> None:
        current = self._tasks.get(invocation_id)
        if current is not None and not current.done():
            if retry_if_running:
                self._claim_retries.add(invocation_id)
            return
        task = asyncio.create_task(
            self._run(invocation_id),
            name=f"invocation-{invocation_id}",
        )
        self._tasks[invocation_id] = task
        task.add_done_callback(lambda completed: self._discard_task(invocation_id, completed))

    async def _run(self, invocation_id: str) -> None:
        while True:
            try:
                claimed = await self._runtime_store.claim(invocation_id)
            except Exception:
                logger.exception("Failed to claim invocation: %s", invocation_id)
                claimed = None
            if claimed is not None:
                self._claim_retries.discard(invocation_id)
                break
            if invocation_id not in self._claim_retries:
                return
            self._claim_retries.remove(invocation_id)

        await self._execution.run(claimed)
        if claimed.session_id is not None:
            try:
                next_state = await self._runtime_store.get(session_id=claimed.session_id)
            except Exception:
                logger.exception("Failed session handoff after invocation: %s", invocation_id)
            else:
                if next_state is not None and next_state.status == InvocationStatus.QUEUED:
                    self._schedule(next_state.invocation_id, retry_if_running=True)

    def _discard_task(self, invocation_id: str, completed: asyncio.Task[None]) -> None:
        if self._tasks.get(invocation_id) is completed:
            self._tasks.pop(invocation_id, None)
            retry = invocation_id in self._claim_retries
            self._claim_retries.discard(invocation_id)
            if retry:
                self._schedule(invocation_id, retry_if_running=False)
        if not completed.cancelled():
            completed.exception()
