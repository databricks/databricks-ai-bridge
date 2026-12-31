"""Contracts shared by Agent Bricks Runtime, stores, and agent applications.

The runtime returns :class:`Invocation` snapshots and ordered :class:`InvocationEvent` records.
An executor receives an :class:`InvocationAttemptContext` for attempt fencing and event emission.
``DurableAgentServer`` adapts that lower-level context into :class:`InvocationContext` for functions
registered with ``@app.invoke`` and ``@app.recover``.

All request, response, and event payloads use the recursive ``JsonValue`` / ``JsonObject`` aliases,
so Runtime Store values can be stored consistently by in-memory and Lakebase implementations.
"""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, TypeAlias

if TYPE_CHECKING:
    from databricks_agentkit.runtime.auth import RequestAuthContext

JsonValue: TypeAlias = None | bool | int | float | str | list["JsonValue"] | dict[str, "JsonValue"]
JsonObject = dict[str, JsonValue]
InvocationEventEmitter = Callable[[JsonObject], Awaitable[int]]


class InvocationStatus(str, Enum):
    """Lifecycle states stored by Agent Bricks Runtime."""

    QUEUED = "QUEUED"
    ACTIVE = "ACTIVE"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass(frozen=True)
class Invocation:
    """A Runtime Store snapshot for one idempotent invocation and its owning attempt."""

    invocation_id: str
    status: InvocationStatus
    attempt: int
    request: JsonValue
    response: JsonValue
    session_id: str | None = None
    session_sequence_number: int | None = None  # Immutable acceptance order, not an event cursor.
    worker_id: str | None = None  # Submitting worker while queued; executing worker while active.
    recovery_affinity: str | None = None

    @property
    def is_terminal(self) -> bool:
        """Whether this invocation can no longer transition or emit events."""
        return self.status in {
            InvocationStatus.COMPLETED,
            InvocationStatus.FAILED,
        }


@dataclass(frozen=True)
class InvocationEvent:
    """One persisted event emitted by an invocation attempt."""

    sequence_number: int
    invocation_id: str
    attempt: int
    event: JsonObject


@dataclass(frozen=True)
class InvocationAttemptContext:
    """Attempt metadata and event emission passed to the runtime's executor function."""

    invocation_id: str
    attempt: int
    _emit: InvocationEventEmitter | None = field(default=None, repr=False, compare=False)
    session_id: str | None = None

    @property
    def is_recovery(self) -> bool:
        """Whether this is a replacement attempt after an earlier worker stopped heartbeating."""
        return self.attempt > 1

    async def emit(self, event: JsonObject) -> int:
        """Persist an ordered event and return its replay cursor."""
        if self._emit is None:
            raise RuntimeError("event emission is not available for this invocation context")
        return await self._emit(event)


InvocationExecutorFn = Callable[[JsonValue, InvocationAttemptContext], Awaitable[JsonValue]]


@dataclass(frozen=True)
class InvocationContext:
    """Invocation/session metadata and event emission for a decorated agent function.

    ``session_id`` is ``None`` for a session-less invocation.

    ``caller_id`` is an opaque, stable identifier for the signed-in Databricks Apps
    principal within this workspace and app. Request-user invocations provide it
    automatically. App-auth invocations opt in with ``DurableAgentServer(bind_caller_id=True)``
    or by enabling caller scope on Apps.
    It is ``None`` locally and when the original invocation has no trusted caller binding,
    including recovery of older invocations. It grants no access to user credentials.
    When ``caller_scoped`` is true the runtime has already scoped the session and invocation
    to this caller. Use the caller ID as the actor, including during recovery.
    """

    invocation_id: str
    session_id: str | None
    attempt: int
    _attempt_context: InvocationAttemptContext = field(repr=False, compare=False)
    request_auth: "RequestAuthContext | None" = field(default=None, repr=False, compare=False)
    caller_id: str | None = field(default=None, repr=False)
    caller_scoped: bool = False

    @property
    def is_recovery(self) -> bool:
        """Whether ``@app.recover`` is handling a replacement attempt."""
        return self.attempt > 1

    async def emit(self, event: JsonObject) -> int:
        """Persist an ordered application event and return its replay cursor."""
        return await self._attempt_context.emit(event)


InvocationHook = Callable[[JsonValue, InvocationContext], Awaitable[JsonValue]]


class InvocationConflictError(ValueError):
    """Raised when an invocation ID is reused with a different request or session."""


class InvocationNotFoundError(LookupError):
    """Raised when waiting for an unknown invocation ID."""


class InvocationFailedError(RuntimeError):
    """Raised when an invocation reaches the failed state."""
