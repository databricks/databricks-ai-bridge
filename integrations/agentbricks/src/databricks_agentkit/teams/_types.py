"""Contracts for a single invocation and its live team members."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeAlias

from databricks_agentkit.runtime.types import JsonValue

AgentId: TypeAlias = str


@dataclass(frozen=True)
class AgentRef:
    """A live member. turn_id always identifies its initial assignment."""

    id: AgentId
    persona: str
    turn_id: str
    run_id: str
    attempt_id: str


@dataclass(frozen=True)
class Envelope:
    """Agent input with routing metadata supplied by the runtime."""

    run_id: str
    attempt_id: str
    id: str
    sender: AgentRef
    recipient: AgentRef
    body: JsonValue
    in_reply_to: str | None = None


@dataclass(frozen=True)
class Receipt:
    """Acceptance of one message. A reply arrives separately."""

    id: str


@dataclass(frozen=True)
class Turn:
    """Initial assignment or a batch of inputs to an idle member."""

    id: str
    task: str | None
    messages: tuple[Envelope, ...] = ()


@dataclass(frozen=True)
class TurnFinished:
    agent: AgentRef
    turn_id: str
    status: Literal["completed", "failed", "cancelled"]
    result: Any = None


@dataclass(frozen=True)
class DeliveryFailed:
    """An accepted message could not be handed to the recipient."""

    id: str
    recipient: AgentRef
    reason: str


@dataclass(frozen=True)
class Timeout:
    """The caller's wait expired."""


Event: TypeAlias = Envelope | TurnFinished | DeliveryFailed | Timeout


class TeamError(RuntimeError):
    """The operation violates a route, capacity or lifecycle constraint."""


@dataclass
class MemberState:
    """Bindings for one member, retained across follow-up turns."""

    session_id: str
    history: list[Any] = field(default_factory=list)
    session_store: Any = None
    memory_store: Any = None
    memory_scope: str | None = None


class AgentContext(Protocol):
    """A runner's view of its own state and permitted operations."""

    @property
    def me(self) -> AgentRef: ...

    @property
    def main(self) -> AgentRef: ...

    @property
    def prompt(self) -> str: ...

    @property
    def state(self) -> MemberState: ...

    async def spawn(self, persona: str, task: str) -> AgentRef: ...

    async def send(
        self, target: AgentRef, body: JsonValue, *, in_reply_to: str | None = None
    ) -> Receipt: ...

    async def wait(self, *, timeout: float) -> Event: ...

    async def list_agents(self) -> list[AgentRef]: ...

    async def cancel(self, target: AgentRef) -> None: ...


Runner: TypeAlias = Callable[[AgentContext, Turn], Awaitable[Any]]
RunnerFactory: TypeAlias = Callable[[MemberState], Runner]
StateProvider: TypeAlias = Callable[[Any, AgentRef], Awaitable[MemberState]]
RoutePolicy: TypeAlias = Callable[[AgentRef, AgentRef], bool]


@dataclass(frozen=True)
class Persona:
    """The application supplies the instructions and constructs a runner per instance."""

    prompt: str
    runner: RunnerFactory
    when_to_use: str = ""


class RecoveryHooks(Protocol):
    """Parent-owned checkpoints. Persist only replay-safe inputs and committed results."""

    async def before_turn(self, agent: AgentRef, turn: Turn, state: MemberState) -> None: ...

    async def after_turn(self, outcome: TurnFinished) -> None: ...
