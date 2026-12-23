"""Invocation-scoped scheduling. All state transitions run on one asyncio loop."""

from __future__ import annotations

import asyncio
import math
from collections import deque
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from contextvars import Context
from dataclasses import dataclass, field
from typing import Any
from uuid import uuid4

from databricks_agentkit.runtime.execution import copy_json_value
from databricks_agentkit.runtime.types import JsonValue

from ._communication import (
    CommunicationBackend,
    InMemoryCommunication,
    _CommittedSend,
    _UncertainSend,
)
from ._types import (
    AgentRef,
    DeliveryFailed,
    Envelope,
    Event,
    MemberState,
    Persona,
    Receipt,
    RecoveryHooks,
    RoutePolicy,
    Runner,
    StateProvider,
    TeamError,
    Timeout,
    Turn,
    TurnFinished,
)


class TeamRuntime:
    """Configuration shared by independent invocations on one event loop."""

    def __init__(
        self,
        *,
        personas: Mapping[str, Persona],
        main_prompt: str = "",
        state: StateProvider | None = None,
        communication: CommunicationBackend | None = None,
        routes: RoutePolicy | None = None,
        recovery: RecoveryHooks | None = None,
        max_concurrency: int = 4,
        max_launches: int = 16,
        max_followups: int = 64,
        max_messages: int = 256,
        max_inbox: int = 64,
        timeout: float = 300,
    ) -> None:
        if "main" in personas:
            raise ValueError("The name 'main' is reserved")
        if max_concurrency < 1 or max_inbox < 1 or timeout <= 0 or not math.isfinite(timeout):
            raise ValueError("Concurrency, inbox size and timeout must be positive and finite")
        if min(max_launches, max_followups, max_messages) < 0:
            raise ValueError("Team budgets must be nonnegative")
        self.personas = dict(personas)
        self.main_prompt = main_prompt
        self.state = state
        self.communication = (
            communication if communication is not None else InMemoryCommunication(max_inbox)
        )
        self.routes = routes
        self.recovery = recovery
        self.max_concurrency = max_concurrency
        self.max_launches = max_launches
        self.max_followups = max_followups
        self.max_messages = max_messages
        self.max_inbox = (
            min(max_inbox, self.communication.max_inbox)
            if isinstance(self.communication, InMemoryCommunication)
            else max_inbox
        )
        self.timeout = timeout

    @asynccontextmanager
    async def open(self, invocation: Any = None) -> AsyncIterator[TeamRun]:
        """Open one attempt. Only the trusted state provider receives the invocation."""
        team = TeamRun(self, invocation)
        try:
            yield team
        except BaseException:
            await team._close(preserve_error=True)
            raise
        else:
            await team._close()


@dataclass
class _Member:
    ref: AgentRef
    runner: Runner | None = None
    state: MemberState | None = None
    writer: asyncio.Task[Any] | None = None
    receiver: asyncio.Task[None] | None = None
    turn_id: str | None = None
    closed: bool = False
    admission: asyncio.Lock = field(default_factory=asyncio.Lock)
    pending: dict[str, Envelope] = field(default_factory=dict)
    accepted: asyncio.Queue[Envelope] = field(default_factory=asyncio.Queue)
    events: deque[Event] = field(default_factory=deque)
    ready: asyncio.Event = field(default_factory=asyncio.Event)

    def notify(self, event: Event) -> None:
        self.events.append(event)
        self.ready.set()


class _Context:
    def __init__(self, team: TeamRun, member: _Member, state: MemberState) -> None:
        self._team = team
        self._member = member
        self._active = True
        self.me = member.ref
        self.main = team._main.ref
        self.state = state
        self.prompt = (
            team._config.main_prompt
            if member is team._main
            else team._config.personas[self.me.persona].prompt
        )
        self._holding_slot = True

    def _check(self) -> None:
        if self._member.closed or not self._active:
            raise TeamError("Turn closed")

    def _owner(self) -> None:
        self._check()
        if self._member is not self._team._main:
            raise TeamError("Only the main agent can spawn or cancel")

    async def spawn(self, persona: str, task: str) -> AgentRef:
        self._owner()
        return self._team._spawn(persona, task)

    async def cancel(self, target: AgentRef) -> None:
        self._owner()
        member = self._team._lookup(target)
        if member is self._team._main:
            raise TeamError("Cannot cancel the main agent")
        self._team._stop(member)

    def _allowed(self, recipient: _Member) -> bool:
        if recipient is self._member or recipient.closed:
            return False
        if self._member is self._team._main or recipient is self._team._main:
            return True
        routes = self._team._config.routes
        return routes is not None and routes(self._member.ref, recipient.ref)

    async def list_agents(self) -> list[AgentRef]:
        self._check()
        return [m.ref for m in self._team._members.values() if self._allowed(m)]

    async def send(
        self, target: AgentRef, body: JsonValue, *, in_reply_to: str | None = None
    ) -> Receipt:
        self._check()
        recipient = self._team._lookup(target)
        async with recipient.admission:
            self._check()
            if not self._allowed(recipient):
                raise TeamError("Route forbidden or closed")
            envelope = Envelope(
                target.run_id,
                target.attempt_id,
                uuid4().hex,
                self._member.ref,
                recipient.ref,
                copy_json_value(body, "message"),
                in_reply_to,
            )
            return await self._team._send(recipient, envelope)

    async def wait(self, *, timeout: float) -> Event:
        self._check()
        if timeout < 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be finite and nonnegative")
        if not self._holding_slot:
            raise TeamError("Already waiting")
        member = self._member
        if not member.events:
            if not timeout:
                return Timeout()
            member.ready.clear()
            self._holding_slot = False
            self._team._slots.release()
            try:
                await asyncio.wait_for(member.ready.wait(), timeout)
            except asyncio.TimeoutError:
                return Timeout()
            finally:
                if not member.closed and self._active:
                    await self._team._slots.acquire()
                    self._holding_slot = True
            self._check()
        event = member.events.popleft()
        if isinstance(event, Envelope):
            del member.pending[event.id]
        return event


class TeamRun:
    """One use of a runtime. Outcomes and undelivered receipts remain inspectable after exit."""

    def __init__(self, config: TeamRuntime, invocation: Any) -> None:
        self._config = config
        self._invocation = invocation
        self._members: dict[str, _Member] = {}
        self._slots = asyncio.Semaphore(config.max_concurrency)
        self._cleanup: asyncio.Task[BaseException | None] | None = None
        self._main_error: TeamError | None = None
        self._messages = 0
        self._followups = 0
        self.run_id = getattr(invocation, "invocation_id", None) or uuid4().hex
        self.attempt_id = uuid4().hex
        self._main = self._new_member("main")
        self.outcomes: list[TurnFinished] = []
        self.delivery_failures: list[DeliveryFailed] = []

    def _new_member(self, persona: str) -> _Member:
        ref = AgentRef(uuid4().hex, persona, uuid4().hex, self.run_id, self.attempt_id)
        member = _Member(ref, turn_id=ref.turn_id)
        self._members[ref.id] = member
        return member

    def _lookup(self, ref: AgentRef) -> _Member:
        member = self._members.get(ref.id)
        if member is None or member.ref != ref or member.closed:
            raise TeamError("Unknown, stale or closed agent")
        return member

    async def run(self, *, main: Runner, prompt: str) -> Any:
        """Run the parent once and fence all children before returning its result."""
        parent = self._main
        if self._cleanup is not None or parent.writer is not None:
            raise TeamError("Team run already used")
        parent.runner = main
        parent.writer = asyncio.create_task(self._invoke(parent, Turn(parent.ref.turn_id, prompt)))
        try:
            done, _ = await asyncio.wait([parent.writer], timeout=self._config.timeout)
            if not done:
                raise asyncio.TimeoutError("Team deadline expired")
            if self._main_error is not None:
                raise self._main_error
            result = parent.writer.result()
        except BaseException:
            await self._close(preserve_error=True)
            raise
        await self._close()
        return result

    def _spawn(self, persona: str, task: str) -> AgentRef:
        if persona not in self._config.personas:
            raise TeamError("Unknown persona")
        if len(self._members) - 1 >= self._config.max_launches:
            raise TeamError("Launch budget exhausted")
        member = self._new_member(persona)
        member.writer = Context().run(
            asyncio.create_task, self._child(member, Turn(member.ref.turn_id, task))
        )
        return member.ref

    async def _send(self, member: _Member, message: Envelope) -> Receipt:
        if len(member.pending) >= self._config.max_inbox:
            raise TeamError("Inbox full")
        if self._messages >= self._config.max_messages:
            raise TeamError("Message budget exhausted")
        if member.writer is None and self._followups >= self._config.max_followups:
            raise TeamError("Follow-up budget exhausted")
        self._messages += 1
        cancellation = None
        try:
            receipt = await self._config.communication.send(message)
        except (Exception, asyncio.CancelledError) as exc:
            cause = exc.__cause__
            if not isinstance(exc, asyncio.CancelledError) or not isinstance(cause, _CommittedSend):
                self._messages -= 1
                if isinstance(exc, _UncertainSend) or isinstance(cause, _UncertainSend):
                    self._transport_failure(member, "Send outcome unknown")
                raise
            receipt = cause.receipt
            cancellation = exc
        if receipt.id != message.id:
            reason = "Transport returned a different message ID"
            self._transport_failure(member, reason)
            raise TeamError(reason)
        if member.closed:
            self._failed(message, "Recipient closed during admission")
        else:
            member.pending[message.id] = message
            member.accepted.put_nowait(message)
            if member.receiver is None:
                member.receiver = Context().run(lambda: asyncio.create_task(self._receive(member)))
        if cancellation is not None:
            raise cancellation
        return receipt

    async def _receive(self, member: _Member) -> None:
        try:
            while not member.closed:
                expected = await member.accepted.get()
                message = await self._config.communication.receive(member.ref.id)
                if member.closed:
                    return
                if message != expected:
                    raise TeamError("Unexpected transport envelope")
                member.notify(message)
                self._schedule(member)
        except Exception:
            self._transport_failure(member, "Transport failed")

    def _transport_failure(self, member: _Member, reason: str) -> None:
        if member is self._main and not member.closed:
            self._main_error = TeamError(reason)
        self._stop(member, reason)

    def _schedule(self, member: _Member) -> None:
        # Admission and the transition to idle never yield between checking and assigning a writer.
        if member.closed or member.writer is not None:
            return
        if not any(isinstance(event, Envelope) for event in member.events):
            return
        if self._followups >= self._config.max_followups:
            self._stop(member, "Follow-up budget exhausted")
            return
        self._followups += 1
        member.turn_id = uuid4().hex
        member.writer = Context().run(
            asyncio.create_task, self._child(member, Turn(member.turn_id, None))
        )

    async def _invoke(self, member: _Member, turn: Turn) -> Any:
        # An eager task factory could otherwise finish the turn before its writer is registered.
        await asyncio.sleep(0)
        await self._slots.acquire()
        context = None
        try:
            if member.state is None:
                provider = self._config.state
                member.state = (
                    await provider(self._invocation, member.ref)
                    if provider is not None
                    else MemberState(uuid4().hex)
                )
            if member.state.memory_store is not None and member.state.memory_scope is None:
                member.state.memory_scope = member.ref.id
            if member.closed:
                raise TeamError("Agent closed")
            if member.runner is None:
                member.runner = self._config.personas[member.ref.persona].runner(member.state)
            context = _Context(self, member, member.state)
            if turn.task is None:
                messages = tuple(e for e in member.events if isinstance(e, Envelope))
                turn = Turn(turn.id, None, messages)
            if member is not self._main and self._config.recovery:
                await self._config.recovery.before_turn(member.ref, turn, member.state)
                context._check()
            for message in turn.messages:
                member.events.remove(message)
                del member.pending[message.id]
            return await member.runner(context, turn)
        finally:
            if context is not None:
                context._active = False
            if member is self._main:
                for peer in self._members.values():
                    self._stop(peer)
            if context is None or context._holding_slot:
                self._slots.release()

    async def _child(self, member: _Member, turn: Turn) -> None:
        try:
            result = await self._invoke(member, turn)
            outcome = TurnFinished(member.ref, turn.id, "completed", result)
        except asyncio.CancelledError:
            self._stop(member)
            return
        except Exception:
            outcome = TurnFinished(member.ref, turn.id, "failed")
        if member.closed:
            return
        if self._config.recovery:
            try:
                await self._config.recovery.after_turn(outcome)
            except asyncio.CancelledError:
                self._stop(member)
                return
            except Exception:
                outcome = TurnFinished(member.ref, turn.id, "failed")
        if member.closed:
            return
        self._record(outcome)
        member.writer = None
        member.turn_id = None
        if outcome.status == "failed":
            self._stop(member, "Turn failed")
        else:
            self._schedule(member)

    def _record(self, outcome: TurnFinished) -> None:
        self.outcomes.append(outcome)
        if not self._main.closed:
            self._main.notify(outcome)

    def _failed(self, message: Envelope, reason: str) -> None:
        event = DeliveryFailed(message.id, message.recipient, reason)
        self.delivery_failures.append(event)
        sender = self._members[message.sender.id]
        if not sender.closed:
            sender.notify(event)

    def _stop(self, member: _Member, reason: str = "Agent closed") -> None:
        if member.closed:
            return
        member.closed = True
        if member is not self._main and member.turn_id is not None:
            self._record(TurnFinished(member.ref, member.turn_id, "cancelled"))
        for task in (member.writer, member.receiver):
            if task is not None and task is not asyncio.current_task():
                task.cancel()
        for message in member.pending.values():
            self._failed(message, reason)
        member.pending.clear()
        member.events.clear()
        while not member.accepted.empty():
            member.accepted.get_nowait()

    async def _close(self, *, preserve_error: bool = False) -> None:
        first = self._cleanup is None
        if self._cleanup is None:
            for member in self._members.values():
                self._stop(member)
            self._cleanup = asyncio.create_task(self._join_and_release())
        cancellation = None
        # Even repeated caller cancellation must let runners finish their own finally blocks.
        while not self._cleanup.done():
            try:
                await asyncio.shield(self._cleanup)
            except asyncio.CancelledError as exc:
                cancellation = exc
        if cancellation is not None:
            raise cancellation
        error = self._cleanup.result()
        if first and error is not None and not preserve_error:
            raise error

    async def _join_and_release(self) -> BaseException | None:
        tasks = [
            task
            for member in self._members.values()
            for task in (member.receiver, member.writer)
            if task is not None
        ]
        await asyncio.gather(*tasks, return_exceptions=True)
        close_member = getattr(self._config.communication, "close_member", None)
        if close_member is None:
            return None
        results = await asyncio.gather(
            *(close_member(key) for key in self._members), return_exceptions=True
        )
        return next((result for result in results if isinstance(result, BaseException)), None)
