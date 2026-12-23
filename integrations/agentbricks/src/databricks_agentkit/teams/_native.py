"""Shared tool surface for native model runners. No framework dependencies."""

from __future__ import annotations

import asyncio
import json
import math
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

from ._types import (
    AgentContext,
    AgentRef,
    DeliveryFailed,
    Envelope,
    Event,
    MemberState,
    Runner,
    RunnerFactory,
    TeamError,
    Timeout,
    Turn,
    TurnFinished,
)


@dataclass(frozen=True)
class NativeRunnerFactory:
    """Build one runner per member, with a model-only default for other personas."""

    _build: RunnerFactory
    _child: Callable[[], NativeRunnerFactory]

    def __call__(self, state: MemberState) -> Runner:
        return self._build(state)

    def for_child(self) -> NativeRunnerFactory:
        """Reuse the model without the caller's tool grants or instructions."""
        return self._child()


def system_prompt(ctx: AgentContext, instructions: str | None) -> str:
    if ctx.me == ctx.main and instructions:
        return "\n\n".join(filter(None, (instructions, ctx.prompt)))
    return ctx.prompt


def _ref(agent: AgentRef) -> dict[str, str]:
    return {"id": agent.id, "persona": agent.persona, "turn_id": agent.turn_id}


def _event(event: Event) -> dict[str, Any]:
    if isinstance(event, Envelope):
        return {
            "type": "message",
            "id": event.id,
            "sender": _ref(event.sender),
            "body": event.body,
            "in_reply_to": event.in_reply_to,
        }
    if isinstance(event, TurnFinished):
        return {
            "type": "turn_finished",
            "agent": _ref(event.agent),
            "turn_id": event.turn_id,
            "status": event.status,
            "result": event.result,
        }
    if isinstance(event, DeliveryFailed):
        return {
            "type": "delivery_failed",
            "id": event.id,
            "recipient": _ref(event.recipient),
            "reason": event.reason,
        }
    return {"type": "timeout"}


def turn_input(turn: Turn) -> str:
    if turn.task is not None:
        return turn.task
    return json.dumps([_event(message) for message in turn.messages])


def team_tools(ctx: AgentContext) -> list[Callable[..., Awaitable[str]]]:
    """Rebind each turn so a follow-up never calls a closed context."""
    reader_done: asyncio.Future[None] | None = None

    async def resolve(target: str) -> AgentRef:
        for agent in await ctx.list_agents():
            if agent.id == target:
                return agent
        raise TeamError("Unknown or unavailable team member")

    async def team_spawn(persona: str, task: str) -> str:
        """Start a registered persona with a task. Wait separately for its result."""
        return json.dumps(_ref(await ctx.spawn(persona, task)))

    async def team_list_agents() -> str:
        """List the live members you can contact and their target IDs."""
        return json.dumps([_ref(agent) for agent in await ctx.list_agents()])

    async def team_send(target: str, body: str, in_reply_to: str | None = None) -> str:
        """Send text to a target ID. Pass the original message ID for replies. Returns a receipt."""
        receipt = await ctx.send(await resolve(target), body, in_reply_to=in_reply_to)
        return json.dumps({"id": receipt.id})

    async def team_wait(timeout: float) -> str:
        """Wait for one event. Timeout seconds include queueing for the reader. Zero polls."""
        nonlocal reader_done
        if timeout < 0 or not math.isfinite(timeout):
            raise ValueError("timeout must be finite and nonnegative")
        # Wait on the active reader without transferring ownership to a task that
        # could outlive a cancelled tool call. Only one reader can consume an event.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while reader_done is not None:
            if timeout <= 0:
                return json.dumps(_event(Timeout()))
            done, _ = await asyncio.wait({reader_done}, timeout=timeout)
            timeout = deadline - loop.time()
            if not done or timeout <= 0:
                return json.dumps(_event(Timeout()))
        reader_done = loop.create_future()
        try:
            event = await ctx.wait(timeout=timeout)
        finally:
            reader_done.set_result(None)
            reader_done = None
        payload = _event(event)
        try:
            return json.dumps(payload, allow_nan=False)
        except (TypeError, ValueError, OverflowError, RecursionError):
            if not isinstance(event, TurnFinished):
                raise
            # Custom runners may return arbitrary objects. Never expose their repr.
            del payload["result"]
            payload["error"] = {"code": "unsupported_result"}
            return json.dumps(payload, allow_nan=False)

    async def team_cancel(target: str) -> str:
        """Stop the member with this target ID and reject further work for it."""
        await ctx.cancel(await resolve(target))
        return "Cancelled"

    tools: list[Callable[..., Awaitable[str]]] = [team_list_agents, team_send, team_wait]
    if ctx.me == ctx.main:
        tools.extend([team_spawn, team_cancel])
    return tools


def member_tools(
    state: MemberState, tools: Sequence[Any], memory_tools: Callable[..., list[Any]]
) -> list[Any]:
    allowed = list(tools)
    if state.memory_store:
        if not state.memory_scope:
            raise ValueError("A memory store requires a member scope")
        allowed.extend(memory_tools(actor=state.memory_scope, store=state.memory_store))
    names = [tool.name for tool in allowed]
    if len(set(names)) != len(names) or any(name.startswith("team_") for name in names):
        raise ValueError("Tool names must be unique and may not use the team_ prefix")
    return allowed
