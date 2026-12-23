"""Exercise the public Teams API without a model or workspace."""

import asyncio
from dataclasses import replace

import pytest

from databricks_agentkit.teams import (
    AgentRef,
    CommunicationBackend,
    Envelope,
    InMemoryCommunication,
    Persona,
    Receipt,
    TeamError,
    TeamRuntime,
    Timeout,
    TurnFinished,
)


@pytest.mark.asyncio
async def test_transport_orders_and_bounds_each_inbox_independently() -> None:
    backend: CommunicationBackend = InMemoryCommunication(max_inbox=2)
    sender = AgentRef("1", "main", "a", "run", "attempt")
    peer = AgentRef("2", "worker", "b", "run", "attempt")
    one = Envelope("run", "attempt", "one", sender, peer, "first")
    two = replace(one, id="two", body="second")
    reply = replace(one, id="three", sender=peer, recipient=sender, in_reply_to="one")

    assert await backend.send(one) == Receipt("one")
    await backend.send(two)
    with pytest.raises(TeamError, match="Inbox full"):
        await backend.send(replace(one, id="overflow"))
    await backend.send(reply)
    assert await backend.receive(sender.id) == reply
    assert await backend.receive(peer.id) == one
    assert await backend.receive(peer.id) == two

    waiting = asyncio.create_task(backend.receive(peer.id))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    await backend.send(one)
    await backend.close_member(peer.id)
    await backend.send(two)
    assert await backend.receive(peer.id) == two


@pytest.mark.asyncio
async def test_progress_and_failure_are_separate_and_wait_timeout_does_not_cancel() -> None:
    sent = asyncio.Event()

    async def child(ctx, turn):
        await ctx.send(ctx.main, "progress")
        sent.set()
        raise ValueError("private details")

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        assert await ctx.wait(timeout=0) == Timeout()
        await sent.wait()
        events = [await ctx.wait(timeout=1) for _ in range(2)]
        assert TurnFinished(ref, ref.turn_id, "failed") in events
        assert any(
            isinstance(e, Envelope) and e.body == "progress" and e.sender == ref for e in events
        )
        assert await ctx.list_agents() == []

    async with TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, timeout=3
    ).open() as team:
        await team.run(main=main, prompt="go")
