"""Exercise the public Teams API without a model or workspace."""

import asyncio
from dataclasses import replace

import pytest

from databricks_agentkit.teams import (
    AgentRef,
    CommunicationBackend,
    Envelope,
    InMemoryCommunication,
    Receipt,
    TeamError,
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
