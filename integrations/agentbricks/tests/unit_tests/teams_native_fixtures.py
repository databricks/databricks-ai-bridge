"""Drive the same member lifecycle through both optional framework adapters."""

import threading

from template_history_fixtures import SessionStoreTransport

from databricks_agentkit.teams import MemberState, Persona, TeamRuntime, TurnFinished


async def exercise_history(monkeypatch, adapter, factory, durable):
    loop_thread = threading.current_thread()
    clients = []

    def create_client(_):
        client = SessionStoreTransport()
        clients.append((threading.current_thread(), client))
        return client

    monkeypatch.setattr(adapter, "SessionStoreClient", create_client)
    monkeypatch.setenv("AGENT_SESSION_STORE", "unrelated")
    monkeypatch.setenv("AGENT_MEMORY_STORE", "unrelated")

    async def state(invocation, agent):
        return MemberState(agent.id, session_store="explicit" if durable else None)

    async def main(ctx, turn):
        first = await ctx.spawn("worker", "first private task")
        assert await ctx.wait(timeout=5) == TurnFinished(first, first.turn_id, "completed", "one")
        second = await ctx.spawn("worker", "second private task")
        assert await ctx.wait(timeout=5) == TurnFinished(second, second.turn_id, "completed", "two")
        receipt = await ctx.send(first, {"next": 42})
        reply = await ctx.wait(timeout=5)
        assert reply.agent == first and reply.result == "three"
        return first, second, receipt

    worker = Persona("Check facts", factory.for_child())
    runtime = TeamRuntime(personas={"worker": worker}, state=state)
    async with runtime.open() as team:
        first, second, receipt = await team.run(main=main, prompt="private parent task")
    expected = (first, second) if durable else ()
    for (thread, client), agent in zip(clients, expected, strict=True):
        assert thread is not loop_thread
        assert set(client.items) == {agent.id}
        assert client.sessions[agent.id].actor_id == agent.id
        assert client.sessions[agent.id].session_store_name == "explicit"
    return receipt
