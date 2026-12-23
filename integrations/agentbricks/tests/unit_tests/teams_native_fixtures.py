"""Drive the same member lifecycle through both optional framework adapters."""

from template_history_fixtures import SessionStoreTransport

from databricks_agentkit.teams import MemberState, Persona, TeamRuntime, TurnFinished


async def exercise_history(monkeypatch, adapter, factory, durable):
    transport = SessionStoreTransport()
    monkeypatch.setattr(adapter, "SessionStoreClient", lambda _: transport)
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
    assert set(transport.items) == ({first.id, second.id} if durable else set())
    assert all(s.session_store_name == "explicit" for s in transport.sessions.values())
    return receipt
