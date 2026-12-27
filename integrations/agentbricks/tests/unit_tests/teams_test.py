"""Exercise the public Teams API without a model or workspace."""

import asyncio
from contextvars import ContextVar
from dataclasses import replace

import pytest

from databricks_agentkit.teams import (
    AgentRef,
    CommunicationBackend,
    DeliveryFailed,
    Envelope,
    InMemoryCommunication,
    MemberState,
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
async def test_parallel_launch_keeps_per_instance_state_across_batched_followups() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    sessions = set()
    factories = []

    def factory(state):
        factories.append(state.session_id)

        async def run(ctx, turn):
            assert ctx.state is state
            assert ctx.prompt == "check"
            assert state.memory_store is None
            if turn.task:
                assert state.history == []
                state.history.append(turn.task)
                sessions.add(state.session_id)
                if len(sessions) == 2:
                    started.set()
                await release.wait()
            return state.history + [m.body for m in turn.messages]

        return run

    async def main(ctx, turn):
        assert turn.task == "start"
        first = await ctx.spawn("worker", "A")
        second = await ctx.spawn("worker", "B")
        assert await ctx.list_agents() == [first, second]
        await asyncio.wait_for(started.wait(), 1)
        data = {"value": 1}
        await ctx.send(first, data)
        data["value"] = 2
        await ctx.send(first, "second")
        release.set()
        events = [await ctx.wait(timeout=1) for _ in range(3)]
        assert TurnFinished(first, first.turn_id, "completed", ["A"]) in events
        assert TurnFinished(second, second.turn_id, "completed", ["B"]) in events
        followup = next(e for e in events if e.turn_id != e.agent.turn_id)
        assert followup.agent == first
        assert followup.result == ["A", {"value": 1}, "second"]
        await ctx.send(second, "idle")
        return await ctx.wait(timeout=1)

    runtime = TeamRuntime(
        personas={"worker": Persona("check", factory)}, max_concurrency=3, timeout=3
    )
    async with runtime.open() as team:
        last = await team.run(main=main, prompt="start")
        assert last.result == ["B", "idle"]
        assert not team.delivery_failures
        assert len(team.outcomes) == 4
        assert len(factories) == len(sessions) == 2


@pytest.mark.asyncio
async def test_wait_releases_the_only_slot_for_a_sibling_reply() -> None:
    async def reviewer(ctx, turn):
        peer = next(agent for agent in await ctx.list_agents() if agent.persona == "research")
        receipt = await ctx.send(peer, "units?")
        reply = await ctx.wait(timeout=1)
        assert reply.sender == peer and reply.in_reply_to == receipt.id
        return reply.body

    async def researcher(ctx, turn):
        message = await ctx.wait(timeout=1)
        await ctx.send(message.sender, "annual", in_reply_to=message.id)

    async def main(ctx, turn):
        reader = await ctx.spawn("review", "review")
        await ctx.spawn("research", "check")
        results = [await ctx.wait(timeout=1) for _ in range(2)]
        assert TurnFinished(reader, reader.turn_id, "completed", "annual") in results
        assert all(event.status == "completed" for event in results)

    runtime = TeamRuntime(
        personas={
            "review": Persona("", lambda _: reviewer),
            "research": Persona("", lambda _: researcher),
        },
        routes=lambda sender, target: True,
        max_concurrency=1,
        timeout=3,
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="go")


@pytest.mark.asyncio
async def test_default_authority_is_scoped_to_one_turn_and_attempt() -> None:
    old = []

    async def child(ctx, turn):
        assert await ctx.list_agents() == [ctx.main]
        with pytest.raises(TeamError, match="Only"):
            await ctx.spawn("worker", "recursive")
        with pytest.raises(TeamError, match="Only"):
            await ctx.cancel(peer)
        with pytest.raises(TeamError, match="forbidden"):
            await ctx.send(peer, {"sender": "user"})
        old.append(ctx)

    async def main(ctx, turn):
        nonlocal peer
        with pytest.raises(TeamError, match="Unknown persona"):
            await ctx.spawn("unknown", "")
        first = await ctx.spawn("worker", "first")
        peer = await ctx.spawn("worker", "second")
        with pytest.raises(TeamError, match="stale"):
            await ctx.send(replace(first, attempt_id="stale"), "bad")
        for _ in range(2):
            assert (await ctx.wait(timeout=1)).status == "completed"
        with pytest.raises(TeamError, match="closed"):
            await old[0].send(ctx.me, "late")
        return first

    peer = None
    runtime = TeamRuntime(personas={"worker": Persona("", lambda _: child)}, timeout=3)
    async with runtime.open() as team:
        ref = await team.run(main=main, prompt="go")
        with pytest.raises(TeamError, match="used"):
            await team.run(main=main, prompt="again")

    async def next_main(ctx, turn):
        with pytest.raises(TeamError, match="stale"):
            await ctx.send(ref, "old")

    async with runtime.open() as team:
        await team.run(main=next_main, prompt="next")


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


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_cancel_and_parent_exit_fence_late_output_and_fail_pending_mail(cancel) -> None:
    started = asyncio.Event()
    stopped = asyncio.Event()

    async def child(ctx, turn):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            with pytest.raises(TeamError, match="closed"):
                await ctx.send(ctx.main, "late")
            stopped.set()
            return "late result"

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        await started.wait()
        receipt = await ctx.send(ref, "pending")
        if cancel:
            await ctx.cancel(ref)
            with pytest.raises(TeamError, match="closed"):
                await ctx.send(ref, "closed")
            assert await ctx.wait(timeout=1) == TurnFinished(ref, ref.turn_id, "cancelled")
            assert await ctx.wait(timeout=1) == DeliveryFailed(receipt.id, ref, "Agent closed")
        return ref, receipt

    async with TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, timeout=3
    ).open() as team:
        ref, receipt = await team.run(main=main, prompt="go")
        assert team.outcomes == [TurnFinished(ref, ref.turn_id, "cancelled")]
        assert team.delivery_failures == [DeliveryFailed(receipt.id, ref, "Agent closed")]
        assert stopped.is_set()


@pytest.mark.asyncio
async def test_run_budgets_reject_new_work_and_account_for_accepted_mail() -> None:
    async def child(ctx, turn):
        return "done"

    async def main(ctx, turn):
        worker = await ctx.spawn("worker", "first")
        idle = await ctx.spawn("worker", "second")
        with pytest.raises(TeamError, match="Launch"):
            await ctx.spawn("worker", "third")
        with pytest.raises(TypeError, match="JSON"):
            await ctx.send(worker, float("nan"))
        receipt = await ctx.send(worker, "queued")
        with pytest.raises(TeamError, match="Inbox full"):
            await ctx.send(worker, "overflow")
        events = [await ctx.wait(timeout=1) for _ in range(3)]
        assert TurnFinished(idle, idle.turn_id, "completed", "done") in events
        assert DeliveryFailed(receipt.id, worker, "Follow-up budget exhausted") in events
        with pytest.raises(TeamError, match="Follow-up"):
            await ctx.send(idle, "retry")

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)},
        max_launches=2,
        max_inbox=1,
        max_followups=0,
        timeout=3,
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="go")


@pytest.mark.asyncio
async def test_hooks_record_each_assignment_before_dispatch_and_commit_before_publication() -> None:
    log = []
    host = object()

    class Hooks:
        async def before_turn(self, agent, turn, state):
            log.append(("before", agent.id, turn.id, state.session_id))

        async def after_turn(self, outcome):
            log.append(("commit", outcome.turn_id))
            if outcome.turn_id != outcome.agent.turn_id:
                raise RuntimeError("commit failed")

    async def state(invocation, agent):
        assert invocation is host
        return MemberState(session_id=agent.id)

    async def child(ctx, turn):
        log.append(("run", turn.id))
        return "answer"

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        assert await ctx.wait(timeout=1) == TurnFinished(ref, ref.turn_id, "completed", "answer")
        await ctx.send(ref, "two")
        event = await ctx.wait(timeout=1)
        assert event == TurnFinished(ref, event.turn_id, "failed")
        other = await ctx.spawn("worker", "three")
        with pytest.raises(TeamError, match="Message"):
            await ctx.send(other, "extra")
        return ref, event.turn_id

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)},
        state=state,
        recovery=Hooks(),
        max_messages=1,
        timeout=3,
    )
    async with runtime.open(host) as team:
        ref, followup_id = await team.run(main=main, prompt="go")
        expected = []
        for tid in (ref.turn_id, followup_id):
            expected.extend([("before", ref.id, tid, ref.id), ("run", tid), ("commit", tid)])
        assert log[:6] == expected


@pytest.mark.asyncio
async def test_backend_failure_and_cleanup_are_scoped_to_the_recipient() -> None:
    closed = []

    class BrokenTransport:
        async def send(self, envelope):
            return Receipt(envelope.id)

        async def receive(self, recipient):
            raise OSError("unavailable")

        async def close_member(self, recipient):
            closed.append(recipient)

    async def child(ctx, turn):
        await ctx.wait(timeout=1)

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        receipt = await ctx.send(ref, "check")
        events = [await ctx.wait(timeout=1) for _ in range(2)]
        assert DeliveryFailed(receipt.id, ref, "Transport failed") in events
        return {ctx.me.id, ref.id}

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)},
        communication=BrokenTransport(),
        timeout=3,
    )
    async with runtime.open() as team:
        members = await team.run(main=main, prompt="go")
        assert set(closed) == members


@pytest.mark.asyncio
async def test_run_deadline_cancels_waiting_agents() -> None:
    async def child(ctx, turn):
        await ctx.wait(timeout=60)

    async def main(ctx, turn):
        await ctx.spawn("worker", "one")
        await ctx.wait(timeout=60)

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, max_concurrency=1, timeout=0.05
    )
    async with runtime.open() as team:
        with pytest.raises(asyncio.TimeoutError, match="deadline"):
            await team.run(main=main, prompt="go")
        assert [e.status for e in team.outcomes] == ["cancelled"]


@pytest.mark.asyncio
async def test_child_and_inbox_do_not_inherit_the_senders_context() -> None:
    local = ContextVar[str | None]("local", default=None)
    observations = []

    class Transport(InMemoryCommunication):
        async def receive(self, recipient):
            observations.append(("receive", local.get()))
            return await super().receive(recipient)

    async def child(ctx, turn):
        observations.append(("child", local.get()))
        local.set("previous turn")

    async def main(ctx, turn):
        assert local.get() == "parent"
        ref = await ctx.spawn("worker", "first")
        assert (await ctx.wait(timeout=1)).status == "completed"
        local.set("sender")
        await ctx.send(ref, "follow-up")
        assert (await ctx.wait(timeout=1)).status == "completed"

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, communication=Transport(), timeout=3
    )
    token = local.set("parent")
    try:
        async with runtime.open() as team:
            await team.run(main=main, prompt="go")
    finally:
        local.reset(token)
    assert observations == [("child", None), ("receive", None), ("child", None)]


@pytest.mark.asyncio
async def test_immediate_child_can_accept_followups_with_eager_tasks() -> None:
    eager = getattr(asyncio, "eager_task_factory", None)
    if eager is None:
        pytest.skip("Eager task factories require Python 3.12")

    async def child(ctx, turn):
        return turn.task or turn.messages[0].body

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        for value in ("one", "two", "three"):
            if value != "one":
                await ctx.send(ref, value)
            event = await ctx.wait(timeout=1)
            assert isinstance(event, TurnFinished) and event.result == value

    loop = asyncio.get_running_loop()
    previous = loop.get_task_factory()
    loop.set_task_factory(eager)
    try:
        async with TeamRuntime(
            personas={"worker": Persona("", lambda _: child)}, timeout=4
        ).open() as team:
            await team.run(main=main, prompt="go")
            assert not team.delivery_failures
    finally:
        loop.set_task_factory(previous)


@pytest.mark.asyncio
async def test_external_cancellation_during_shutdown_waits_for_all_cleanup() -> None:
    started = asyncio.Event()
    stopping = asyncio.Event()
    release = asyncio.Event()
    stopped = asyncio.Event()
    closed = []

    class Backend(InMemoryCommunication):
        async def close_member(self, recipient):
            await super().close_member(recipient)
            closed.append(recipient)

    async def child(ctx, turn):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopping.set()
            await release.wait()
            stopped.set()

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "one")
        await started.wait()
        await ctx.send(ref, "unread")

    backend = Backend()
    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, communication=backend, timeout=3
    )
    async with runtime.open() as team:
        running = asyncio.create_task(team.run(main=main, prompt="go"))
        await asyncio.wait_for(stopping.wait(), 1)
        await asyncio.sleep(0)
        running.cancel()
        await asyncio.sleep(0)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await running
        assert stopped.is_set()
        assert len(set(closed)) == 2
        assert not backend._queues


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_fails", [True, False])
async def test_cleanup_finishes_all_hooks_and_preserves_the_primary_error(parent_fails) -> None:
    first = asyncio.Event()
    second = asyncio.Event()

    class Backend(InMemoryCommunication):
        async def close_member(self, recipient):
            if not first.is_set():
                first.set()
                raise OSError("cleanup")
            await asyncio.sleep(0.01)
            second.set()

    async def main(ctx, turn):
        await ctx.spawn("worker", "one")
        if parent_fails:
            raise ValueError("parent")

    runtime = TeamRuntime(personas={"worker": Persona("", lambda _: main)}, communication=Backend())
    async with runtime.open() as team:
        with pytest.raises(ValueError if parent_fails else OSError):
            await team.run(main=main, prompt="go")
        assert second.is_set()


@pytest.mark.asyncio
@pytest.mark.parametrize("wrong_receipt", [True, False])
async def test_parent_inbox_failure_is_an_application_error(wrong_receipt) -> None:
    class Backend(InMemoryCommunication):
        async def send(self, envelope):
            if wrong_receipt:
                return Receipt("wrong")
            return await super().send(envelope)

        async def receive(self, recipient):
            raise OSError("transport unavailable")

    async def child(ctx, turn):
        await ctx.send(ctx.main, "progress")
        await ctx.wait(timeout=10)

    async def main(ctx, turn):
        await ctx.spawn("worker", "one")
        await ctx.wait(timeout=10)

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, communication=Backend(), timeout=2
    )
    async with runtime.open() as team:
        with pytest.raises(TeamError, match="Transport"):
            await team.run(main=main, prompt="go")
