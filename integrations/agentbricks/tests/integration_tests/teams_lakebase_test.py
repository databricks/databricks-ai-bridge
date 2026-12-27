"""Exercise the team transport with real PostgreSQL transactions in a disposable schema."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace

import pytest
import pytest_asyncio
from sqlalchemy import event, text
from sqlalchemy.exc import IntegrityError

from databricks_agentkit.teams import (
    AgentRef,
    Envelope,
    Persona,
    Receipt,
    TeamError,
    TeamRuntime,
    TurnFinished,
)
from databricks_agentkit.teams._communication import _CommittedSend
from databricks_agentkit.teams.lakebase import LakebaseCommunication

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def mailbox(postgres_runtime_store):
    engine = postgres_runtime_store.engine
    schema = postgres_runtime_store.schema
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
    backend = LakebaseCommunication(engine, schema=schema, max_inbox=2)
    await asyncio.gather(backend.initialize(), backend.initialize())
    return backend


def message(mid, attempt="first"):
    sender = AgentRef("parent", "main", "p", "run", attempt)
    recipient = AgentRef("child", "research", "c", "run", attempt)
    return Envelope("run", attempt, mid, sender, recipient, {"body": [mid]}, "question")


async def test_fifo_and_deduplication_through_dequeue(mailbox):
    first, second = message("one"), message("two")
    receipts = await asyncio.gather(mailbox.send(first), mailbox.send(first))
    assert receipts == [Receipt("one")] * 2
    await mailbox.send(second)
    assert await mailbox.send(first) == Receipt("one")
    assert await mailbox.receive("child") == first
    assert await mailbox.send(first) == Receipt("one")
    with pytest.raises(TeamError, match="conflict"):
        await mailbox.send(replace(first, body="changed"))
    await mailbox.send(message("three"))
    assert await mailbox.receive("child") == second
    assert await mailbox.receive("child") == message("three")


async def test_retry_wakes_waiting_receiver_after_lost_commit_ack(mailbox, monkeypatch):
    transaction = mailbox._transaction
    empty_read = asyncio.Event()

    @asynccontextmanager
    async def lose_send_ack(key):
        async with transaction(key) as connection:
            yield connection
        if empty_read.is_set():
            raise ConnectionError("Lost commit acknowledgement")
        empty_read.set()

    first, second = message("one"), message("two")
    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "_transaction", lose_send_ack)
        waiting = asyncio.create_task(mailbox.receive("child"))
        await asyncio.wait_for(empty_read.wait(), 2)
        with pytest.raises(ConnectionError, match="Lost commit acknowledgement"):
            await mailbox.send(first)

    assert await mailbox.send(first) == Receipt("one")
    assert await asyncio.wait_for(waiting, 2) == first
    await mailbox.send(second)
    assert await asyncio.wait_for(mailbox.receive("child"), 2) == second


async def test_cancel_after_commit_preserves_runtime_fifo(mailbox, postgres_runtime_store):
    checked_in = asyncio.Event()
    receipts = {}

    @event.listens_for(postgres_runtime_store.engine.sync_engine, "checkin", once=True)
    def after_commit(*_):
        checked_in.set()

    async def child(ctx, turn):
        receipts[turn.task] = await ctx.send(ctx.main, turn.task)

    async def main(ctx, turn):
        first = await ctx.spawn("worker", "first")
        await checked_in.wait()
        await ctx.cancel(first)
        second = await ctx.spawn("worker", "second")
        events = [await ctx.wait(timeout=2) for _ in range(4)]
        assert TurnFinished(first, first.turn_id, "cancelled") in events
        assert TurnFinished(second, second.turn_id, "completed") in events
        messages = [e for e in events if isinstance(e, Envelope)]
        assert [(m.sender, m.body) for m in messages] == [(first, "first"), (second, "second")]
        assert receipts == {"second": Receipt(messages[1].id)}
        with pytest.raises(TeamError, match="Message budget"):
            await ctx.send(second, "extra")

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)},
        communication=mailbox,
        max_messages=2,
        timeout=5,
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="origin")
        assert not team.delivery_failures


async def test_cancel_while_waiting_for_recipient_lock_does_not_admit_mail(mailbox):
    async with mailbox._transaction("child") as holder:

        async def wait_for_contention():
            blocked = text("""
                SELECT 1 FROM pg_locks
                WHERE locktype = 'advisory' AND NOT granted
                  AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
            """)
            while not await holder.scalar(blocked):
                await asyncio.sleep(0.01)

        sending = asyncio.create_task(mailbox.send(message("cancelled")))
        await asyncio.wait_for(wait_for_contention(), 2)
        sending.cancel()
        done, _ = await asyncio.wait([sending], timeout=2)
        assert sending in done and sending.cancelled()

    await mailbox.send(message("one"))
    await mailbox.send(message("two"))
    assert await mailbox.receive("child") == message("one")


async def test_repeated_cancellation_waits_for_commit_cleanup(mailbox, monkeypatch):
    transaction = mailbox._transaction
    committed = asyncio.Event()
    release = asyncio.Event()

    @asynccontextmanager
    async def pause_after_commit(key):
        async with transaction(key) as connection:
            yield connection
        committed.set()
        await release.wait()

    first = message("one")

    async def send_first():
        try:
            await mailbox.send(first)
        except asyncio.CancelledError as exc:
            # Python 3.10 gives the task's awaiter a new cancellation exception.
            assert type(exc) is asyncio.CancelledError
            assert exc.args == ("first",)
            assert isinstance(exc.__cause__, _CommittedSend)
            assert exc.__cause__.receipt == Receipt(first.id)
            raise

    with monkeypatch.context() as patch:
        patch.setattr(mailbox, "_transaction", pause_after_commit)
        sending = asyncio.create_task(send_first())
        await asyncio.wait_for(committed.wait(), 2)
        sending.cancel("first")
        await asyncio.sleep(0)
        sending.cancel("second")
        await asyncio.sleep(0)
        assert not sending.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await sending
        assert sending.cancelled()

    assert await mailbox.send(first) == Receipt("one")
    await mailbox.send(message("two"))
    assert await mailbox.receive("child") == first
    assert await mailbox.receive("child") == message("two")


async def test_competing_transactions_cannot_exceed_capacity(mailbox):
    sends = [mailbox.send(message(str(i))) for i in range(10)]
    results = await asyncio.gather(*sends, return_exceptions=True)
    accepted = {r.id for r in results if isinstance(r, Receipt)}
    assert len(accepted) == 2
    assert sum(isinstance(r, TeamError) and str(r) == "Inbox full" for r in results) == 8
    assert {(await mailbox.receive("child")).id for _ in range(2)} == accepted


async def test_other_owner_and_attempt_cannot_claim_or_erase_mail(mailbox, postgres_runtime_store):
    other = LakebaseCommunication(
        postgres_runtime_store.engine, schema=postgres_runtime_store.schema
    )
    await mailbox.send(message("one"))
    with pytest.raises(TeamError, match="owner"):
        await other.send(message("two"))
    with pytest.raises(TeamError, match="attempt"):
        await mailbox.send(message("three", "later"))
    with pytest.raises(TeamError, match="attempt"):
        await mailbox.send(replace(message("four"), attempt_id="later"))
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(other.receive("child"), 0.1)
    await other.close_member("child")
    assert await mailbox.receive("child") == message("one")


async def test_same_recipient_and_id_are_isolated_by_schema(mailbox, postgres_runtime_store):
    engine = postgres_runtime_store.engine
    schema = postgres_runtime_store.schema + "_other"
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE SCHEMA {schema}"))
    try:
        other = LakebaseCommunication(engine, schema=schema)
        await other.initialize()
        await mailbox.send(message("one"))
        await other.send(replace(message("one"), body="private"))
        assert (await other.receive("child")).body == "private"
        await other.close_member("child")
        assert await mailbox.receive("child") == message("one")
    finally:
        async with engine.begin() as conn:
            await conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))


async def test_send_racing_close(mailbox, monkeypatch, postgres_runtime_store):
    transaction = mailbox._transaction
    entered, deleted = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def gated(key):
        closing = entered.is_set()
        if not closing:
            entered.set()
            await asyncio.wait_for(deleted.wait(), 2)
        async with transaction(key) as conn:
            yield conn
        if closing:
            # DELETE committed. Keep close_member suspended until the sender exits.
            deleted.set()
            done, _ = await asyncio.wait([sending], timeout=2)
            assert done

    monkeypatch.setattr(mailbox, "_transaction", gated)
    sending = asyncio.create_task(mailbox.send(message("one")))
    await asyncio.wait_for(entered.wait(), 2)
    await mailbox.close_member("child")
    with pytest.raises(TeamError, match="Inbox closed"):
        await sending
    async with postgres_runtime_store.engine.connect() as conn:
        table = f"{postgres_runtime_store.schema}.team_messages"
        assert await conn.scalar(text(f"SELECT count(*) FROM {table}")) == 0


async def test_empty_receive_is_cancellable_and_close_wakes_a_waiter(mailbox):
    with pytest.raises(asyncio.TimeoutError):
        await asyncio.wait_for(mailbox.receive("child"), 0.1)
    waiting = asyncio.create_task(mailbox.receive("child"))
    await asyncio.sleep(0)
    await mailbox.send(message("one"))
    assert await asyncio.wait_for(waiting, 2) == message("one")
    waiting = asyncio.create_task(mailbox.receive("child"))
    await asyncio.sleep(0)
    await mailbox.close_member("child")
    with pytest.raises(TeamError, match="closed"):
        await asyncio.wait_for(waiting, 2)


@pytest.mark.parametrize("cancel", [False, True])
async def test_runtime_cleans_up_queued_and_delivered_mail(mailbox, postgres_runtime_store, cancel):
    async def child(ctx, turn):
        if turn.messages:
            return turn.messages[0].body
        return "ready"

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "check")
        assert await ctx.wait(timeout=2) == TurnFinished(ref, ref.turn_id, "completed", "ready")
        await ctx.send(ref, "follow-up")
        if cancel:
            await ctx.cancel(ref)
        else:
            assert (await ctx.wait(timeout=2)).result == "follow-up"

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, communication=mailbox, timeout=5
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="origin")
        assert len(team.delivery_failures) == int(cancel)
    async with postgres_runtime_store.engine.connect() as conn:
        table = f"{postgres_runtime_store.schema}.team_messages"
        assert (await conn.execute(text(f"SELECT count(*) FROM {table}"))).scalar_one() == 0


@pytest.mark.parametrize("value", [6.02214076e23, 1e23, "before\x00after"])
async def test_json_roundtrip_and_retry_preserve_exact_message_values(mailbox, value):
    original = replace(message("one"), body={"value": value, "count": 1})
    await mailbox.send(original)
    assert await mailbox.receive("child") == original
    reordered = replace(original, body={"count": 1, "value": value})
    assert await mailbox.send(reordered) == Receipt("one")
    with pytest.raises(TeamError, match="conflict"):
        await mailbox.send(replace(original, body={"value": value, "count": True}))


@pytest.mark.parametrize("value", [6.02214076e23, 1e23, "before\x00after"])
async def test_runtime_can_deliver_all_json_values(mailbox, value):
    async def child(ctx, turn):
        event = await ctx.wait(timeout=2)
        return event.body

    async def main(ctx, turn):
        ref = await ctx.spawn("worker", "check")
        await ctx.send(ref, value)
        assert await ctx.wait(timeout=2) == TurnFinished(ref, ref.turn_id, "completed", value)

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)}, communication=mailbox, timeout=5
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="origin")
        assert not team.delivery_failures


@pytest_asyncio.fixture
async def deferred_fk(mailbox, postgres_runtime_store):
    engine = postgres_runtime_store.engine
    schema = postgres_runtime_store.schema
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE TABLE {schema}.allowed (id TEXT PRIMARY KEY)"))
        await conn.execute(text(f"INSERT INTO {schema}.allowed VALUES ('retry'), ('blocked')"))
        await conn.execute(
            text(f"""
                ALTER TABLE {schema}.team_messages ADD FOREIGN KEY (message_id)
                REFERENCES {schema}.allowed (id) DEFERRABLE INITIALLY DEFERRED
            """)
        )
    return engine, schema


async def test_cancellation_during_failed_commit_bypasses_retry_handler(mailbox, deferred_fk):
    engine, schema = deferred_fk
    with pytest.raises(IntegrityError):
        await mailbox.send(message("rejected"))

    async def send_with_retry():
        try:
            return await mailbox.send(message("rejected"))
        except asyncio.CancelledError as exc:
            assert type(exc) is asyncio.CancelledError
            assert exc.args == ("stop",)
            assert isinstance(exc.__cause__, IntegrityError)
            raise
        except Exception:
            return await mailbox.send(message("retry"))

    @event.listens_for(engine.sync_engine, "commit", once=True)
    def cancel_on_commit(*_):
        sending.cancel("stop")

    sending = asyncio.create_task(send_with_retry())
    with pytest.raises(asyncio.CancelledError):
        await sending
    assert sending.cancelled()
    async with engine.connect() as conn:
        assert await conn.scalar(text(f"SELECT count(*) FROM {schema}.team_messages")) == 0


@pytest.fixture
def short_deadline_mailbox(mailbox, postgres_runtime_store):
    # Reuse the table initialized by the mailbox fixture.
    return LakebaseCommunication(
        postgres_runtime_store.engine, schema=postgres_runtime_store.schema, commit_timeout=0.5
    )


async def test_cancelled_send_joins_stalled_commit(short_deadline_mailbox, deferred_fk):
    engine, schema = deferred_fk

    async def send():
        with pytest.raises(asyncio.CancelledError) as caught:
            await short_deadline_mailbox.send(message("blocked"))
        assert type(caught.value) is asyncio.CancelledError
        assert caught.value.args == ("stop",)
        assert isinstance(caught.value.__cause__, ConnectionError)
        assert isinstance(caught.value.__cause__.__cause__, asyncio.TimeoutError)

    async with engine.connect() as blocker:
        # The deferred foreign key needs a key-share lock only at COMMIT.
        await blocker.execute(text(f"SELECT * FROM {schema}.allowed FOR UPDATE"))

        @event.listens_for(engine.sync_engine, "commit", once=True)
        def cancel_on_commit(*_):
            sending.cancel("stop")

        sending = asyncio.create_task(send())
        done, _ = await asyncio.wait([sending], timeout=3)
    # Release the lock before joining, even if the watchdog fired.
    await sending
    assert done
    async with engine.connect() as conn:
        assert await conn.scalar(text(f"SELECT count(*) FROM {schema}.team_messages")) == 0


@pytest.mark.parametrize("cancel", [False, True])
async def test_runtime_fences_uncertain_send(short_deadline_mailbox, monkeypatch, cancel):
    backend = short_deadline_mailbox

    async def child(ctx, turn):
        return (await ctx.wait(timeout=5)).body

    async def main(ctx, turn):
        sender = asyncio.current_task()
        assert sender is not None
        released = asyncio.Event()
        transaction = backend._transaction

        @asynccontextmanager
        async def stall_after_commit(key):
            async with transaction(key) as connection:
                yield connection
            if cancel:
                sender.cancel("first")
                await asyncio.sleep(0)
                sender.cancel("again")
            try:
                # Give a broken timeout a finite way out.
                await asyncio.sleep(3)
            finally:
                released.set()

        target = await ctx.spawn("worker", "first")
        with monkeypatch.context() as patch:
            patch.setattr(backend, "_transaction", stall_after_commit)
            with pytest.raises(asyncio.CancelledError if cancel else ConnectionError) as caught:
                await ctx.send(target, "A")
            if cancel:
                assert caught.value.args == ("first",)
            assert released.is_set()
        with pytest.raises(TeamError, match="closed"):
            await ctx.send(target, "B")
        other = await ctx.spawn("worker", "second")
        await ctx.send(other, "C")
        events = [await ctx.wait(timeout=2) for _ in range(2)]
        assert TurnFinished(target, target.turn_id, "cancelled") in events
        assert TurnFinished(other, other.turn_id, "completed", "C") in events

    runtime = TeamRuntime(
        personas={"worker": Persona("", lambda _: child)},
        communication=backend,
        max_messages=1,
        timeout=8,
    )
    async with runtime.open() as team:
        await team.run(main=main, prompt="origin")
        assert not team.delivery_failures
