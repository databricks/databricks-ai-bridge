"""Exercise the team transport with real PostgreSQL transactions in a disposable schema."""

import asyncio
from contextlib import asynccontextmanager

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


async def test_cancellation_during_failed_commit_bypasses_retry_handler(
    mailbox, postgres_runtime_store
):
    engine = postgres_runtime_store.engine
    schema = postgres_runtime_store.schema
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE TABLE {schema}.allowed (id TEXT PRIMARY KEY)"))
        await conn.execute(text(f"INSERT INTO {schema}.allowed VALUES ('retry')"))
        await conn.execute(
            text(f"""
                ALTER TABLE {schema}.team_messages ADD FOREIGN KEY (message_id)
                REFERENCES {schema}.allowed (id) DEFERRABLE INITIALLY DEFERRED
            """)
        )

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


async def test_cancelled_send_joins_stalled_commit(short_deadline_mailbox, postgres_runtime_store):
    engine = postgres_runtime_store.engine
    schema = postgres_runtime_store.schema
    async with engine.begin() as conn:
        await conn.execute(text(f"CREATE TABLE {schema}.allowed (id TEXT PRIMARY KEY)"))
        await conn.execute(text(f"INSERT INTO {schema}.allowed VALUES ('blocked')"))
        await conn.execute(
            text(f"""
                ALTER TABLE {schema}.team_messages ADD FOREIGN KEY (message_id)
                REFERENCES {schema}.allowed (id) DEFERRABLE INITIALLY DEFERRED
            """)
        )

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
