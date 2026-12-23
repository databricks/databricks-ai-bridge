"""PostgreSQL mailboxes for teams running against a Lakebase database."""

from __future__ import annotations

import asyncio
import json
import math
import re
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import asdict
from uuid import uuid4

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine

from ._communication import _CommittedSend, _UncertainSend
from ._types import AgentId, AgentRef, Envelope, Receipt, TeamError


class LakebaseCommunication:
    """Own live inboxes on one event loop using a caller-owned, read-committed engine.

    A receipt follows commit. Dequeue commits before returning and provides no
    redelivery. The runtime must stop using a recipient before closing its inbox.

    commit_timeout bounds send commit and connection release in seconds, independent
    of the team deadline. Cancellation is cooperative and waits for cleanup. Configure
    PostgreSQL lock and statement timeouts and driver network timeouts on the engine.
    If commit cannot be confirmed, the runtime closes that recipient to preserve FIFO.
    """

    def __init__(
        self, engine: AsyncEngine, *, schema: str, max_inbox: int = 64, commit_timeout: float = 5
    ) -> None:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,62}", schema):
            raise ValueError("Invalid mailbox schema name")
        if max_inbox < 1:
            raise ValueError("max_inbox must be positive")
        if commit_timeout <= 0 or not math.isfinite(commit_timeout):
            raise ValueError("commit_timeout must be positive and finite")
        self._commit_timeout = commit_timeout
        self._engine = engine
        self._table = f'"{schema}".team_messages'
        self._owner = uuid4().hex
        self._max_inbox = max_inbox
        self._signals: dict[AgentId, asyncio.Event] = {}
        self._closing: set[asyncio.Event] = set()

    @asynccontextmanager
    async def _transaction(self, key: str) -> AsyncIterator[AsyncConnection]:
        async with self._engine.begin() as connection:
            # Serialize even the first two sends when no row exists to lock.
            await connection.execute(
                text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                {"key": f"{self._table}:{key}"},
            )
            yield connection

    async def initialize(self) -> None:
        """Create the mailbox table once in an existing application schema."""
        async with self._transaction("initialize") as connection:
            await connection.execute(
                text(f"""
                    CREATE TABLE IF NOT EXISTS {self._table} (
                        recipient TEXT NOT NULL,
                        position BIGINT GENERATED ALWAYS AS IDENTITY,
                        owner_id TEXT NOT NULL,
                        run_id TEXT NOT NULL,
                        attempt_id TEXT NOT NULL,
                        message_id TEXT NOT NULL,
                        envelope TEXT NOT NULL,
                        delivered BOOLEAN NOT NULL DEFAULT FALSE,
                        PRIMARY KEY (recipient, position),
                        UNIQUE (run_id, attempt_id, message_id)
                    )
                """)
            )
            await connection.execute(
                text(f"""
                    CREATE INDEX IF NOT EXISTS team_messages_pending
                    ON {self._table} (recipient, position) WHERE NOT delivered
                """)
            )

    async def _commit(self, transaction: AsyncExitStack) -> None:
        try:
            await asyncio.wait_for(transaction.aclose(), timeout=self._commit_timeout)
        except IntegrityError:
            # A deferred constraint violation is a definite rejection.
            raise
        except Exception as exc:
            raise _UncertainSend(str(exc) or "Send outcome unknown") from exc

    async def send(self, envelope: Envelope) -> Receipt:
        """Admit once per attempt and message ID, including retries after dequeue."""
        scope = (envelope.run_id, envelope.attempt_id)
        if any(
            (ref.run_id, ref.attempt_id) != scope for ref in (envelope.sender, envelope.recipient)
        ):
            raise TeamError("Message crosses team attempts")
        recipient = envelope.recipient.id
        signal = self._signals.setdefault(recipient, asyncio.Event())
        params = {
            "recipient": recipient,
            "owner": self._owner,
            "run": envelope.run_id,
            "attempt": envelope.attempt_id,
            "message": envelope.id,
            # JSONB normalizes floating-point exponents and rejects escaped null characters.
            "payload": json.dumps(
                asdict(envelope), ensure_ascii=True, sort_keys=True, allow_nan=False
            ),
        }
        async with AsyncExitStack() as transaction:
            connection = await transaction.enter_async_context(self._transaction(recipient))
            if self._signals.get(recipient) is not signal or signal in self._closing:
                raise TeamError("Inbox closed")
            row = (
                await connection.execute(
                    text(f"""
                    SELECT owner_id, run_id, attempt_id,
                           (SELECT count(*) FROM {self._table}
                            WHERE recipient = :recipient AND NOT delivered) AS pending,
                           EXISTS (SELECT 1 FROM {self._table}
                                   WHERE run_id = :run AND attempt_id = :attempt
                                     AND message_id = :message AND recipient = :recipient
                                     AND envelope = :payload) AS duplicate
                    FROM {self._table}
                    WHERE recipient = :recipient
                    ORDER BY position LIMIT 1
                """),
                    params,
                )
            ).one_or_none()
            if row is not None:
                if (row.owner_id, row.run_id, row.attempt_id) != (self._owner, *scope):
                    raise TeamError("Inbox belongs to another owner or attempt")
            if row is None or not row.duplicate:
                if row is not None and row.pending >= self._max_inbox:
                    raise TeamError("Inbox full")
                inserted = await connection.execute(
                    text(f"""
                        INSERT INTO {self._table}
                            (recipient, owner_id, run_id, attempt_id, message_id, envelope)
                        VALUES (:recipient, :owner, :run, :attempt, :message, :payload)
                        ON CONFLICT (run_id, attempt_id, message_id) DO NOTHING
                        RETURNING position
                    """),
                    params,
                )
                if inserted.scalar_one_or_none() is None:
                    raise TeamError("Message ID conflict")
            # Shield only commit and release so a blocked lock or statement remains cancellable.
            commit = asyncio.create_task(self._commit(transaction.pop_all()))
        cancellation = None
        try:
            while not commit.done():
                try:
                    await asyncio.shield(commit)
                except asyncio.CancelledError as exc:
                    cancellation = cancellation or exc
            commit.result()
        except Exception as error:
            # A cancelled sender must not resume in a retry handler.
            if cancellation is not None:
                raise cancellation from error
            raise
        # A previous send may have committed but lost its acknowledgement before signaling.
        signal.set()
        receipt = Receipt(envelope.id)
        if cancellation is not None:
            raise cancellation from _CommittedSend(receipt)
        return receipt

    async def receive(self, recipient: AgentId) -> Envelope:
        """Claim the oldest queued envelope, waiting without holding a database connection."""
        signal = self._signals.setdefault(recipient, asyncio.Event())
        while self._signals.get(recipient) is signal:
            signal.clear()
            async with self._transaction(recipient) as connection:
                row = await connection.execute(
                    text(f"""
                        UPDATE {self._table}
                        SET delivered = TRUE
                        WHERE recipient = :recipient AND owner_id = :owner AND position = (
                            SELECT position FROM {self._table}
                            WHERE recipient = :recipient AND owner_id = :owner AND NOT delivered
                            ORDER BY position LIMIT 1
                        )
                        RETURNING envelope
                    """),
                    {"recipient": recipient, "owner": self._owner},
                )
                payload = row.scalar_one_or_none()
                if payload is not None:
                    data = json.loads(payload)
                    message = Envelope(
                        sender=AgentRef(**data.pop("sender")),
                        recipient=AgentRef(**data.pop("recipient")),
                        **data,
                    )
            if payload is not None:
                return message
            await signal.wait()
        raise TeamError("Inbox closed")

    async def close_member(self, recipient: AgentId) -> None:
        """Wake blocked receivers and remove this owner's payloads and deduplication records."""
        signal = self._signals.get(recipient)
        if signal is None:
            return
        try:
            async with self._transaction(recipient) as connection:
                if self._signals.get(recipient) is not signal:
                    return
                # The database releases its lock before the connection returns to the pool.
                self._closing.add(signal)
                await connection.execute(
                    text(f"""
                        DELETE FROM {self._table}
                        WHERE recipient = :recipient AND owner_id = :owner
                    """),
                    {"recipient": recipient, "owner": self._owner},
                )
            self._signals.pop(recipient, None)
            signal.set()
        finally:
            self._closing.discard(signal)
