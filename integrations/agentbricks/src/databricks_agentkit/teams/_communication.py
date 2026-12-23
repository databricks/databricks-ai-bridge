"""Transport for live members. Scheduling and authorization belong to the runtime."""

import asyncio
from typing import Protocol

from ._types import AgentId, Envelope, Receipt, TeamError


class _UncertainSend(ConnectionError):
    """A send may have committed without a receipt. Further admissions risk breaking FIFO."""


class _CommittedSend(Exception):
    """Carry a confirmed receipt without changing the type of the original cancellation."""

    def __init__(self, receipt: Receipt) -> None:
        super().__init__("Send committed before cancellation")
        self.receipt = receipt


class CommunicationBackend(Protocol):
    """Deliver accepted envelopes in order to one cancellable receiver per member.

    Return the supplied message ID on acceptance. Raise on rejection. Implementations
    can provide async close_member(recipient) to release per-inbox resources.
    """

    async def send(self, envelope: Envelope) -> Receipt: ...

    async def receive(self, recipient: AgentId) -> Envelope: ...


class InMemoryCommunication:
    """Bounded FIFO queues with no persistence, retry or crash recovery."""

    def __init__(self, max_inbox: int = 64) -> None:
        if max_inbox < 1:
            raise ValueError("max_inbox must be positive")
        self.max_inbox = max_inbox
        self._queues: dict[AgentId, asyncio.Queue[Envelope]] = {}

    def _queue(self, recipient: AgentId) -> asyncio.Queue[Envelope]:
        if recipient not in self._queues:
            self._queues[recipient] = asyncio.Queue(self.max_inbox)
        return self._queues[recipient]

    async def send(self, envelope: Envelope) -> Receipt:
        try:
            self._queue(envelope.recipient.id).put_nowait(envelope)
        except asyncio.QueueFull as exc:
            raise TeamError("Inbox full") from exc
        return Receipt(envelope.id)

    async def receive(self, recipient: AgentId) -> Envelope:
        return await self._queue(recipient).get()

    async def close_member(self, recipient: AgentId) -> None:
        """Release an inbox once the runtime has stopped its receiver."""
        self._queues.pop(recipient, None)
