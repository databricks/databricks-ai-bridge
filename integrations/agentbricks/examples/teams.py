"""Run with python examples/teams.py from an editable AgentKit installation."""

import argparse
import asyncio
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from databricks_agentkit.teams import (
    AgentContext,
    CommunicationBackend,
    Envelope,
    InMemoryCommunication,
    Persona,
    TeamError,
    TeamRuntime,
    Turn,
    TurnFinished,
)


async def check_quote(ctx: AgentContext, turn: Turn) -> str:
    if turn.task is not None:
        ctx.state.history.append(turn.task)
        return "Annual" if "annual" in turn.task.lower() else "Monthly"
    (question,) = turn.messages
    await ctx.send(question.sender, "checked", in_reply_to=question.id)
    return f"{ctx.state.history[0]} confirmed"


async def review(ctx: AgentContext, turn: Turn) -> str:
    if not turn.task:
        raise ValueError("Supply a quote")
    worker = await ctx.spawn("checker", turn.task)
    if turn.task == "cancel":
        await ctx.cancel(worker)
        try:
            await ctx.send(worker, "retry")
        except TeamError:
            return "Cancelled. Further input rejected."
        raise RuntimeError("Cancelled worker accepted input")

    initial = await ctx.wait(timeout=10)
    if not isinstance(initial, TurnFinished) or initial.status != "completed":
        raise RuntimeError("Quote check failed")
    receipt = await ctx.send(worker, "Confirm the original quote")
    answer = None
    acknowledged = False
    while not acknowledged or answer is None:
        event = await ctx.wait(timeout=10)
        if (
            isinstance(event, Envelope)
            and event.sender == worker
            and event.in_reply_to == receipt.id
        ):
            acknowledged = True
        elif (
            isinstance(event, TurnFinished)
            and event.agent == worker
            and event.status == "completed"
        ):
            answer = event.result
        else:
            raise RuntimeError("Confirmation failed")
    return f"{initial.result} billing. {answer}."


async def review_quote(
    prompt: str, invocation=None, communication: CommunicationBackend | None = None
) -> str:
    runtime = TeamRuntime(
        personas={"checker": Persona("Check the billing period", lambda state: check_quote)},
        communication=communication,
        max_concurrency=1,
    )
    async with runtime.open(invocation) as team:
        return await team.run(main=review, prompt=prompt)


@asynccontextmanager
async def memory(args) -> AsyncIterator[CommunicationBackend]:
    yield InMemoryCommunication()


@asynccontextmanager
async def lakebase(args) -> AsyncIterator[CommunicationBackend]:
    from databricks_agentkit.teams.lakebase import LakebaseCommunication

    if not args.schema or not (args.endpoint or args.test_postgres):
        raise ValueError("Supply --schema and either --endpoint or --test-postgres")
    if args.test_postgres:
        from sqlalchemy.ext.asyncio import create_async_engine

        engine = create_async_engine(os.environ["AGENTKIT_TEST_POSTGRES_URL"])
    else:
        from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy

        engine = AsyncLakebaseSQLAlchemy(autoscaling_endpoint=args.endpoint).engine
    try:
        backend = LakebaseCommunication(engine, schema=args.schema)
        await backend.initialize()
        yield backend
    finally:
        await engine.dispose()


BACKENDS = {"memory": memory, "lakebase": lakebase}


async def demo() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="memory")
    parser.add_argument("--schema", help="Existing schema for the team_messages table")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--endpoint", help="Lakebase autoscaling endpoint resource path")
    source.add_argument(
        "--test-postgres", action="store_true", help="Use AGENTKIT_TEST_POSTGRES_URL"
    )
    args = parser.parse_args()
    async with BACKENDS[args.backend](args) as backend:
        for prompt in ("Annual plan at $120", "cancel"):
            answer = await review_quote(prompt, communication=backend)
            sys.stdout.write(answer + "\n")


if __name__ == "__main__":
    asyncio.run(demo())
