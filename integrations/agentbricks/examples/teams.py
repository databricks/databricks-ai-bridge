"""Run with python examples/teams.py from an editable AgentKit installation."""

import asyncio
import sys

from databricks_agentkit.teams import (
    AgentContext,
    CommunicationBackend,
    Envelope,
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


if __name__ == "__main__":
    sys.stdout.write(asyncio.run(review_quote("Annual plan at $120")) + "\n")
    sys.stdout.write(asyncio.run(review_quote("cancel")) + "\n")
