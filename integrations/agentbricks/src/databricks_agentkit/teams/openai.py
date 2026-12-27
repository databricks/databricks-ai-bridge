"""Native OpenAI Agents SDK runners for in-process teams (install the openai extra)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ._native import NativeRunnerFactory, member_tools, system_prompt, team_tools, turn_input
from ._types import AgentContext, MemberState, Runner, TeamError, Turn

if TYPE_CHECKING:
    from agents import Model, Tool


def create_runner(
    *, model: Model, tools: Sequence[Tool] = (), instructions: str | None = None
) -> NativeRunnerFactory:
    """Use an explicit Agents SDK model and tool allowlist for a main agent or persona.

    The main agent receives instructions followed by its context prompt. Children
    receive their persona prompt. Use a separate factory for explicit child tools::

        main = create_runner(model=chat, tools=[lookup], instructions="Delegate checks.")
        checker = Persona("Check the quote.", main.for_child())


        async def parent(ctx, turn):
            return await main(ctx.state)(ctx, turn)

    Child results must be JSON serializable with finite numbers. Otherwise
    team_wait retains the agent, turn ID and status and replaces the result
    with an error whose code is "unsupported_result".

    By default the member keeps its Responses items in MemberState.history.
    Supply a unique session_id and session_store name for durable history.
    Only an explicit memory_store enables memory tools, partitioned by memory_scope.
    """
    from agents import Agent, Model, RunConfig, function_tool
    from agents import Runner as AgentRunner

    from databricks_agentkit.openai.memory import memory_tools
    from databricks_agentkit.openai.sessions import DatabricksSessionStore

    if not isinstance(model, Model):
        raise TypeError("Pass a configured Agents SDK model")
    grants = tuple(tools)

    def build(state: MemberState) -> Runner:
        allowed = member_tools(state, grants, memory_tools)
        session_id, store = state.session_id, state.session_store
        session = None

        async def run(ctx: AgentContext, turn: Turn) -> str:
            nonlocal session
            if session is None and store:
                # Workspace authentication can run a blocking CLI subprocess.
                session = await asyncio.to_thread(
                    DatabricksSessionStore, session_id, store, actor_id=session_id
                )
            agent = Agent(
                name=ctx.me.persona,
                model=model,
                instructions=system_prompt(ctx, instructions),
                tools=[*allowed, *(function_tool(fn) for fn in team_tools(ctx))],
            )
            text = turn_input(turn)
            result = await AgentRunner.run(
                agent,
                input=text if session else [*state.history, {"role": "user", "content": text}],
                session=session,
                run_config=RunConfig(tracing_disabled=True),
            )
            if result.interruptions:
                raise TeamError("The team runner cannot approve pending tools")
            if not isinstance(result.final_output, str):
                raise TeamError("Expected a final assistant message")
            if session is None:
                state.history[:] = result.to_input_list()
            return result.final_output

        return run

    return NativeRunnerFactory(build, lambda: create_runner(model=model))
