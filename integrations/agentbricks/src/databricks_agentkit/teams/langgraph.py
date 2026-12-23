"""Native LangGraph runners for in-process teams (install the langgraph extra)."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from typing import TYPE_CHECKING

from ._native import NativeRunnerFactory, member_tools, system_prompt, team_tools, turn_input
from ._types import AgentContext, MemberState, Runner, TeamError, Turn

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.tools import BaseTool


def create_runner(
    *, model: BaseChatModel, tools: Sequence[BaseTool] = (), instructions: str | None = None
) -> NativeRunnerFactory:
    """Use an explicit chat model and tool allowlist for a main agent or persona.

    The main agent receives instructions followed by its context prompt. Children
    receive their persona prompt. Use a separate factory for explicit child tools::

        main = create_runner(model=chat, tools=[lookup], instructions="Delegate checks.")
        checker = Persona("Check the quote.", main.for_child())


        async def parent(ctx, turn):
            return await main(ctx.state)(ctx, turn)

    Child results must be JSON serializable with finite numbers. Otherwise
    team_wait retains the agent, turn ID and status and replaces the result
    with an error whose code is "unsupported_result".

    Each member owns a private thread. Supply a unique session_id and optional
    session_store name in MemberState for durable history. Only an explicit
    memory_store enables memory tools, partitioned by memory_scope.
    """
    from langchain.agents import create_agent
    from langchain.agents.middleware import wrap_model_call
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver

    from databricks_agentkit.langgraph.memory import memory_tools
    from databricks_agentkit.langgraph.messages import gateway_messages
    from databricks_agentkit.langgraph.session_store import (
        DatabricksSessionStoreSaver,
        thread_config,
    )

    if not isinstance(model, BaseChatModel):
        raise TypeError("Pass a configured LangChain chat model")
    grants = tuple(tools)

    @wrap_model_call
    async def restore_reasoning(request, handler):
        # Claude requires the signed reasoning blocks on tool continuations.
        return await handler(request.override(messages=gateway_messages(request.messages)))

    def build(state: MemberState) -> Runner:
        allowed = member_tools(state, grants, memory_tools)
        store = state.session_store
        saver = None if store else InMemorySaver()

        async def run(ctx: AgentContext, turn: Turn) -> str:
            nonlocal saver
            if saver is None:
                # Workspace authentication can run a blocking CLI subprocess.
                saver = await asyncio.to_thread(DatabricksSessionStoreSaver, store)
            agent = create_agent(
                model=model,
                tools=[*allowed, *(tool(fn) for fn in team_tools(ctx))],
                system_prompt=system_prompt(ctx, instructions),
                checkpointer=saver,
                middleware=[restore_reasoning],
            )
            result = await agent.ainvoke(
                {"messages": [{"role": "user", "content": turn_input(turn)}]},
                config=thread_config(state.session_id),
            )
            if result.get("__interrupt__"):
                raise TeamError("The team runner cannot resume an interrupted turn")
            final = result["messages"][-1]
            if not isinstance(final, AIMessage) or final.tool_calls or final.invalid_tool_calls:
                raise TeamError("Expected a final assistant message")
            # Restore legacy reasoning blocks before selecting only the visible text.
            return str(gateway_messages([final])[0].text)

        return run

    return NativeRunnerFactory(build, lambda: create_runner(model=model))
