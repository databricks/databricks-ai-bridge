"""Model-facing team functions over a real runtime, independent of optional SDKs."""

import json
from inspect import isfunction

import pytest

from databricks_agentkit.teams import Persona, TeamError, TeamRuntime
from databricks_agentkit.teams._native import team_tools


@pytest.mark.asyncio
async def test_tools_resolve_live_recipients_and_correlate_replies():
    async def echo(ctx, turn):
        tools = {f.__name__: f for f in team_tools(ctx) if isfunction(f)}
        [parent] = json.loads(await tools["team_list_agents"]())
        message = json.loads(await tools["team_wait"](5))
        await tools["team_send"](parent["id"], message["body"], message["id"])
        await tools["team_wait"](5)

    async def main(ctx, turn):
        tools = {f.__name__: f for f in team_tools(ctx) if isfunction(f)}
        child = json.loads(await tools["team_spawn"]("echo", "start"))
        assert json.loads(await tools["team_list_agents"]()) == [child]
        receipt = json.loads(await tools["team_send"](child["id"], "question"))
        reply = json.loads(await tools["team_wait"](5))
        assert reply["sender"] == child
        assert reply["body"] == "question"
        assert reply["in_reply_to"] == receipt["id"]
        await tools["team_cancel"](child["id"])
        with pytest.raises(TeamError, match="unavailable"):
            await tools["team_send"](child["id"], "late")
        assert json.loads(await tools["team_wait"](5))["status"] == "cancelled"
        assert json.loads(await tools["team_wait"](0)) == {"type": "timeout"}

    async with TeamRuntime(personas={"echo": Persona("", lambda _: echo)}).open() as team:
        await team.run(main=main, prompt="start")


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
def test_factory_import_needs_no_framework(monkeypatch, framework):
    import importlib
    import sys

    for package in ("langgraph", "langchain", "langchain_core", "agents"):
        monkeypatch.setitem(sys.modules, package, None)
    monkeypatch.delitem(sys.modules, f"databricks_agentkit.teams.{framework}", raising=False)
    assert callable(importlib.import_module(f"databricks_agentkit.teams.{framework}").create_runner)
