"""Model-facing team functions over a real runtime, independent of optional SDKs."""

import asyncio
import json
from inspect import isfunction

import pytest

from databricks_agentkit.teams import Persona, TeamError, TeamRuntime
from databricks_agentkit.teams._native import team_tools


@pytest.mark.asyncio
async def test_cancelling_a_queued_wait_at_handoff_preserves_the_next_message():
    release = asyncio.Event()
    follow_up = asyncio.Event()

    async def worker(ctx, turn):
        await release.wait()
        await ctx.send(ctx.main, "first")
        await follow_up.wait()
        await ctx.send(ctx.main, "second")
        await ctx.wait(timeout=5)  # Keep turn completion from racing the message.

    async def main(ctx, turn):
        wait = next(f for f in team_tools(ctx) if isfunction(f) and f.__name__ == "team_wait")
        await ctx.spawn("worker", "start")
        first = asyncio.create_task(wait(5))
        second = asyncio.create_task(wait(5))
        first.add_done_callback(lambda _: second.cancel())
        await asyncio.sleep(0)
        release.set()
        assert json.loads(await first)["body"] == "first"
        follow_up.set()
        with pytest.raises(asyncio.CancelledError):
            await second
        assert json.loads(await wait(5))["body"] == "second"

    async with TeamRuntime(personas={"worker": Persona("", lambda _: worker)}).open() as team:
        await team.run(main=main, prompt="start")


@pytest.mark.asyncio
async def test_parallel_tool_waits_share_the_reader_without_extending_timeouts():
    release = asyncio.Event()

    async def worker(ctx, turn):
        await release.wait()
        return "done"

    async def main(ctx, turn):
        tools = {f.__name__: f for f in team_tools(ctx) if isfunction(f)}
        wait = tools["team_wait"]
        await ctx.spawn("worker", "start")
        first = asyncio.create_task(wait(5))
        await asyncio.sleep(0)
        try:
            for timeout in (0, 0.01):
                result = await asyncio.wait_for(wait(timeout), 1)
                assert json.loads(result) == {"type": "timeout"}
                assert not first.done()
            with pytest.raises(ValueError):
                await wait(-1)
        finally:
            release.set()
            result = await first
        assert json.loads(result)["result"] == "done"
        assert json.loads(await wait(0)) == {"type": "timeout"}

    async with TeamRuntime(personas={"worker": Persona("", lambda _: worker)}).open() as team:
        await team.run(main=main, prompt="start")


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
