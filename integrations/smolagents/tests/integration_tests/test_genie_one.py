"""Live: the Genie One toolkit on the host and inside Databricks Sandbox.

Needs Genie One enabled in the workspace and EXECUTE on system.ai.genie_one_mcp for the test identity.
Assertions check the integration (tools ran, answers have the expected shape), not the data values.
"""

from __future__ import annotations

import asyncio

import pytest
from smolagents import CodeAgent, ToolCallingAgent

from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor, GenieOneToolkit

pytest.importorskip("mcp")

QUESTION = "How many rows are in the samples.nyctaxi.trips table?"
FINISHED = {"completed", "incomplete", "failed"}


@pytest.fixture(scope="module")
def genie_tools(w):
    return {tool.name: tool for tool in GenieOneToolkit(workspace_client=w).get_tools()}


def test_server_still_offers_the_tools_we_wrap(w):
    """Contract: the live server's tools and inputs match what the toolkit calls."""
    import httpx
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    url = GenieOneToolkit(workspace_client=w).server_url()

    class Auth(httpx.Auth):
        def auth_flow(self, request):
            request.headers.update(w.config.authenticate())
            yield request

    async def list_tools():
        async with (
            httpx.AsyncClient(auth=Auth(), timeout=httpx.Timeout(30, read=300)) as http,
            streamable_http_client(url, http_client=http) as (read, write, _),
        ):
            async with ClientSession(read, write) as session:
                await session.initialize()
                return {tool.name: tool for tool in (await session.list_tools()).tools}

    tools = asyncio.run(list_tools())
    for name in (
        "genie_ask",
        "genie_poll_response",
        "genie_get_query_result",
        "genie_cancel_response",
    ):
        assert name in tools, f"{name} missing from Genie One"
    assert {"question", "conversation_id"} <= set(tools["genie_ask"].inputSchema["properties"])
    assert {"conversation_id", "response_id", "item_id"} <= set(
        tools["genie_get_query_result"].inputSchema["required"]
    )
    assert tools["genie_cancel_response"].inputSchema["required"] == ["conversation_id"]


def test_smoke_genie_ask_and_rows(genie_tools):
    """One call per auth mode: ask, wait, then fetch the rows of the query Genie ran."""
    answer = genie_tools["genie_ask_and_wait"](question=QUESTION)
    assert answer["status"] in FINISHED and answer["conversation_id"] and answer["response_id"]
    if answer["status"] == "completed" and answer["query_items"]:
        item = answer["query_items"][0]
        assert item["item_id"] and item["sql"]
        rows = genie_tools["genie_get_query_result"](
            conversation_id=answer["conversation_id"],
            response_id=answer["response_id"],
            item_id=item["item_id"],
        )
        assert isinstance(rows["columns"], list) and isinstance(rows["rows"], list)


def test_tool_calling_agent_on_the_host(w, models, genie_tools):
    agent = ToolCallingAgent(
        tools=list(genie_tools.values()),
        model=DatabricksModel(models["claude"], workspace_client=w),
        max_steps=6,
    )
    agent.run("Using Genie, how many trips are in samples.nyctaxi.trips? Answer with a number.")
    calls = [
        call.name
        for step in agent.memory.steps
        for call in (getattr(step, "tool_calls", None) or [])
    ]
    assert "genie_ask_and_wait" in calls


def test_code_agent_in_the_sandbox(w, models, genie_tools):
    with CodeAgent(
        tools=list(genie_tools.values()),
        model=DatabricksModel(models["claude"], workspace_client=w),
        executor=DatabricksSandboxExecutor(workspace_client=w),
        max_steps=6,
    ) as agent:
        agent.run(
            "Call genie_ask_and_wait to count the rows in samples.nyctaxi.trips, then return Genie's status."
        )
    steps = [step for step in agent.memory.steps if getattr(step, "code_action", None)]
    assert any("genie_ask_and_wait(" in step.code_action and step.error is None for step in steps)
