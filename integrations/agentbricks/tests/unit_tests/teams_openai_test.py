"""Real Agents SDK loops with scripted model outputs and a local session transport."""

import json
from decimal import Decimal

import pytest

pytest.importorskip("agents", reason="Requires databricks-agentbricks[openai]")

from agents import Model, ModelResponse, function_tool
from agents.usage import Usage
from openai.types.responses import (
    ResponseFunctionToolCall,
    ResponseOutputMessage,
    ResponseOutputText,
)
from teams_native_fixtures import exercise_history

from databricks_agentkit.openai import sessions
from databricks_agentkit.teams import MemberState, Persona, TeamError, TeamRuntime
from databricks_agentkit.teams.openai import create_runner


def answer(text):
    return ResponseOutputMessage(
        id=text,
        role="assistant",
        status="completed",
        type="message",
        content=[ResponseOutputText(text=text, type="output_text", annotations=[])],
    )


def call(call_id, name, **args):
    return ResponseFunctionToolCall(
        call_id=call_id, name=name, arguments=json.dumps(args), type="function_call"
    )


class RecordingModel(Model):
    def __init__(self, *responses):
        self.responses = iter(responses)
        self.turns = []
        self.prompts = []
        self.grants = []
        self.schemas = {}

    async def get_response(
        self, system_instructions, input, model_settings, tools, *args, **kwargs
    ):
        self.turns.append(input)
        self.prompts.append(system_instructions)
        self.grants.append({tool.name for tool in tools})
        self.schemas.update({t.name: t.params_json_schema for t in tools if t.strict_json_schema})
        return ModelResponse(output=next(self.responses), usage=Usage(), response_id=None)

    def stream_response(self, *args, **kwargs):
        raise AssertionError("A private turn must not stream")


@function_tool
def lookup() -> str:
    """Look up a private fact."""
    return "private tool output"


@pytest.mark.asyncio
async def test_parallel_tool_calls_finish_before_public_output():
    model = RecordingModel(
        [
            call("1", "team_spawn", persona="check", task="A"),
            call("2", "team_spawn", persona="check", task="B"),
            call("3", "lookup"),
        ],
        [call("4", "team_wait", timeout=5), call("5", "team_wait", timeout=5)],
        [answer("public")],
    )
    factory = create_runner(model=model, tools=[lookup], instructions="Delegate")

    async def main(ctx, turn):
        ctx.prompt = "Roster: check"
        return await factory(ctx.state)(ctx, turn)

    async def check(ctx, turn):
        return f"private {turn.task}"

    runtime = TeamRuntime(
        personas={"check": Persona("secret prompt", lambda _: check)}, max_concurrency=1
    )
    async with runtime.open() as team:
        assert await team.run(main=main, prompt="start") == "public"
    assert model.grants[0] == {
        "team_spawn",
        "team_list_agents",
        "team_wait",
        "team_send",
        "team_cancel",
        "lookup",
    }
    assert set(model.schemas) == model.grants[0]
    for schema in model.schemas.values():
        assert schema["additionalProperties"] is False
        assert set(schema.get("required", [])) == set(schema["properties"])
    send = model.schemas["team_send"]["properties"]
    assert set(send) == {"target", "body", "in_reply_to"}
    assert {"type": "null"} in send["in_reply_to"]["anyOf"]
    assert model.prompts == ["Delegate\n\nRoster: check"] * 3
    assert "secret prompt" not in str(model.turns)
    outputs = {
        item["call_id"]: item["output"]
        for item in model.turns[-1]
        if item.get("type") == "function_call_output"
    }
    assert outputs["3"] == "private tool output"
    assert {json.loads(outputs[i])["result"] for i in ("4", "5")} == {"private A", "private B"}


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [False, True])
async def test_same_model_children_have_private_history_and_no_parent_grants(monkeypatch, durable):
    model = RecordingModel([answer("one")], [answer("two")], [answer("three")])
    factory = create_runner(model=model, tools=[lookup], instructions="private parent instructions")
    receipt = await exercise_history(monkeypatch, sessions, factory, durable)

    first, second, followup = model.turns
    assert model.prompts == ["Check facts"] * 3
    assert [item["content"] for item in first] == ["first private task"]
    assert [item["content"] for item in second] == ["second private task"]
    task, reply, followup_input = followup
    assert task["content"] == "first private task"
    assert reply["content"][0]["text"] == "one"
    [message] = json.loads(followup_input["content"])
    assert message["id"] == receipt.id and message["body"] == {"next": 42}
    assert model.grants == [{"team_send", "team_list_agents", "team_wait"}] * 3


@pytest.mark.asyncio
async def test_explicit_child_tools_and_scoped_memory(monkeypatch):
    from memory_tools_test import FakeMemoryApi

    api = FakeMemoryApi()
    monkeypatch.setattr("databricks_agentkit.openai.memory.workspace_client", object)
    monkeypatch.setattr("databricks_agentkit.client._AgentBricksApiClient", lambda *a, **kw: api)
    model = RecordingModel(
        [call("1", "recall", query="units", session_id=None), call("2", "lookup")],
        [answer("checked")],
    )

    async def state(invocation, agent):
        return MemberState(agent.id, memory_store="agent-memory", memory_scope="reviewer")

    async def main(ctx, turn):
        await ctx.spawn("editor", "task")
        return await ctx.wait(timeout=5)

    worker = Persona("Check", create_runner(model=model, tools=[lookup]))
    async with TeamRuntime(personas={"editor": worker}, state=state).open() as team:
        assert (await team.run(main=main, prompt="start")).result == "checked"
    assert api.search_calls[0]["actor_id"] == "reviewer"
    assert not {"team_spawn", "team_cancel"} & model.grants[0]
    assert "private tool output" in str(model.turns[-1])


@pytest.mark.asyncio
async def test_pending_approval_does_not_publish_draft_or_run_the_tool():
    executed = []

    @function_tool(needs_approval=True)
    def gated() -> str:
        """Make a change only after approval."""
        executed.append(True)
        return "done"

    model = RecordingModel([answer("draft"), call("1", "gated")])
    factory = create_runner(model=model, tools=[gated])

    async def main(ctx, turn):
        return await factory(ctx.state)(ctx, turn)

    async with TeamRuntime(personas={}).open() as team:
        with pytest.raises(TeamError, match="approve"):
            await team.run(main=main, prompt="start")
    assert not executed


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [Decimal("123.45"), {"nested": float("nan")}, float("inf")])
async def test_wait_reports_unsupported_result_without_exposing_it(value):
    model = RecordingModel([call("1", "team_wait", timeout=5)], [answer("public")])

    async def worker(ctx, turn):
        return value

    async def main(ctx, turn):
        child = await ctx.spawn("check", "task")
        runner = create_runner(model=model)(ctx.state)
        assert await runner(ctx, turn) == "public"
        return child

    async with TeamRuntime(personas={"check": Persona("", lambda _: worker)}).open() as team:
        child = await team.run(main=main, prompt="start")
    event = json.loads(model.turns[-1][-1]["output"])
    assert event["agent"]["id"] == child.id
    assert event["turn_id"] == child.turn_id
    assert event["error"] == {"code": "unsupported_result"}
    assert "result" not in event
