"""Real LangGraph agent loops with scripted responses and local session transport."""

import json
from decimal import Decimal

import pytest

pytest.importorskip("langchain", reason="Requires databricks-agentbricks[langgraph]")

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from teams_native_fixtures import exercise_history

from databricks_agentkit.langgraph import session_store
from databricks_agentkit.teams import MemberState, Persona, TeamError, TeamRuntime
from databricks_agentkit.teams.langgraph import create_runner


class RecordingModel(FakeMessagesListChatModel):
    turns: list = []
    grants: list = []

    def bind_tools(self, tools, **kwargs):
        self.grants.append({t.name for t in tools})
        return self

    async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
        self.turns.append(messages)
        return self._generate(messages, stop, run_manager, **kwargs)


@tool
def lookup() -> str:
    """Look up a private fact."""
    return "private tool output"


@pytest.mark.asyncio
async def test_parent_waits_in_parallel_and_only_returns_final_text():
    model = RecordingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {"id": "1", "name": "team_spawn", "args": {"persona": "check", "task": "A"}},
                    {"id": "2", "name": "team_spawn", "args": {"persona": "check", "task": "B"}},
                    {"id": "3", "name": "lookup", "args": {}},
                ],
            ),
            AIMessage(
                "",
                tool_calls=[
                    {"id": "4", "name": "team_wait", "args": {"timeout": 5}},
                    {"id": "5", "name": "team_wait", "args": {"timeout": 5}},
                ],
            ),
            AIMessage(
                content=[
                    {"type": "reasoning", "text": "private"},
                    {"type": "text", "text": "public"},
                ]
            ),
        ]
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
    messages = model.turns[-1]
    assert messages[0].content == "Delegate\n\nRoster: check"
    assert "secret prompt" not in str(messages)
    outputs = {m.tool_call_id: m.content for m in messages if m.type == "tool"}
    assert outputs["3"] == "private tool output"
    assert {json.loads(outputs[i])["result"] for i in ("4", "5")} == {"private A", "private B"}


@pytest.mark.asyncio
@pytest.mark.parametrize("wrapped", [False, True])
async def test_signed_reasoning_replayed_after_tool_call(monkeypatch, wrapped):
    from unittest.mock import AsyncMock

    pytest.importorskip("databricks_langchain", reason="Requires databricks-agentbricks[langgraph]")
    from databricks_langchain import ChatDatabricks
    from openai.types.chat import ChatCompletion

    from databricks_agentkit.langgraph.messages import gateway_messages

    class WrappedChat(ChatDatabricks):
        def _prepare_inputs(self, messages, *args, **kwargs):
            return super()._prepare_inputs(gateway_messages(messages), *args, **kwargs)

    blocks = [
        {"type": "reasoning", "summary": [{"type": "summary_text", "text": "", "signature": "sig"}]}
    ]
    call = {"id": "1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}

    def response(content, calls):
        message = {"role": "assistant", "content": content, "tool_calls": calls}
        return ChatCompletion.model_validate(
            {
                "id": "reply",
                "created": 0,
                "model": "claude",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if calls else "stop",
                        "message": message,
                    }
                ],
            }
        )

    client = AsyncMock()
    complete = client.chat.completions.create
    complete.side_effect = [response(json.dumps(blocks), [call]), response("public", [])]
    monkeypatch.setattr(ChatDatabricks, "async_client", client)
    chat = WrappedChat if wrapped else ChatDatabricks
    model = chat.model_construct(model="claude", extra_params={})
    factory = create_runner(model=model, tools=[lookup])

    async def main(ctx, turn):
        return await factory(ctx.state)(ctx, turn)

    async with TeamRuntime(personas={}).open() as team:
        assert await team.run(main=main, prompt="start") == "public"

    assistant, result = complete.await_args.kwargs["messages"][-2:]
    assert assistant["content"] == blocks
    assert assistant["tool_calls"][0]["id"] == result["tool_call_id"] == "1"


@pytest.mark.asyncio
@pytest.mark.parametrize("durable", [False, True])
async def test_same_model_children_have_private_history_and_no_parent_grants(monkeypatch, durable):
    model = RecordingModel(responses=[AIMessage(text) for text in ("one", "two", "three")])
    factory = create_runner(model=model, tools=[lookup], instructions="private parent instructions")
    receipt = await exercise_history(monkeypatch, session_store, factory, durable)

    first, second, followup = model.turns
    assert [m.content for m in first] == ["Check facts", "first private task"]
    assert [m.content for m in second] == ["Check facts", "second private task"]
    assert [m.content for m in followup[:-1]] == ["Check facts", "first private task", "one"]
    [message] = json.loads(followup[-1].content)
    assert message["id"] == receipt.id and message["body"] == {"next": 42}
    assert model.grants == [{"team_send", "team_list_agents", "team_wait"}] * 3


def test_reserved_tools_cannot_be_granted():
    with pytest.raises(ValueError, match="team_"):
        create_runner(
            model=RecordingModel(responses=[]),
            tools=[lookup.model_copy(update={"name": "team_spawn"})],
        )(MemberState("member"))


@pytest.mark.asyncio
async def test_child_can_use_explicit_grants_and_scoped_memory(monkeypatch):
    from memory_tools_test import FakeMemoryApi

    api = FakeMemoryApi()
    monkeypatch.setattr("databricks_agentkit.langgraph.memory.workspace_client", object)
    monkeypatch.setattr("databricks_agentkit.client._AgentBricksApiClient", lambda *a, **kw: api)
    model = RecordingModel(
        responses=[
            AIMessage(
                "",
                tool_calls=[
                    {"id": "1", "name": "recall", "args": {"query": "units"}},
                    {"id": "2", "name": "lookup", "args": {}},
                ],
            ),
            AIMessage("checked"),
        ]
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
    assert model.turns[-1][-1].content == "private tool output"


@pytest.mark.asyncio
async def test_interrupt_does_not_publish_partial_assistant_text():
    from langgraph.types import interrupt

    @tool
    def gated() -> str:
        """Request approval before proceeding."""
        return interrupt("Approve?")

    model = RecordingModel(
        responses=[
            AIMessage("private draft", tool_calls=[{"id": "1", "name": "gated", "args": {}}]),
        ]
    )
    factory = create_runner(model=model, tools=[gated])

    async def main(ctx, turn):
        return await factory(ctx.state)(ctx, turn)

    async with TeamRuntime(personas={}).open() as team:
        with pytest.raises(TeamError, match="interrupted"):
            await team.run(main=main, prompt="start")


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [Decimal("123.45"), {"nested": float("nan")}, float("inf")])
async def test_wait_reports_unsupported_result_without_exposing_it(value):
    model = RecordingModel(
        responses=[
            AIMessage("", tool_calls=[{"id": "1", "name": "team_wait", "args": {"timeout": 5}}]),
            AIMessage("public"),
        ]
    )

    async def worker(ctx, turn):
        return value

    async def main(ctx, turn):
        child = await ctx.spawn("check", "task")
        runner = create_runner(model=model)(ctx.state)
        assert await runner(ctx, turn) == "public"
        return child

    async with TeamRuntime(personas={"check": Persona("", lambda _: worker)}).open() as team:
        child = await team.run(main=main, prompt="start")
    event = json.loads(model.turns[-1][-1].content)
    assert event["agent"]["id"] == child.id
    assert event["turn_id"] == child.turn_id
    assert event["error"] == {"code": "unsupported_result"}
    assert "result" not in event
