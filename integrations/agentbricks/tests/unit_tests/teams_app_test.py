"""The copy-in Teams example runs locally without model or workspace credentials."""

import importlib
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException
from template_fixtures import runtime_client

from databricks_agentkit import DurableAgentServer
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.store import InMemoryRuntimeStore
from databricks_agentkit.teams import TurnFinished


@pytest.fixture
def demo(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[2]))
    for key in ("BACKEND", "SESSION_STORE", "MEMORY_STORE", "ENDPOINT", "TEST_POSTGRES"):
        monkeypatch.delenv(f"TEAM_{key}", raising=False)
    return importlib.import_module("examples.teams_app")


@pytest.mark.asyncio
async def test_managed_demo_returns_only_the_main_answer(demo, monkeypatch) -> None:
    monkeypatch.setenv("TEAM_SESSION_STORE", "sessions")
    monkeypatch.setenv("TEAM_MEMORY_STORE", "memory")
    invocation_id = str(uuid4())
    sessions = set()

    class Assistant:
        def __call__(self, state):
            async def main(ctx, turn):
                assert ctx.me.run_id == invocation_id
                sessions.add(state.session_id)
                assert "researcher" in ctx.prompt
                child = await ctx.spawn("researcher", turn.task)
                event = await ctx.wait(timeout=2)
                assert event == TurnFinished(child, child.turn_id, "completed", "private")
                return "summary"

            return main

        def for_child(self):
            return lambda state: research

    async def research(ctx, turn):
        assert turn.task == "compare"
        assert ctx.state.session_store == "sessions"
        assert ctx.state.memory_store == "memory"
        assert ctx.state.memory_scope == ctx.state.session_id == ctx.me.id
        sessions.add(ctx.state.session_id)
        return "private"

    def runner(model):
        assert model == "selected"
        return Assistant()

    app = DurableAgentServer(runtime_store=InMemoryRuntimeStore())
    app.invoke(demo.managed(runner, "default"))
    payload = {"model": "selected", "messages": [{"role": "user", "content": "compare"}]}
    async with runtime_client(app) as client:
        response = await client.post(
            "/api/invocations",
            json={"id": invocation_id, "session_id": "chat", "input": payload},
        )
        message = {"role": "assistant", "content": "summary"}
        assert response.json()["output"] == {"output": [message], "status": "completed"}
        events = await client.get(f"/api/invocations/{invocation_id}/events")
        assert "summary" in events.text and "private" not in events.text
        invocation_id = str(uuid4())
        payload["actor"] = "chat"
        followup = await client.post(
            "/api/invocations",
            json={"id": invocation_id, "session_id": "chat", "input": payload},
        )
        assert followup.json()["output"] == response.json()["output"]
        invalid = await client.post(
            "/api/invocations",
            json={
                "id": str(uuid4()),
                "session_id": "chat",
                "input": {"model": "selected", "messages": []},
            },
        )
        assert invalid.status_code == 400
    assert len(sessions) == 4 and "chat" not in sessions


@pytest.mark.asyncio
async def test_custom_demo_accepts_only_a_fresh_text_request(demo, monkeypatch) -> None:
    async def main(ctx, turn):
        assert ctx.state.session_store is None and ctx.state.memory_store is None
        return turn.task

    class Assistant:
        def __call__(self, state):
            return main

        def for_child(self):
            return lambda state: pytest.fail("A simple answer should not launch a child")

    assistant = Assistant()
    messages = [{"role": "user", "content": "hello"}]
    assert await demo.answer(messages, assistant) == {
        "output": [{"role": "assistant", "content": "hello"}]
    }
    with pytest.raises(HTTPException, match="one user message") as exc:
        await demo.answer(messages * 2, assistant)
    assert exc.value.status_code == 422
    monkeypatch.setenv("TEAM_BACKEND", "typo")
    with pytest.raises(ValueError, match="TEAM_BACKEND"):
        await demo.answer(messages, assistant)


@pytest.mark.asyncio
@pytest.mark.parametrize("recovery,resume", [(True, None), (False, {"decisions": []})])
async def test_demo_never_replays_or_approves_work(demo, recovery, resume) -> None:
    def unexpected(model):
        pytest.fail("No model may start")

    invoke = demo.managed(unexpected, "default")
    with pytest.raises(AuthError, match="fresh"):
        await invoke({"resume": resume}, SimpleNamespace(is_recovery=recovery))
