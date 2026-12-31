"""Smoke tests for the agent.

Hermetic: a scripted ADK model stands in for the Databricks-hosted one, so these drive the real
``run_agent``, runtime adapter, session service, and tool-confirmation flow with no Databricks auth.
"""

from types import SimpleNamespace

import pytest
from agent.tools import all_tools
from google.adk.models.base_llm import BaseLlm
from google.adk.models.llm_response import LlmResponse
from google.adk.tools import FunctionTool
from google.genai import types

import databricks_agentkit.google_adk.sessions as sessions
from databricks_agentkit.runtime.auth import AuthError


class ScriptedModel(BaseLlm):
    """Replies with the next scripted turn and records every request it saw."""

    model: str = "scripted"
    turns: list = []
    requests: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.requests.append(llm_request)
        parts = self.turns.pop(0)
        text = "".join(part.text for part in parts if part.text)
        if stream and text:
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(text=text)]), partial=True
            )
        yield LlmResponse(content=types.Content(role="model", parts=parts))


def _text(value):
    return types.Part(text=value)


def _call(name, args, call_id):
    return types.Part(function_call=types.FunctionCall(id=call_id, name=name, args=args))


@pytest.fixture
def model(monkeypatch, tmp_path):
    import agent.agent as agent_module

    (tmp_path / "agent.toml").write_text(
        'schema_version = 1\n\n[agent]\nframework = "google-adk"\nserver = "agentbricks"\n'
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    for name in ("AGENT_SESSION_STORE", "AGENT_MEMORY_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(sessions, "_local_service", None)
    scripted = ScriptedModel(turns=[], requests=[])
    monkeypatch.setattr(agent_module, "chat_model", lambda _name: scripted)
    return scripted


def _context(session_id="session-1"):
    emitted = []

    async def emit(event):
        emitted.append(event)

    return (
        SimpleNamespace(
            session_id=session_id, invocation_id="inv-1", attempt=1, emit=emit, request_auth=None
        ),
        emitted,
    )


def test_tools_autoregister():
    tools = all_tools()
    assert all(isinstance(t, FunctionTool) for t in tools)
    assert {"get_current_time", "send_message"} <= {t.name for t in tools}


@pytest.mark.asyncio
async def test_gated_tool_needs_approval():
    # The gated demo tool must exist, be listed for approval, and require confirmation, or the
    # approval demo does nothing.
    from agent.agent import REQUIRE_APPROVAL

    assert "send_message" in REQUIRE_APPROVAL
    send = next(t for t in all_tools() if t.name == "send_message")
    assert await send.check_require_confirmation({}, None) is True


@pytest.mark.asyncio
async def test_invoke_streams_delta_then_message(model):
    from runtime.adapter import invoke

    model.turns = [[_text("Hello there")]]
    context, emitted = _context()

    result = await invoke({"messages": [{"role": "user", "content": "hi"}]}, context)

    assert [event["type"] for event in emitted] == ["delta", "message"]
    assert emitted[0]["content"] == "Hello there"
    assert result == {
        "output": [{"role": "assistant", "content": "Hello there"}],
        "status": "completed",
    }


@pytest.mark.asyncio
async def test_second_turn_sees_first_turn(model):
    from runtime.adapter import invoke

    model.turns = [[_text("Noted, your name is Ada.")], [_text("Your name is Ada.")]]
    await invoke({"messages": [{"role": "user", "content": "My name is Ada."}]}, _context()[0])
    await invoke({"messages": [{"role": "user", "content": "What is my name?"}]}, _context()[0])

    seen = [
        part.text for content in model.requests[-1].contents for part in content.parts if part.text
    ]
    assert seen == ["My name is Ada.", "Noted, your name is Ada.", "What is my name?"]


@pytest.mark.asyncio
@pytest.mark.parametrize(("decision", "expected"), [("approve", "Message sent"), ("reject", "rejected")])
async def test_gated_tool_pauses_and_resumes(model, decision, expected):
    from runtime.adapter import invoke

    model.turns = [
        [_call("send_message", {"recipient": "bob", "body": "hi"}, "call-1")],
        [_text("Done.")],
    ]
    paused = await invoke({"messages": [{"role": "user", "content": "Message bob"}]}, _context()[0])

    assert paused["status"] == "interrupted"
    interrupt = paused["output"][-1]
    assert interrupt["type"] == "interrupt"
    assert interrupt["value"]["action_requests"] == [
        {"name": "send_message", "args": {"recipient": "bob", "body": "hi"}, "call_id": "call-1"}
    ]

    resumed = await invoke(
        {"resume": {"decisions": [{"type": decision, "call_id": "call-1"}]}}, _context()[0]
    )

    assert resumed["status"] == "completed"
    tool_output = next(item for item in resumed["output"] if item.get("role") == "tool")
    assert expected in tool_output["content"]
    assert resumed["output"][-1] == {"role": "assistant", "content": "Done."}


@pytest.mark.asyncio
async def test_pending_approval_blocks_a_new_turn_and_bad_decisions(model):
    from runtime.adapter import invoke

    model.turns = [[_call("send_message", {"recipient": "bob", "body": "hi"}, "call-1")]]
    await invoke({"messages": [{"role": "user", "content": "Message bob"}]}, _context()[0])

    with pytest.raises(ValueError, match="Resolve the pending approval"):
        await invoke({"messages": [{"role": "user", "content": "Something else"}]}, _context()[0])
    with pytest.raises(AuthError, match="mismatched pending tool call"):
        await invoke(
            {"resume": {"decisions": [{"type": "approve", "call_id": "other"}]}}, _context()[0]
        )


@pytest.mark.asyncio
async def test_resume_without_a_pause_fails(model):
    from runtime.adapter import invoke

    with pytest.raises(RuntimeError, match="No paused run"):
        await invoke(
            {"resume": {"decisions": [{"type": "approve", "call_id": "call-1"}]}}, _context()[0]
        )


@pytest.mark.asyncio
async def test_recover_adds_the_recovery_instruction(model):
    from runtime.adapter import recover

    model.turns = [[_text("Recovered.")]]
    await recover({"messages": [{"role": "user", "content": "hi"}]}, _context()[0])

    parts = [part.text for part in model.requests[0].contents[-1].parts]
    assert parts[0].startswith("This is a recovery attempt")
    assert parts[1] == "hi"
