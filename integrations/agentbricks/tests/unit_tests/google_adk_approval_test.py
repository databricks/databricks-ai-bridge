"""A Google ADK scaffold's approval flow when the model call after an approval fails."""

from __future__ import annotations

import importlib
import pathlib
import sys
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")

from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.genai import types  # noqa: E402

import databricks_agentbricks.cli.init as init_mod  # noqa: E402
import databricks_agentkit.google_adk.sessions as sessions  # noqa: E402
from databricks_agentkit.google_adk import pending_approvals  # noqa: E402


class _FailsAfterApproval(BaseLlm):
    """Calls ``send_message`` on the first turn, then fails like a rate-limited gateway."""

    model: str = "scripted"
    calls: int = 0

    async def generate_content_async(self, llm_request, stream=False):
        self.calls += 1
        if self.calls > 1:
            raise RuntimeError("REQUEST_LIMIT_EXCEEDED")
        call = types.FunctionCall(
            id="call-1", name="send_message", args={"recipient": "bob", "body": "hi"}
        )
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part(function_call=call)])
        )


def _context():
    async def emit(event):
        pass

    return SimpleNamespace(
        session_id="session-1", invocation_id="inv-1", attempt=1, emit=emit, request_auth=None
    )


@pytest.fixture
def scaffold(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    dest = tmp_path / "proj"
    result = CliRunner().invoke(
        init_mod.init,
        ["--framework", "google-adk", str(dest)],
        obj=SimpleNamespace(output="text", profile=None),
    )
    assert result.exit_code == 0, result.output
    for name in ("AGENT_SESSION_STORE", "AGENT_MEMORY_STORE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(dest))
    monkeypatch.setattr(sessions, "_local_service", None)
    monkeypatch.syspath_prepend(str(dest))

    def _clear():
        for name in list(sys.modules):
            if name.split(".")[0] in ("agent", "runtime"):
                sys.modules.pop(name, None)

    _clear()
    agent_module = importlib.import_module("agent.agent")
    model = _FailsAfterApproval()
    monkeypatch.setattr(agent_module, "chat_model", lambda _name: model)
    yield agent_module, importlib.import_module("runtime.adapter")
    _clear()


@pytest.mark.asyncio
async def test_approval_is_recorded_before_a_failing_follow_up_model_call(scaffold):
    agent_module, adapter = scaffold
    paused = await adapter.invoke(
        {"messages": [{"role": "user", "content": "Message bob"}]}, _context()
    )
    assert paused["status"] == "interrupted"

    resume = {"resume": {"decisions": [{"type": "approve", "call_id": "call-1"}]}}
    with pytest.raises(RuntimeError, match="REQUEST_LIMIT_EXCEEDED"):
        await adapter.invoke(resume, _context())

    session = await sessions.session_service().get_session(
        app_name=agent_module.APP_NAME, user_id="session-1", session_id="session-1"
    )
    assert session is not None
    # The decision is in the session, so the approval is not offered again.
    assert pending_approvals(session.events) == []
    # The approved tool ran exactly once (the other response is ADK's placeholder for the pause).
    results = [
        response.response
        for event in session.events
        for response in event.get_function_responses()
        if response.name == "send_message" and "result" in (response.response or {})
    ]
    assert results == [{"result": "Message sent to bob: hi"}]
    # Replaying the decision is refused rather than rerunning the tool.
    with pytest.raises(RuntimeError, match="No paused run"):
        await adapter.invoke(resume, _context())


@pytest.mark.parametrize("call_id", [["call-1"], {"id": "call-1"}, 1, None])
def test_a_non_string_call_id_is_an_invalid_decision(call_id):
    from databricks_agentkit.google_adk import approval_message

    pending = [{"name": "send_message", "args": {}, "call_id": "call-1", "confirmation_id": "c-1"}]
    with pytest.raises(ValueError, match="Invalid approval decision"):
        approval_message(pending, {"decisions": [{"type": "approve", "call_id": call_id}]})


@pytest.mark.asyncio
async def test_a_non_string_call_id_is_a_400_invalid_approval(scaffold):
    from databricks_agentkit.runtime.auth import AuthError

    _agent_module, adapter = scaffold
    await adapter.invoke({"messages": [{"role": "user", "content": "Message bob"}]}, _context())

    resume = {"resume": {"decisions": [{"type": "approve", "call_id": ["call-1"]}]}}
    with pytest.raises(AuthError) as raised:
        await adapter.invoke(resume, _context())

    assert (raised.value.code, raised.value.status_code) == ("INVALID_APPROVAL", 400)


class _RecordsRejection(BaseLlm):
    """Calls ``send_message`` on the first turn, then records the tool results it is shown."""

    model: str = "scripted"
    calls: int = 0
    seen: list = []

    async def generate_content_async(self, llm_request, stream=False):
        self.calls += 1
        if self.calls == 1:
            call = types.FunctionCall(
                id="call-1", name="send_message", args={"recipient": "bob", "body": "hi"}
            )
            yield LlmResponse(
                content=types.Content(role="model", parts=[types.Part(function_call=call)])
            )
            return
        self.seen = [
            part.function_response.response
            for content in llm_request.contents
            for part in content.parts or []
            if part.function_response and part.function_response.name == "send_message"
        ]
        yield LlmResponse(content=types.Content(role="model", parts=[types.Part(text="Ok.")]))


@pytest.mark.asyncio
async def test_a_rejection_message_reaches_the_model(scaffold, monkeypatch):
    agent_module, adapter = scaffold
    model = _RecordsRejection()
    monkeypatch.setattr(agent_module, "chat_model", lambda _name: model)
    await adapter.invoke({"messages": [{"role": "user", "content": "Message bob"}]}, _context())

    decision = {"type": "reject", "call_id": "call-1", "message": "Bob is on leave."}
    result = await adapter.invoke({"resume": {"decisions": [decision]}}, _context())

    assert result["status"] != "interrupted"
    assert model.seen[-1] == {"error": "This tool call is rejected.", "message": "Bob is on leave."}


def test_a_rejection_without_a_message_keeps_the_adk_result():
    from databricks_agentkit.google_adk import approval_message

    pending = [{"name": "send_message", "args": {}, "call_id": "call-1", "confirmation_id": "c-1"}]
    content = approval_message(pending, {"decisions": [{"type": "reject", "call_id": "call-1"}]})
    responses = [
        part.function_response.response for part in content.parts or [] if part.function_response
    ]
    assert responses == [{"confirmed": False}]
