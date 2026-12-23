"""The ADK model calls the workspace AI Gateway with fresh Databricks auth on every request."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")

from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import (  # noqa: E402, F401
    CLAUDE_SIGNATURE,
    claude5_gateway,
    claude_reasoning,
    gateway,
)

from databricks_agentkit.google_adk import chat_model  # noqa: E402


class _RotatingAuth:
    """A workspace client whose token changes on every authenticate(), like refreshed OAuth."""

    def __init__(self, host):
        self.calls = 0
        self.config = SimpleNamespace(host=f"{host}/", authenticate=self._authenticate)

    def _authenticate(self):
        self.calls += 1
        return {"Authorization": f"Bearer token-{self.calls}"}


def _request(text):
    return LlmRequest(contents=[types.Content(role="user", parts=[types.Part(text=text)])])


async def _reply(model, stream):
    responses = [
        response async for response in model.generate_content_async(_request("hi"), stream)
    ]
    return "".join(
        part.text
        for response in responses
        if not response.partial
        for part in (response.content.parts if response.content else [])
        if part.text
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_model_calls_the_gateway_with_fresh_auth(gateway, monkeypatch, stream):
    url, requests = gateway
    monkeypatch.setenv("DATABRICKS_WORKSPACE_ID", "123")
    client = _RotatingAuth(url)
    model = chat_model("system.ai.claude-sonnet-5-5", workspace_client=cast(Any, client))

    assert await _reply(model, stream) == "Hello"
    assert await _reply(model, stream) == "Hello"

    assert [request["path"] for request in requests] == [
        "/ai-gateway/mlflow/v1/chat/completions"
    ] * 2
    assert [request["headers"]["authorization"] for request in requests] == [
        "Bearer token-1",
        "Bearer token-2",
    ]
    assert all(request["headers"]["x-databricks-org-id"] == "123" for request in requests)
    assert all(request["body"]["model"] == "system.ai.claude-sonnet-5-5" for request in requests)
    # Non-streaming calls stream too, so Claude's reasoning parts are split before LiteLLM reads them.
    assert all(request["body"].get("stream") is True for request in requests)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_chat_model_retries_the_gateway_rate_limit(gateway, stream):
    from google_adk_fixtures import _Gateway

    url, requests = gateway
    # More 429s than the OpenAI client's default 2 retries absorb.
    _Gateway.throttled = 4
    model = chat_model(
        "system.ai.claude-sonnet-5-5", workspace_client=cast(Any, _RotatingAuth(url))
    )

    assert await _reply(model, stream) == "Hello"
    assert len(requests) == 5


def _get_current_time() -> str:
    """Return the current time."""
    return "12:00"


@pytest.mark.asyncio
@pytest.mark.parametrize("streaming", [False, True])
async def test_claude5_reasoning_is_split_out_and_signed_back_after_a_tool_call(
    claude5_gateway, streaming
):
    from google.adk.agents import LlmAgent
    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.adk.tools import FunctionTool

    url, requests = claude5_gateway
    client = SimpleNamespace(
        config=SimpleNamespace(host=url, authenticate=lambda: {"Authorization": "Bearer t"})
    )
    agent = LlmAgent(
        name="agent",
        model=chat_model("system.ai.claude-sonnet-5-5", workspace_client=cast(Any, client)),
        tools=[FunctionTool(_get_current_time)],
    )
    runner = Runner(
        app_name="agent",
        agent=agent,
        session_service=InMemorySessionService(),
        auto_create_session=True,
    )
    mode = StreamingMode.SSE if streaming else StreamingMode.NONE
    events = [
        event
        async for event in runner.run_async(
            user_id="alice",
            session_id="s-1",
            new_message=types.UserContent("What time is it?"),
            run_config=RunConfig(streaming_mode=mode),
        )
        if not event.partial
    ]

    # The reasoning becomes signed thought parts; the reply text is only the answer.
    parts = [part for event in events if event.content for part in event.content.parts or []]
    assert [part.text for part in parts if part.text and not part.thought] == ["It is noon."]
    assert [part.text for part in parts if part.thought] == ["Check the clock.", "Answer now."]
    # The tool-calling turn goes back with its signed reasoning, in the gateway's shape.
    assert len(requests) == 2
    [call_turn] = [m for m in requests[1]["body"]["messages"] if m["role"] == "assistant"]
    assert call_turn["content"] == claude_reasoning("Check the clock.", CLAUDE_SIGNATURE)
    assert call_turn["tool_calls"][0]["id"] == "toolu_1"
    assert "reasoning_content" not in call_turn


def test_gateway_messages_only_sign_tool_call_turns():
    import databricks_agentkit.google_adk.models as models

    reasoning = claude_reasoning("Look.", CLAUDE_SIGNATURE)
    token = models._signed_reasoning.set({"toolu_1": reasoning})
    try:
        call = {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{"id": "toolu_1", "type": "function"}],
            "reasoning_content": "Look.",
        }
        answer = {"role": "assistant", "content": "Noon.", "reasoning_content": "Easy."}
        other = {"role": "assistant", "tool_calls": [{"id": "toolu_2", "type": "function"}]}
        user = {"role": "user", "content": "hi"}
        sent = models._gateway_messages([user, call, answer, other])
    finally:
        models._signed_reasoning.reset(token)

    assert sent[0] is user
    assert sent[1]["content"] == [*reasoning, {"type": "text", "text": "Checking."}]
    # A text answer never ends on reasoning: its unsigned summary is dropped, not sent.
    assert sent[2] == {"role": "assistant", "content": "Noon."}
    assert sent[3] == other
    assert call["reasoning_content"] == "Look."  # the caller's message is left as it was built


def test_chat_model_resolves_the_environment_client_once_and_lazily(monkeypatch):
    import databricks_agentkit.google_adk.models as models

    built = []
    monkeypatch.setattr(models, "_environment_client", None)
    monkeypatch.setattr(models, "_default_workspace_client", lambda: built.append(1) or object())

    first = chat_model("system.ai.claude-sonnet-5-5")
    second = chat_model("system.ai.claude-sonnet-5-5")

    assert first.model == "openai/system.ai.claude-sonnet-5-5"
    assert built == []
    # Models built per request share one environment client.
    assert cast(Any, first.llm_client)._client() is cast(Any, second.llm_client)._client()
    assert built == [1]
