"""The ADK model calls the workspace AI Gateway with fresh Databricks auth on every request."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

pytest.importorskip("google.adk", reason="Requires databricks-agentbricks[google-adk]")

from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.genai import types  # noqa: E402
from google_adk_fixtures import gateway  # noqa: E402, F401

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
    assert all(bool(request["body"].get("stream")) is stream for request in requests)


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
