"""The `--server custom` Google ADK scaffold's stateless invoke."""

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
from google.adk.sessions import InMemorySessionService  # noqa: E402
from google.genai import types  # noqa: E402

import databricks_agentbricks.cli.init as init_mod  # noqa: E402
import databricks_agentkit.google_adk.sessions as sessions  # noqa: E402


class _ThinkingModel(BaseLlm):
    model: str = "scripted"

    async def generate_content_async(self, llm_request, stream=False):
        parts = [types.Part(text="private reasoning", thought=True), types.Part(text="Hello!")]
        yield LlmResponse(content=types.Content(role="model", parts=parts))


@pytest.fixture
def agent_module(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    dest = tmp_path / "proj"
    result = CliRunner().invoke(
        init_mod.init,
        ["--framework", "google-adk", "--server", "custom", str(dest)],
        obj=SimpleNamespace(output="text", profile=None),
    )
    assert result.exit_code == 0, result.output
    monkeypatch.delenv("AGENT_SESSION_STORE", raising=False)
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(dest))
    monkeypatch.setattr(sessions, "_local_service", None)
    monkeypatch.syspath_prepend(str(dest))

    def _clear():
        for name in list(sys.modules):
            if name.split(".")[0] in ("agent", "runtime"):
                sys.modules.pop(name, None)

    _clear()
    module = importlib.import_module("agent.agent")
    monkeypatch.setattr(module, "chat_model", lambda _name: _ThinkingModel())
    yield module
    _clear()


@pytest.mark.asyncio
async def test_invoke_drops_thoughts_and_its_one_off_session(agent_module):
    result = await agent_module.invoke([{"role": "user", "content": "Hi"}])

    assert result == {"output": [{"role": "assistant", "content": "Hello!"}]}
    service = sessions.session_service()
    assert isinstance(service, InMemorySessionService)
    assert (await service.list_sessions(app_name="agent", user_id="agent")).sessions == []
