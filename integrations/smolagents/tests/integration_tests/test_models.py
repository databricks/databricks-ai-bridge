"""Live: DatabricksModel on Unity Gateway, one model service per family (Claude, GPT, Gemini)."""

from __future__ import annotations

import pytest
from smolagents import ChatMessage, MessageRole, ToolCallingAgent, tool

from databricks_smolagents import DatabricksModel

FAMILIES = ["claude", "gpt", "gemini"]
PING = [
    ChatMessage(
        role=MessageRole.USER,
        content=[{"type": "text", "text": "Reply with exactly the word: pong"}],
    )
]


@tool
def get_population(city: str) -> int:
    """Population of a city.

    Args:
        city: City name, e.g. Paris.
    """
    return {"paris": 2_100_000, "lyon": 520_000}.get(city.lower(), 0)


def test_smoke_generate(w, models):
    """One call per auth mode (the representative smoke test)."""
    message = DatabricksModel(models["claude"], workspace_client=w).generate(PING)
    assert "pong" in message.content.lower()
    assert message.token_usage.input_tokens > 0


@pytest.mark.parametrize("family", FAMILIES)
def test_generate_with_stop_sequences(w, models, family):
    model = DatabricksModel(models[family], workspace_client=w)
    message = model.generate(PING, stop_sequences=["<end_code>"])
    assert isinstance(message.content, str) and "pong" in message.content.lower()


@pytest.mark.parametrize("family", FAMILIES)
def test_streaming(w, models, family):
    model = DatabricksModel(models[family], workspace_client=w)
    text = "".join(
        delta.content or "" for delta in model.generate_stream(PING, stop_sequences=["<end_code>"])
    )
    assert "pong" in text.lower()


@pytest.mark.parametrize("family", FAMILIES)
def test_tool_calling_agent(w, models, family):
    agent = ToolCallingAgent(
        tools=[get_population],
        model=DatabricksModel(models[family], workspace_client=w),
        max_steps=5,
    )
    answer = agent.run(
        "What is the combined population of Paris and Lyon? Use the tool, answer with a number."
    )
    assert "2620000" in str(answer).replace(",", "").replace("_", "").replace(" ", "")


@tool
def get_city_code(city: str) -> str:
    """Code of a city.

    Args:
        city: City name.
    """
    return {"paris": "PAR-77"}.get(city.lower(), "UNK-0")


@tool
def get_region_for_code(code: str) -> str:
    """Region of a city code.

    Args:
        code: A code from get_city_code.
    """
    return {"PAR-77": "REGION-IDF"}.get(code, "REGION-UNK")


@tool
def get_region_budget(region: str) -> int:
    """Budget of a region.

    Args:
        region: A region from get_region_for_code.
    """
    return {"REGION-IDF": 9100}.get(region, 0)


@pytest.mark.parametrize("family", FAMILIES)
def test_sequential_tool_calls(w, models, family):
    """Multi-turn tool use: smolagents replays earlier turns as text, so no reasoning or signature round-trip."""
    agent = ToolCallingAgent(
        tools=[get_city_code, get_region_for_code, get_region_budget],
        model=DatabricksModel(models[family], workspace_client=w),
        max_steps=8,
    )
    agent.run(
        "Find the budget of the region Paris belongs to, using the tools one at a time. Answer with a number."
    )
    calls = [
        call.name
        for step in agent.memory.steps
        for call in (getattr(step, "tool_calls", None) or [])
    ]
    assert {"get_city_code", "get_region_for_code", "get_region_budget"} <= set(calls)
    assert not [step for step in agent.memory.steps if getattr(step, "error", None)]


def test_gpt_responses_api_keeps_reasoning_with_tools(w, models):
    model = DatabricksModel(
        models["gpt"], workspace_client=w, api="responses", reasoning={"effort": "medium"}
    )
    agent = ToolCallingAgent(
        tools=[get_city_code, get_region_for_code, get_region_budget], model=model, max_steps=8
    )
    agent.run(
        "Find the budget of the region Paris belongs to, using the tools one at a time. Answer with a number."
    )
    calls = [
        call.name
        for step in agent.memory.steps
        for call in (getattr(step, "tool_calls", None) or [])
    ]
    assert "get_region_budget" in calls
    assert not [step for step in agent.memory.steps if getattr(step, "error", None)]


def test_gpt_responses_api_streaming(w, models):
    model = DatabricksModel(models["gpt"], workspace_client=w, api="responses")
    text = "".join(delta.content or "" for delta in model.generate_stream(PING))
    assert "pong" in text.lower()
