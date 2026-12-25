from functools import lru_cache
from typing import Any

from agent_framework import Agent, Message

from databricks_agentkit.microsoft_agent_framework import chat_client

MODEL = "system.ai.claude-sonnet-5-5"


@lru_cache(maxsize=1)
def _agent() -> Agent:
    # Building the gateway client resolves workspace auth; build the agent once, not per request.
    return Agent(chat_client(MODEL), "You are a helpful assistant.", name="Agent")


async def invoke(messages: list[dict[str, Any]]) -> dict[str, Any]:
    response = await _agent().run(
        [Message(role=message["role"], contents=[str(message["content"])]) for message in messages]
    )
    return {"output": [{"role": "assistant", "content": response.text}]}
