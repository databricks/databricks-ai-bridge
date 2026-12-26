from functools import lru_cache
from typing import Any
from uuid import uuid4

from google.adk.agents import LlmAgent
from google.adk.runners import Runner
from google.genai import types

from databricks_agentkit.google_adk import chat_model, session_service

# A Unity Catalog AI Gateway model service; chat_model calls it with the profile's Databricks auth.
MODEL = "system.ai.claude-sonnet-5-5"


@lru_cache(maxsize=1)
def _runner() -> Runner:
    # Build the agent once, not on every request.
    agent = LlmAgent(
        name="agent", instruction="You are a helpful assistant.", model=chat_model(MODEL)
    )
    return Runner(
        app_name="agent",
        agent=agent,
        session_service=session_service(),
        auto_create_session=True,
    )


async def invoke(messages: list[dict[str, Any]]) -> dict[str, Any]:
    # Stateless: each request is a new ADK session, and its messages become one user turn.
    parts = [
        types.Part(text=message["content"])
        for message in messages
        if isinstance(message.get("content"), str) and message["content"]
    ]
    text = ""
    runner = _runner()
    session_id = str(uuid4())
    try:
        async for event in runner.run_async(
            user_id="agent",
            session_id=session_id,
            new_message=types.Content(role="user", parts=parts),
        ):
            if event.author != "user" and event.content and not event.partial:
                text += "".join(
                    part.text
                    for part in event.content.parts or []
                    if part.text and not part.thought
                )
    finally:
        # Drop the one-off session so the process doesn't keep every conversation.
        await runner.session_service.delete_session(
            app_name="agent", user_id="agent", session_id=session_id
        )
    return {"output": [{"role": "assistant", "content": text}]}
