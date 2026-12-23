"""Copy this and teams.py into the app's agent package. See docs/teams-app.md."""

from __future__ import annotations

import argparse
import logging
import os
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException

from databricks_agentkit import InvocationContext, start_trace, workspace_client, workspace_headers
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.types import InvocationHook, JsonObject, JsonValue
from databricks_agentkit.teams import AgentRef, MemberState, Persona, RunnerFactory, Team

from .teams import BACKENDS

MAIN = """Answer simple questions yourself. For a comparison, use team_spawn to ask a
researcher about each option separately. Use team_wait to collect each completed result
before synthesizing one answer. Check the agent and turn IDs. Report any missing result
instead of inventing one. Keep private messages and routing details out of the answer."""


def openai_runner(*, gateway: bool) -> Callable[[str], RunnerFactory]:
    """Share one app-scoped client across requests, but never a member's history."""
    from agents import OpenAIChatCompletionsModel
    from databricks_openai import AsyncDatabricksOpenAI

    from databricks_agentkit.openai import chat_model
    from databricks_agentkit.teams.openai import create_runner

    client = AsyncDatabricksOpenAI(
        workspace_client=workspace_client(),
        default_headers=workspace_headers() or None,
        use_ai_gateway=gateway,
    )

    def build(model: str) -> RunnerFactory:
        # Older gateway adapters return a model name instead of an Agents SDK model.
        native = chat_model(model) if gateway else model
        if isinstance(native, str):
            native = OpenAIChatCompletionsModel(model=native, openai_client=client)
        return create_runner(model=native)

    return build


async def member_state(invocation: Any, agent: AgentRef) -> MemberState:
    logging.getLogger(__name__).info(
        "Team run=%s member=%s persona=%s", agent.run_id, agent.id, agent.persona
    )
    return MemberState(
        session_id=agent.id,
        session_store=os.getenv("TEAM_SESSION_STORE") or None,
        memory_store=os.getenv("TEAM_MEMORY_STORE") or None,
        memory_scope=agent.id,
    )


def _prompt(messages: Any) -> str | None:
    if isinstance(messages, list) and len(messages) == 1:
        message = messages[0]
        if isinstance(message, dict) and message.get("role") == "user":
            text = message.get("content")
            if isinstance(text, str) and text.strip():
                return text
    return None


async def answer(
    messages: Any, assistant: RunnerFactory, *, invocation: InvocationContext | None = None
) -> JsonObject:
    """Return one final message and keep child turns off the HTTP event stream."""
    prompt = _prompt(messages)
    if prompt is None:
        detail = "This demo accepts one user message with nonempty text"
        if invocation is not None:
            raise AuthError("INVALID_INPUT", detail, 400)
        raise HTTPException(status_code=422, detail=detail)
    backend = os.getenv("TEAM_BACKEND", "memory")
    if backend not in BACKENDS:
        raise ValueError("Choose memory or lakebase for TEAM_BACKEND")
    args = argparse.Namespace(
        schema=os.getenv("TEAM_SCHEMA"),
        endpoint=os.getenv("TEAM_ENDPOINT"),
        test_postgres=os.getenv("TEAM_TEST_POSTGRES") == "1",
    )
    if args.endpoint and args.test_postgres:
        raise ValueError("Choose either TEAM_ENDPOINT or TEAM_TEST_POSTGRES")
    async with BACKENDS[backend](args) as communication:
        team = Team(
            main=Persona(MAIN, assistant),
            personas={"researcher": "Analyze one option. Return a concise benefit and risk."},
            when_to_use={"researcher": "Independent analysis of one option in a comparison"},
            communication=communication,
            state=member_state,
        )
        text = await team.run(prompt, invocation=invocation)
    message: JsonObject = {"role": "assistant", "content": text}
    if invocation is not None:
        await invocation.emit({"type": "message", "message": message})
        return {"output": [message], "status": "completed"}
    return {"output": [message]}


def managed(runner_for: Callable[[str], RunnerFactory], default_model: str) -> InvocationHook:
    """Adapt the generated chat UI's one-message request to Team.run."""

    async def invoke(value: JsonValue, context: InvocationContext) -> JsonObject:
        if context.is_recovery or not isinstance(value, dict) or value.get("resume") is not None:
            raise AuthError(
                "INVALID_INPUT",
                "Start a fresh team request. Recovery and approval are unsupported.",
                400,
            )
        if not context.session_id:
            raise AuthError("INVALID_INPUT", "A top-level session_id is required", 400)
        model = value.get("model", default_model)
        if not isinstance(model, str) or not model.strip():
            raise AuthError("INVALID_INPUT", "Expected a model name", 400)
        with start_trace(name="team", session_id=context.session_id) as span:
            output = await answer(value.get("messages"), runner_for(model), invocation=context)
            if span is not None:
                span.set_outputs(output)
            return output

    return invoke
