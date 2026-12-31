import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from databricks.sdk import WorkspaceClient
from google.adk.agents import LlmAgent
from google.adk.agents.run_config import RunConfig, StreamingMode
from google.adk.apps import App
from google.adk.events import Event
from google.adk.runners import Runner
from google.adk.tools.base_toolset import BaseToolset
from google.genai import types

from agent.mcps import build_mcp_toolsets

# Importing the tools package auto-registers every tool module.
from agent.tools import all_tools
from databricks_agentkit import workspace_client
from databricks_agentkit.google_adk import (
    approval_message,
    approval_plugin,
    chat_model,
    configure_tracing,
    genie_tools,
    mcp_toolsets,
    memory_tools,
    pending_approvals,
    session_service,
    start_trace,
    tracing_plugin,
)
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import resolve_model_service

logger = logging.getLogger(__name__)

# A Unity Catalog AI Gateway model service, served from the `system.ai` schema and called through the
# gateway's OpenAI-compatible route (see databricks_agentkit.google_adk.chat_model). Swap for any
# `system.ai.*` model service your workspace exposes; the demo chat app's picker lists what's
# available. `agentbricks experimental models bind` swaps this for a model service you own (wired in
# by `agentbricks deploy` as AGENT_MODEL_SERVICE_AGENT), so `agentbricks experimental models upgrade`
# can change the model without a code change.
MODEL = resolve_model_service() or "system.ai.claude-sonnet-5-5"

# Tools that require human approval before they run. Add a tool's name here and the agent pauses when
# the model calls it, emitting an `interrupt` event; the client resumes by sending `resume` with the
# same session id. Local tools also declare `require_confirmation=True` (see agent/tools/). For
# CLI-declared MCP tools, this set gates their exposed tool names.
REQUIRE_APPROVAL = {"send_message"}

# The ADK app name. It matches this package's name, which ADK checks the app name against.
APP_NAME = "agent"


def configure() -> None:
    """Wire up global state; call once at server startup (not at import)."""
    _check_databricks_auth()
    configure_tracing()


def _check_databricks_auth() -> None:
    """Fail fast at startup with a clear message if Databricks auth isn't configured.

    Without this, a missing/invalid profile only surfaces on the first model call, as a generic SDK
    error buried in a request traceback. Resolving a WorkspaceClient here validates the same config
    the model client uses, so the failure is immediate and actionable.
    """
    try:
        workspace_client()
    except Exception as e:
        profile = os.getenv("DATABRICKS_CONFIG_PROFILE")
        target = (
            f"profile {profile!r}" if profile else "the DEFAULT profile / DATABRICKS_HOST+TOKEN"
        )
        raise RuntimeError(
            f"Databricks auth is not configured — the agent can't call the model. Tried {target}.\n"
            "Fix one of:\n"
            "  • set DATABRICKS_CONFIG_PROFILE in .env to a profile from `databricks auth profiles`, or\n"
            "  • run `databricks auth login --profile <name>` to create one, or\n"
            "  • set DATABRICKS_HOST and DATABRICKS_TOKEN in .env.\n"
            f"(underlying error: {e})"
        ) from e


def create_agent(
    actor: str,
    toolsets: list[BaseToolset] | None = None,
    model: str | None = None,
    *,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
) -> LlmAgent:
    """Build the ADK agent: tools, memory, MCP toolsets, and model."""
    return LlmAgent(
        name=APP_NAME,
        instruction="You are a helpful assistant.",
        model=chat_model(model or MODEL),
        tools=[
            *all_tools(),
            *memory_tools(actor),
            *genie_tools(workspace_client_for=workspace_client_for),
            *(toolsets or []),
        ],
    )


def user_message(messages: list[Any]) -> types.Content:
    """Turn the invocation's messages into the one user message ADK appends to the session."""
    parts = [types.Part(text=text) for message in messages if (text := _text(message))]
    if not parts:
        raise ValueError("messages must include text")
    return types.Content(role="user", parts=parts)


def _text(message: Any) -> str:
    content = message.get("content") if isinstance(message, dict) else message
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return content if isinstance(content, str) else ""


@asynccontextmanager
async def run_agent(
    messages: list[Any],
    *,
    session_id: str,
    actor: str | None = None,
    model: str | None = None,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
    resume: dict[str, Any] | None = None,
) -> AsyncIterator[AsyncIterator[Event]]:
    """Run the agent and expose its native ADK event stream.

    This is the framework-native entrypoint. It has no dependency on Agent Bricks request or context
    types, so it can be called from another server, a notebook, or a test harness. A paused tool
    call lives in the session's events (durable when a Session Store is bound); ``resume`` answers it.
    """
    actor = actor or session_id
    service = session_service()
    session = await service.get_session(app_name=APP_NAME, user_id=actor, session_id=session_id)
    pending = pending_approvals(session.events) if session is not None else []
    if resume is not None:
        if not isinstance(resume, dict):
            raise ValueError("resume must be an object")
        if not pending:
            raise RuntimeError(
                "No paused run for this session. If this approval was already accepted, "
                "check its invocation status and tool side effects before starting a new turn."
            )
        try:
            new_message = approval_message(pending, resume)
        except ValueError as error:
            raise AuthError("INVALID_APPROVAL", str(error), 400) from error
    else:
        if pending:
            raise ValueError("Resolve the pending approval before starting another turn.")
        new_message = user_message(messages)

    auth_kwargs = {"workspace_client_for": workspace_client_for} if workspace_client_for else {}
    toolsets = mcp_toolsets(
        build_mcp_toolsets(), require_approval=dict.fromkeys(REQUIRE_APPROVAL, True), **auth_kwargs
    )
    agent = create_agent(actor, toolsets, model=model, **auth_kwargs)
    runner = Runner(
        app=App(name=APP_NAME, root_agent=agent, plugins=[tracing_plugin(), approval_plugin()]),
        session_service=service,
        auto_create_session=True,
    )
    try:
        with start_trace(name="invoke", inputs=messages or resume, session_id=session_id) as span:
            events = runner.run_async(
                user_id=actor,
                session_id=session_id,
                new_message=new_message,
                run_config=RunConfig(streaming_mode=StreamingMode.SSE),
            )
            try:
                yield events
            finally:
                await events.aclose()
            if span is not None:
                span.set_outputs({"session_id": session_id})
    finally:
        # Closes the request's MCP toolsets.
        await runner.close()
