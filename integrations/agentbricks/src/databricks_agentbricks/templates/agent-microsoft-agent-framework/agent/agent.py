import asyncio
import logging
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from functools import lru_cache
from typing import Any
from uuid import uuid4

from agent_framework import (
    Agent,
    AgentResponse,
    AgentResponseUpdate,
    AgentSession,
    Content,
    Message,
    ResponseStream,
)
from databricks.sdk import WorkspaceClient

from agent.mcps import build_mcp_tools

# Importing the tools package auto-registers every tool module.
from agent.tools import all_tools
from databricks_agentkit import workspace_client
from databricks_agentkit.microsoft_agent_framework import (
    ToolSpanMiddleware,
    chat_client,
    configure_tracing,
    genie_tools,
    history_provider,
    mcp_tools,
    memory_tools,
    start_trace,
)
from databricks_agentkit.microsoft_agent_framework.mcp import RequestUserFailure
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import resolve_model_service

logger = logging.getLogger(__name__)

# A Unity Catalog AI Gateway model service, served from the `system.ai` schema and queried through
# the gateway (`<host>/ai-gateway/mlflow/v1`, see chat_client). Swap for any `system.ai.*` model
# service your workspace exposes — the demo chat app's picker lists what's available.
# `agentbricks experimental models bind` swaps this for a model service you own (wired in by `agentbricks deploy`
# as AGENT_MODEL_SERVICE_AGENT), so `agentbricks experimental models upgrade` can change the model without a code
# change.
MODEL = resolve_model_service() or "system.ai.claude-sonnet-5-5"

# Tools that require human approval before they run. Add a tool's name here and the agent pauses when
# the model calls it, emitting an `interrupt` event; the client resumes by sending `resume` with the
# same session id. Local tools also declare `approval_mode="always_require"` (see agent/tools/). For
# CLI-declared MCP tools, this set configures their approval policy using the exposed tool names.
REQUIRE_APPROVAL = {"send_message"}

# How long to wait for one MCP server to connect and list its tools.
_MCP_CONNECT_SECONDS = 30

# Native callers keep pauses local; the example adapter supplies Session Store checkpoints.
_pending_runs: dict[str, dict[str, Any]] = {}


def configure() -> None:
    """Wire up global state; call once at server startup (not at import)."""
    _check_databricks_auth()
    configure_tracing()


def _check_databricks_auth() -> None:
    """Fail fast at startup with a clear message if Databricks auth isn't configured.

    Without this, a missing/invalid profile only surfaces on the first model call — as a generic SDK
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


@lru_cache(maxsize=8)
def _chat_client(model: str):
    # One gateway client per model: it holds the HTTP connection pool and refreshes auth itself.
    return chat_client(model)


def create_agent(
    actor: str,
    session_id: str,
    mcp: list[Any] | None = None,
    model: str | None = None,
    *,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
) -> Agent:
    """Build the Agent Framework agent: tools, memory, MCP tools, history, and model."""
    return Agent(
        _chat_client(model or MODEL),
        "You are a helpful assistant.",
        name="Agent",
        tools=[
            *all_tools(),
            *memory_tools(actor),
            *genie_tools(workspace_client_for=workspace_client_for),
            *(mcp or []),
        ],
        # The transcript: in-process locally, the managed Session Store when one is bound.
        context_providers=[history_provider(session_id, actor)],
        middleware=[ToolSpanMiddleware()],
    )


def approval_requests(response: AgentResponse) -> list[Content]:
    """The tool calls a finished run is waiting on a human decision for."""
    return [
        request
        for request in response.user_input_requests
        if request.type == "function_approval_request"
    ]


def resume_agent(requests: list[Content], resume: dict[str, Any]) -> list[Content]:
    """Turn human decisions on the pending tool calls into Agent Framework approval responses."""
    decisions = resume.get("decisions")
    if not isinstance(decisions, list) or not decisions or len(decisions) != len(requests):
        raise ValueError("Provide exactly one decision for each pending tool call.")
    # Validate the whole batch before applying even its first decision.
    for decision, request in zip(decisions, requests, strict=True):
        if (
            not isinstance(decision, dict)
            or decision.get("type") not in ("approve", "reject")
            or ("message" in decision and not isinstance(decision["message"], str))
            or request.function_call is None
            or decision.get("call_id") != request.function_call.call_id
        ):
            raise ValueError("Invalid approval decision or mismatched pending tool call.")
    return [
        request.to_function_approval_response(approved=decision["type"] == "approve")
        for decision, request in zip(decisions, requests, strict=True)
    ]


def _as_messages(agent_input: list[Any]) -> list[Message]:
    messages = []
    for item in agent_input:
        if isinstance(item, Message):
            messages.append(item)
        elif isinstance(item, dict) and isinstance(item.get("role"), str):
            content = item.get("content")
            if isinstance(content, list):
                content = "".join(
                    part.get("text") or ""
                    for part in content
                    if isinstance(part, dict) and part.get("type") in ("text", "input_text")
                )
            messages.append(Message(role=item["role"], contents=[str(content or "")]))
        else:
            raise ValueError("messages must be objects with a role and content")
    return messages


def _replay_pause(requests: list[Content]) -> ResponseStream:
    """A stream that reports the stored pause again without calling the model."""

    async def updates() -> AsyncIterator[AgentResponseUpdate]:
        yield AgentResponseUpdate(role="assistant", contents=requests)

    return ResponseStream(updates(), finalizer=AgentResponse.from_updates)


@asynccontextmanager
async def run_agent(
    agent_input: list[Any],
    *,
    session_id: str,
    actor: str | None = None,
    model: str | None = None,
    workspace_client_for: Callable[[str], WorkspaceClient] | None = None,
    resume: dict[str, Any] | None = None,
    load_state: Callable[[], Awaitable[Any]] | None = None,
    save_state: Callable[[Any], Awaitable[None]] | None = None,
    invocation_id: str | None = None,
) -> AsyncIterator[ResponseStream]:
    """Run the agent and expose its native streaming result.

    This is the framework-native entrypoint. It has no dependency on Agent Bricks request or context
    types, so it can be called from another server, a notebook, or a test harness. Iterate the
    yielded stream for ``AgentResponseUpdate``s, then ``await stream.get_final_response()``.
    """
    actor = actor or session_id
    invocation_id = invocation_id or str(uuid4())
    snapshot = await load_state() if load_state else _pending_runs.get(session_id)
    if snapshot is not None and snapshot["actor"] != actor:
        raise ValueError("The pending approval belongs to a different actor.")
    if snapshot is not None and snapshot["status"] != "pending":
        if resume is not None or snapshot["invocation_id"] == invocation_id:
            raise RuntimeError(
                "This approval was already accepted and cannot be replayed. "
                "Check its invocation status and tool side effects before starting a new turn."
            )
        snapshot = None
    if resume is not None:
        if not isinstance(resume, dict):
            raise ValueError("resume must be an object")
        if snapshot is None:
            raise RuntimeError("No paused run for this session.")
    elif snapshot is not None and snapshot.get("invocation_id") != invocation_id:
        raise ValueError("Resolve the pending approval before starting another turn.")
    if snapshot is not None:
        model = snapshot["model"]

    async def persist(value: dict[str, Any]) -> None:
        if save_state:
            await save_state(value)
        else:
            _pending_runs[session_id] = value

    auth_kwargs = {"workspace_client_for": workspace_client_for} if workspace_client_for else {}
    tools = mcp_tools(build_mcp_tools(), require_approval=REQUIRE_APPROVAL, **auth_kwargs)
    async with AsyncExitStack() as stack:
        active_tools = []
        for tool in tools:
            try:
                async with asyncio.timeout(_MCP_CONNECT_SECONDS):
                    await stack.enter_async_context(tool)
            except Exception as error:
                if getattr(tool, "request_user", False) is True or isinstance(error, AuthError):
                    raise
                logger.warning(
                    "Failed to connect MCP server %r; continuing without it.",
                    tool.name,
                    exc_info=True,
                )
            else:
                active_tools.extend(tool.functions)

        agent = create_agent(
            actor, session_id, active_tools, model=model, workspace_client_for=workspace_client_for
        )
        session = AgentSession(session_id=session_id)
        messages = _as_messages(agent_input)
        pending: list[Content] | None = None
        if snapshot is not None:
            # Restore the paused session (its pending approvals) into this request's new agent.
            session = AgentSession.from_dict(snapshot["session"])
            pending = [Content.from_dict(request) for request in snapshot["requests"]]
            if resume is not None and snapshot["invocation_id"] != invocation_id:
                try:
                    messages = [Message(role="user", contents=resume_agent(pending, resume))]
                except ValueError as error:
                    raise AuthError("INVALID_APPROVAL", str(error), 400) from error
                pending = None
                # Consume before executing. Interrupted continuations must not replay tools.
                await persist(
                    {"status": "consumed", "actor": actor, "invocation_id": invocation_id}
                )
        with start_trace(name="invoke", inputs=agent_input, session_id=session_id) as span:
            if pending is not None:
                # A retry of the invocation that paused: report the same pause again.
                stream = _replay_pause(pending)
            else:
                stream = agent.run(messages, stream=True, session=session)
            try:
                yield stream
                response = await stream.get_final_response()
            except RequestUserFailure as failure:
                # Report a request-user MCP credential failure as itself, not as a tool error.
                raise failure.auth_error from None
            if pending is None and (requests := approval_requests(response)):
                await persist(
                    {
                        "session": session.to_dict(),
                        "requests": [request.to_dict() for request in requests],
                        "model": model or MODEL,
                        "actor": actor,
                        "invocation_id": invocation_id,
                        "status": "pending",
                    }
                )
            if span is not None:
                span.set_outputs({"output": response.text})
