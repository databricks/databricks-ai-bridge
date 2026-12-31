"""Google ADK adapter for running an agent on Databricks (installed via ``databricks-agentbricks[google-adk]``).

Composable pieces you drop into an existing ADK (Agent Development Kit) agent: a Databricks-hosted
model, a session service, MCP toolsets declared in ``agent.toml``, long-term memory tools, and MLflow
tracing. Each maps onto a slot ADK already has, so migrating an existing agent is a graft::

    from databricks_agentkit.google_adk import (
        approval_plugin,
        chat_model,
        configure_tracing,
        mcp_toolsets,
        memory_tools,
        session_service,
        start_trace,
        tracing_plugin,
    )

    configure_tracing()
    agent = LlmAgent(
        name="agent",
        model=chat_model("system.ai.claude-sonnet-5-5"),
        tools=[*your_tools, *memory_tools(actor), *mcp_toolsets()],
    )
    app = App(name="agent", root_agent=agent, plugins=[tracing_plugin(), approval_plugin()])
    runner = Runner(app=app, session_service=session_service(), auto_create_session=True)
    with start_trace("invoke", session_id=session_id):
        async for event in runner.run_async(
            user_id=actor, session_id=session_id, new_message=...
        ):
            ...

These need the agent stack (google-adk, litellm, mcp, mlflow), so they sit behind the
``[google-adk]`` extra to keep a plain ``databricks-agentbricks`` installation independent of agent
frameworks.

``__all__`` is the curated surface. Other entry points (``DatabricksSessionService``,
``DatabricksSandboxToolset``) are reachable by their submodule paths but not re-exported here.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from databricks_agentkit.google_adk.events import (
        approval_interrupt,
        approval_message,
        approval_plugin,
        chat_messages,
        pending_approvals,
    )
    from databricks_agentkit.google_adk.genie import genie_tools
    from databricks_agentkit.google_adk.history import read_history
    from databricks_agentkit.google_adk.mcp import mcp_toolsets
    from databricks_agentkit.google_adk.memory import memory_tools
    from databricks_agentkit.google_adk.models import chat_model
    from databricks_agentkit.google_adk.sessions import session_service
    from databricks_agentkit.google_adk.tracing import configure_tracing, tracing_plugin
    from databricks_agentkit.runtime import (
        start_trace,
        workspace_client,
        workspace_headers,
    )

__all__ = [
    # ADK model for a gateway model name - pass to LlmAgent(model=...).
    "chat_model",
    "genie_tools",
    # MCP toolsets from agent.toml (plus any you pass) - add them to LlmAgent(tools=[...]).
    "mcp_toolsets",
    # Long-term memory tools (opt-in via AGENT_MEMORY_STORE) - add to your tool list.
    "memory_tools",
    # Session persistence - pass session_service() to Runner(session_service=...).
    "session_service",
    # Saved transcript and pending approvals, read without constructing the live agent.
    "read_history",
    # ADK events -> chat messages, and ADK tool confirmation <-> Agent Bricks interrupt/resume.
    "chat_messages",
    "pending_approvals",
    "approval_interrupt",
    "approval_message",
    # Passes a rejection's message to the model - pass approval_plugin() in App(plugins=[...]).
    "approval_plugin",
    # MLflow tracing (LiteLLM autolog bound in) - call configure_tracing() once at startup.
    "configure_tracing",
    # Tool spans - pass tracing_plugin() in App(plugins=[...]).
    "tracing_plugin",
    # Wrap each invocation in start_trace() so a trace is recorded (pass session_id= to tag it).
    "start_trace",
    # Workspace SDK client construction.
    "workspace_client",
    "workspace_headers",
]

# Re-exports resolved lazily (PEP 562) so importing one submodule (e.g. ``.mcp``) does not eagerly
# pull in the others' dependencies.
_MODULE_BY_NAME = {
    "chat_model": "databricks_agentkit.google_adk.models",
    "genie_tools": "databricks_agentkit.google_adk.genie",
    "mcp_toolsets": "databricks_agentkit.google_adk.mcp",
    "memory_tools": "databricks_agentkit.google_adk.memory",
    "session_service": "databricks_agentkit.google_adk.sessions",
    "read_history": "databricks_agentkit.google_adk.history",
    "chat_messages": "databricks_agentkit.google_adk.events",
    "pending_approvals": "databricks_agentkit.google_adk.events",
    "approval_interrupt": "databricks_agentkit.google_adk.events",
    "approval_message": "databricks_agentkit.google_adk.events",
    "approval_plugin": "databricks_agentkit.google_adk.events",
    "configure_tracing": "databricks_agentkit.google_adk.tracing",
    "tracing_plugin": "databricks_agentkit.google_adk.tracing",
    "start_trace": "databricks_agentkit.runtime",
    "workspace_client": "databricks_agentkit.runtime",
    "workspace_headers": "databricks_agentkit.runtime",
}


def __getattr__(name: str) -> object:
    module = _MODULE_BY_NAME.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    return getattr(importlib.import_module(module), name)
