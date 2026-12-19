"""Microsoft Agent Framework adapter for running an agent on Databricks.

Installed via ``databricks-agentbricks[microsoft-agent-framework]`` (Python 3.11+). Composable
pieces you drop into an existing Agent Framework (``agent_framework``) agent — a gateway chat client
with Databricks auth, a history provider over the Session Store, MCP tools declared in
``agent.toml``, long-term memory tools, and MLflow tracing. Each maps onto a slot Agent Framework
already has::

    from databricks_agentkit.microsoft_agent_framework import (
        ToolSpanMiddleware,
        chat_client,
        configure_tracing,
        history_provider,
        mcp_tools,
        memory_tools,
    )

    configure_tracing()
    servers = [await stack.enter_async_context(server) for server in mcp_tools()]
    mcp_functions = [function for server in servers for function in server.functions]
    agent = Agent(
        chat_client("system.ai.claude-sonnet-5-5"),
        "You are a helpful assistant.",
        tools=[*your_tools, *memory_tools(actor), *mcp_functions],
        context_providers=[history_provider(session_id, actor)],
        middleware=[ToolSpanMiddleware()],
    )
    response = await agent.run(messages, session=AgentSession(session_id=session_id))

These need the agent stack (agent-framework-core, agent-framework-openai, mcp, mlflow), so they
sit behind the ``[microsoft-agent-framework]`` extra. ``__all__`` is the curated surface; other entry
points (``DatabricksHistoryProvider``, ``DatabricksMCPTool``) are reachable by submodule path.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from databricks_agentkit.microsoft_agent_framework.genie import genie_tools
    from databricks_agentkit.microsoft_agent_framework.history import read_history
    from databricks_agentkit.microsoft_agent_framework.mcp import mcp_tools
    from databricks_agentkit.microsoft_agent_framework.memory import memory_tools
    from databricks_agentkit.microsoft_agent_framework.messages import message_items
    from databricks_agentkit.microsoft_agent_framework.models import chat_client
    from databricks_agentkit.microsoft_agent_framework.sessions import history_provider
    from databricks_agentkit.microsoft_agent_framework.tracing import ToolSpanMiddleware
    from databricks_agentkit.runtime import (
        start_trace,
        workspace_client,
        workspace_headers,
    )


def configure_tracing() -> None:
    """Enable MLflow tracing with OpenAI autologging for the gateway calls. Call once at startup.

    Safe to call unconditionally — tracing turns on only when the MLflow destination and experiment
    are configured in the environment (see :func:`databricks_agentkit.runtime.configure_tracing`).
    MLflow has no Agent Framework autolog: traces hold the root span, LLM spans, and the tool spans
    from :class:`ToolSpanMiddleware`, not Agent Framework's own agent spans.
    """
    import mlflow

    from databricks_agentkit.runtime import configure_tracing as _configure_tracing

    _configure_tracing(autolog=mlflow.openai.autolog)


__all__ = [
    # Agent Framework chat client for a gateway model name — pass to Agent(client=...).
    "chat_client",
    "genie_tools",
    # MCP tools from agent.toml (plus any you pass) — connect them, then Agent(tools=...).
    "mcp_tools",
    # Long-term memory tools (opt-in via AGENT_MEMORY_STORE) — add to your tool list.
    "memory_tools",
    # Conversation history — Agent(context_providers=[history_provider(session_id, actor)]).
    "history_provider",
    # Agent Framework messages as client-facing role/content items.
    "message_items",
    # Saved transcript reads without constructing the live agent.
    "read_history",
    # MLflow tracing (OpenAI autolog bound in) — call configure_tracing() once at startup.
    "configure_tracing",
    # One MLflow TOOL span per function call — Agent(middleware=[ToolSpanMiddleware()]).
    "ToolSpanMiddleware",
    # Wrap each invocation in start_trace() so a trace is recorded (pass session_id= to tag it).
    "start_trace",
    # Workspace SDK client construction.
    "workspace_client",
    "workspace_headers",
]

# Re-exports resolved lazily (PEP 562) so importing one submodule (e.g. ``.mcp``) does not eagerly
# pull in the others' dependencies. ``configure_tracing`` is defined above (binds OpenAI autolog).
_MODULE_BY_NAME = {
    "chat_client": "databricks_agentkit.microsoft_agent_framework.models",
    "genie_tools": "databricks_agentkit.microsoft_agent_framework.genie",
    "mcp_tools": "databricks_agentkit.microsoft_agent_framework.mcp",
    "memory_tools": "databricks_agentkit.microsoft_agent_framework.memory",
    "history_provider": "databricks_agentkit.microsoft_agent_framework.sessions",
    "message_items": "databricks_agentkit.microsoft_agent_framework.messages",
    "read_history": "databricks_agentkit.microsoft_agent_framework.history",
    "ToolSpanMiddleware": "databricks_agentkit.microsoft_agent_framework.tracing",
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
