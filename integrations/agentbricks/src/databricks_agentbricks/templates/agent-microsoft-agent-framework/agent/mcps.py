"""MCP tools to offer the agent — this is where you configure them.

Empty by default: the agent runs with only the MCP servers declared in ``agent.toml`` (`agentbricks
tools add`). Add ``DatabricksMCPTool``s to ``build_mcp_tools`` to offer more; ``agent.py`` joins
them with the ``agent.toml`` servers and omits any that fail to connect or list tools.
"""

from databricks_agentkit.microsoft_agent_framework.mcp import DatabricksMCPTool


def build_mcp_tools() -> list[DatabricksMCPTool]:
    """Return the MCP tools to offer the agent. Empty by default — add your own.

    Example (a Databricks-managed MCP, authed as the app service principal)::

        from databricks_agentkit import workspace_client

        client = workspace_client()
        host = client.config.host.rstrip("/")
        return [
            DatabricksMCPTool(
                "system-ai",
                f"{host}/api/2.0/mcp/functions/system/ai",
                workspace=client,
            ),
        ]
    """
    return []
