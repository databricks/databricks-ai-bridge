"""MCP toolsets to offer the agent: this is where you configure them.

Empty by default: the agent runs with only the MCP bindings declared in ``agent.toml``. Add toolsets
to ``build_mcp_toolsets`` to offer more; ``agent.py`` joins them with the ``agent.toml`` bindings.
"""

from google.adk.tools.base_toolset import BaseToolset


def build_mcp_toolsets() -> list[BaseToolset]:
    """Return the MCP toolsets to offer the agent. Empty by default; add your own.

    Example (a Databricks-managed MCP, authed as the app service principal)::

        from databricks.sdk import WorkspaceClient
        from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams

        client = WorkspaceClient()
        host = client.config.host.rstrip("/")
        return [
            McpToolset(
                connection_params=StreamableHTTPConnectionParams(
                    url=f"{host}/api/2.0/mcp/functions/system/ai"
                ),
                header_provider=lambda _context: client.config.authenticate(),
            ),
        ]
    """
    return []
