"""Native Genie Agent tools for Google ADK, configured through ``agent.toml``."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from google.adk.tools import FunctionTool

from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.genie import GenieAgent
from databricks_agentkit.runtime.tool_manifest import load_tools

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient


def genie_tools(
    *, workspace_client_for: Callable[[str], WorkspaceClient] | None = None
) -> list[FunctionTool]:
    """Build ask, poll and query-result tools for each configured Genie Agent.

    Space IDs are bound from the manifest, not exposed as model arguments. Construction performs
    no authentication or network requests; an agent with no Genie Agent bindings gets no tools.
    """
    tools = []
    for record in load_tools(expected_framework="google-adk"):
        if record.kind != "genie_agent":
            continue
        if (
            record.auth == "user"
            and workspace_client_for is None
            and os.getenv("DATABRICKS_APP_NAME")
        ):
            raise AuthError(
                "MCP_USER_AUTHORIZATION_MISSING",
                "This deployed Genie integration requires request-user authorization.",
                integration_id=record.id,
            )
        agent = GenieAgent(
            record.space_id or "",
            auth=record.auth or "app",
            workspace_client_for=workspace_client_for,
        )
        tools.extend(
            _named_tool(method, f"{record.id}_{method.__name__}")
            for method in (agent.ask, agent.poll, agent.query_result)
        )
    return tools


def _named_tool(method: Callable, name: str) -> FunctionTool:
    """A ``FunctionTool`` for ``method`` under ``name``: ADK names a tool after its function."""

    @functools.wraps(method)
    async def tool(*args, **kwargs):
        return await method(*args, **kwargs)

    tool.__name__ = tool.__qualname__ = name
    return FunctionTool(tool)
