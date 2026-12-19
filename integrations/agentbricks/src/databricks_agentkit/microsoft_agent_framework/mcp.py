"""Build MCP tools for the agent from the servers declared in ``agent.toml`` (plus any the agent adds).

``mcp_tools()`` is the entry point: it reads the MCP servers declared in ``agent.toml``
(sandbox / mcp / uc_function / genie_one) and returns Agent Framework ``MCPStreamableHTTPTool``
objects that sign each request with Databricks auth, with sandbox downscoping applied. Typical use::

    tools = mcp_tools()  # just the agent.toml servers
    tools = mcp_tools(build_mcp_tools())  # agent.toml servers + the agent's own

These are connection objects: connect them for the life of the request (e.g. ``async with tool``
or an ``AsyncExitStack``) and pass them to ``Agent(tools=...)``, which lists their tools.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import Any

from agent_framework import MCPStreamableHTTPTool, MiddlewareFailure

from databricks_agentkit.runtime import mcp_auth
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import ToolRecord, load_tools, sandbox_meta
from databricks_agentkit.runtime.workspace import workspace_client, workspace_headers

_FRAMEWORK = "microsoft-agent-framework"
_TIMEOUT_SECONDS = 120
_auth_error = mcp_auth.mcp_auth_error
_tool_error = mcp_auth.mcp_tool_error


class RequestUserFailure(MiddlewareFailure):
    """Aborts the run on a request-user MCP failure; ``auth_error`` is the error to report.

    Agent Framework turns ordinary tool exceptions into tool results the model sees. A
    request-user credential failure must reach the caller instead, so it rides this fail-closed
    signal; ``run_agent`` re-raises ``auth_error``.
    """

    def __init__(self, auth_error: AuthError) -> None:
        super().__init__(str(auth_error))
        self.auth_error = auth_error


class DatabricksMCPTool(MCPStreamableHTTPTool):
    """An ``MCPStreamableHTTPTool`` that signs requests with a workspace client's credentials.

    Request-user bindings (``request_user=True``) fail closed: connection, discovery, and call
    failures become :class:`AuthError` instead of best-effort skips or tool results.
    """

    def __init__(
        self,
        name: str,
        url: str,
        *,
        workspace: Any,
        request_user: bool = False,
        protected_meta: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        extra_headers = workspace_headers()
        if request_user:
            # Classify structured authorization failures before they become tool-error text.
            kwargs.setdefault("parse_tool_results", self._parse_request_user_result)
        super().__init__(
            name,
            url,
            request_timeout=_TIMEOUT_SECONDS,
            # Called per request, so refreshed tokens are picked up.
            header_provider=lambda _kwargs: {**extra_headers, **workspace.config.authenticate()},
            **kwargs,
        )
        self.request_user = request_user
        self._protected_meta = protected_meta

    def _parse_request_user_result(self, result: Any) -> Any:
        if getattr(result, "isError", False) and (error := _tool_error(result, self.name)):
            raise RequestUserFailure(error)
        return self._parse_tool_result_from_mcp(result)

    async def connect(self, *, reset: bool = False) -> None:
        if not self.request_user:
            return await super().connect(reset=reset)
        try:
            return await super().connect(reset=reset)
        except Exception as error:
            raise _auth_error(error, self.name) or AuthError(
                "MCP_TOOL_FAILED",
                "Could not connect to the configured MCP service.",
                502,
                self.name,
            ) from None

    async def call_tool(self, tool_name: str, **kwargs: Any) -> Any:
        if self._protected_meta is not None:
            # The Databricks sandbox MCP applies policy from the call's _meta; the manifest's
            # policy overrides anything else on the call.
            kwargs["_meta"] = {**(kwargs.get("_meta") or {}), **self._protected_meta}
        if not self.request_user:
            return await super().call_tool(tool_name, **kwargs)
        try:
            return await super().call_tool(tool_name, **kwargs)
        except RequestUserFailure:
            raise
        except Exception as error:
            raise RequestUserFailure(
                _auth_error(error, self.name)
                or AuthError("MCP_TOOL_FAILED", "The configured MCP tool failed.", 502, self.name)
            ) from None


def _tool_from_record(
    record: ToolRecord,
    *,
    workspace_client_for: mcp_auth.WorkspaceClientResolver | None = None,
    require_approval: Collection[str] = (),
) -> DatabricksMCPTool | None:
    if record.kind not in {"sandbox", "mcp", "uc_function", "genie_one"}:
        return None
    mode = record.auth or "app"
    client = mcp_auth.resolve_mcp_workspace_client(
        mode, record.id, workspace_client_for, workspace_client
    )
    host = client.config.host.rstrip("/")
    if record.kind == "genie_one":
        url = f"{host}/api/2.0/mcp/genie"
    elif record.kind == "uc_function":
        catalog, schema, function_name = (record.function or "").split(".")
        url = f"{host}/api/2.0/mcp/functions/{catalog}/{schema}/{function_name}"
    else:
        url = f"{host}/ai-gateway/mcp-services/{record.service}"
    approval: dict[str, Any] = {"default": "never_require"}
    if require_approval:
        approval["always_require_approval"] = list(require_approval)
    return DatabricksMCPTool(
        record.id,
        url,
        workspace=client,
        request_user=mode == "user",
        protected_meta=sandbox_meta(record) if record.kind == "sandbox" else None,
        approval_mode=approval,
        # Prompts aren't agent tools here; skipping them avoids a discovery call per server.
        load_prompts=False,
    )


def mcp_tools(
    extra_tools: list[MCPStreamableHTTPTool] | None = None,
    *,
    workspace_client_for: mcp_auth.WorkspaceClientResolver | None = None,
    require_approval: Collection[str] = (),
) -> list[MCPStreamableHTTPTool]:
    """Build the agent's configured MCP tools with request identity and sandbox downscoping.

    Includes the MCP servers declared in ``agent.toml``; pass ``extra_tools`` to add ones the agent
    builds itself. ``require_approval`` names exposed tools that pause for human approval; other
    declared tools run without it. Extra tools keep their own policy and identity; the request
    resolver is never forwarded to them. Construction makes no network calls.
    """
    declared = [
        tool
        for record in load_tools(expected_framework=_FRAMEWORK)
        if (
            tool := _tool_from_record(
                record,
                workspace_client_for=workspace_client_for,
                require_approval=require_approval,
            )
        )
        is not None
    ]
    return [*declared, *(extra_tools or [])]
