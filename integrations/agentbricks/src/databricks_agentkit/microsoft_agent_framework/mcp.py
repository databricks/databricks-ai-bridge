"""Build MCP tools for the agent from the servers declared in ``agent.toml`` (plus any the agent adds).

``mcp_tools()`` is the entry point: it reads the MCP servers declared in ``agent.toml``
(sandbox / mcp / uc_function / genie_one) and returns :class:`DatabricksMCPTool` connections that
sign each request with Databricks auth, with sandbox downscoping applied. Typical use::

    tools = mcp_tools()  # just the agent.toml servers
    tools = mcp_tools(build_mcp_tools())  # agent.toml servers + the agent's own

These are connection objects: connect them for the life of the request (e.g. ``async with tool``
or an ``AsyncExitStack``) and pass their ``functions`` to ``Agent(tools=...)``.

They use the mcp 1.x streamable-HTTP ``ClientSession`` and wrap each listed server tool as an Agent
Framework ``FunctionTool``, rather than Agent Framework's ``MCPStreamableHTTPTool``, which needs
mcp>=2. That keeps this extra installable next to ``openai`` and ``langgraph`` (mcp<2).
"""

from __future__ import annotations

import json
import re
from collections.abc import Collection, Generator
from contextlib import AsyncExitStack
from datetime import timedelta
from typing import Any

import httpx
from agent_framework import FunctionTool, MiddlewareFailure
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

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


class _WorkspaceAuth(httpx.Auth):
    """Signs every MCP HTTP request with the workspace client's current credentials."""

    def __init__(self, workspace: Any) -> None:
        self._workspace = workspace
        self._extra_headers = workspace_headers()

    def auth_flow(self, request: httpx.Request) -> Generator[httpx.Request, httpx.Response, None]:
        # Called per request, so refreshed tokens are picked up.
        request.headers.update({**self._extra_headers, **self._workspace.config.authenticate()})
        yield request


class DatabricksMCPTool:
    """One MCP server's tools, signed with a workspace client's credentials.

    ``async with`` it to connect and list the server's tools; ``functions`` then holds one Agent
    Framework ``FunctionTool`` per server tool. Tools named in ``require_approval`` pause for
    approval. ``protected_meta`` is merged into every call's ``_meta`` and wins over caller values.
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
        require_approval: Collection[str] = (),
    ) -> None:
        self.name = name
        self.url = url
        self.request_user = request_user
        self.require_approval = frozenset(require_approval)
        self.functions: list[FunctionTool] = []
        self._auth = _WorkspaceAuth(workspace)
        self._protected_meta = protected_meta
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None

    async def __aenter__(self) -> DatabricksMCPTool:
        await self.connect()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def connect(self) -> None:
        """Open the MCP session and list the server's tools into ``functions``."""
        stack = AsyncExitStack()
        try:
            http_client = await stack.enter_async_context(_http_client(self._auth))
            read, write, _ = await stack.enter_async_context(
                streamable_http_client(self.url, http_client=http_client)
            )
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
            listed = await _list_tools(session)
        except BaseException as error:
            await stack.aclose()
            if not self.request_user or not isinstance(error, Exception):
                raise
            raise _auth_error(error, self.name) or AuthError(
                "MCP_TOOL_FAILED",
                "Could not connect to the configured MCP service.",
                502,
                self.name,
            ) from None
        self._stack, self._session = stack, session
        self.functions = [self._function(tool) for tool in listed]

    async def close(self) -> None:
        stack, self._stack, self._session = self._stack, None, None
        if stack is not None:
            await stack.aclose()

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any], *, meta: dict[str, Any] | None = None
    ) -> str:
        """Call one server tool; returns its result as text for the model."""
        if self._session is None:
            raise RuntimeError(f"MCP server {self.name!r} is not connected.")
        if self._protected_meta is not None:
            # The Databricks sandbox MCP applies policy from the call's _meta; the manifest's
            # policy overrides anything else on the call.
            meta = {**(meta or {}), **self._protected_meta}
        try:
            result = await self._session.call_tool(
                tool_name,
                arguments,
                read_timeout_seconds=timedelta(seconds=_TIMEOUT_SECONDS),
                meta=meta,
            )
        except Exception as error:
            if not self.request_user:
                raise
            raise RequestUserFailure(
                _auth_error(error, self.name)
                or AuthError("MCP_TOOL_FAILED", "The configured MCP tool failed.", 502, self.name)
            ) from None
        if (
            self.request_user
            and getattr(result, "isError", False)
            and (error := _tool_error(result, self.name))
        ):
            raise RequestUserFailure(error)
        return _result_text(result)

    def _function(self, tool: Any) -> FunctionTool:
        remote_name = tool.name

        async def call(**arguments: Any) -> str:
            return await self.call_tool(remote_name, arguments)

        name = _function_name(remote_name)
        return FunctionTool(
            name=name,
            description=tool.description or "",
            func=call,
            input_model=tool.inputSchema or {"type": "object", "properties": {}},
            approval_mode=(
                "always_require" if {name, remote_name} & self.require_approval else "never_require"
            ),
        )


def _http_client(auth: httpx.Auth) -> httpx.AsyncClient:
    return create_mcp_http_client(auth=auth, timeout=httpx.Timeout(_TIMEOUT_SECONDS))


async def _list_tools(session: ClientSession) -> list[Any]:
    tools: list[Any] = []
    cursor: str | None = None
    while True:
        page = await session.list_tools(cursor=cursor)
        tools.extend(page.tools)
        if not (cursor := page.nextCursor):
            return tools


def _function_name(name: str) -> str:
    # Chat Completions function names allow only letters, digits, underscores, and hyphens.
    return re.sub(r"[^A-Za-z0-9_-]", "_", name)


def _result_text(result: Any) -> str:
    parts = [
        item.text
        if getattr(item, "type", None) == "text"
        else json.dumps(item.model_dump(mode="json", exclude_none=True))
        for item in result.content or []
    ]
    if not parts and result.structuredContent is not None:
        parts.append(json.dumps(result.structuredContent))
    text = "\n".join(parts)
    return f"Error: {text}" if result.isError else text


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
    return DatabricksMCPTool(
        record.id,
        url,
        workspace=client,
        request_user=mode == "user",
        protected_meta=sandbox_meta(record) if record.kind == "sandbox" else None,
        require_approval=require_approval,
    )


def mcp_tools(
    extra_tools: list[DatabricksMCPTool] | None = None,
    *,
    workspace_client_for: mcp_auth.WorkspaceClientResolver | None = None,
    require_approval: Collection[str] = (),
) -> list[DatabricksMCPTool]:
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
