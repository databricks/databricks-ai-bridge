"""ADK toolsets for the MCP bindings declared in ``agent.toml`` (plus any the agent adds).

``mcp_toolsets()`` is the entry point: it reads the declared bindings (sandbox, mcp, uc_function,
genie_one) and returns ADK toolsets to put in ``LlmAgent(tools=[...])``. ADK connects and lists
their tools lazily, when the model is first called. Build them per request, so request-user
bindings authenticate as that request's user::

    agent = LlmAgent(
        ..., tools=[*my_tools, *mcp_toolsets(require_approval={"send_message": True})]
    )

Plain MCP, UC function, and Genie One bindings are ADK ``McpToolset``s. Sandbox bindings are a
``DatabricksSandboxToolset``: ADK's ``McpTool`` sends only trace context in the request ``_meta``, and
the sandbox applies its downscope policy from ``_meta``, so these tools call the server through the
``mcp`` client directly and send the policy from ``agent.toml`` on every ``tools/call``. The policy is
bound to the toolset and never comes from model-controlled arguments.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from types import SimpleNamespace
from typing import Any

from databricks.sdk import WorkspaceClient
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.base_toolset import BaseToolset
from google.adk.tools.mcp_tool import McpToolset, StreamableHTTPConnectionParams
from google.adk.tools.mcp_tool.mcp_session_manager import MCPSessionManager
from google.adk.tools.tool_context import ToolContext
from google.genai import types

from databricks_agentkit.runtime import mcp_auth
from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.tool_manifest import ToolRecord, load_tools, sandbox_meta
from databricks_agentkit.runtime.workspace import workspace_client, workspace_headers

logger = logging.getLogger(__name__)

_FRAMEWORK = "google-adk"
# Seconds to wait for an MCP connection, matching the other adapters' MCP timeout.
_TIMEOUT = 120.0
# Toolsets are built per request, so a listing cached for the request's model steps never outlives
# the identity it was fetched with.
_TOOL_LIST_TTL = 300.0
_auth_error = mcp_auth.mcp_auth_error
_tool_error = mcp_auth.mcp_tool_error


def _auth_headers(client: WorkspaceClient) -> dict[str, str]:
    """Fresh auth for ``client`` (the SDK refreshes short-lived tokens) plus workspace routing."""
    return {**client.config.authenticate(), **workspace_headers()}


def _field(model: Any, camel: str, snake: str) -> Any:
    """An MCP model field under its mcp 1.x (camelCase) or 2.x (snake_case) name."""
    value = getattr(model, camel, None)
    return value if value is not None else getattr(model, snake, None)


def _request_user_error(error: BaseException, integration_id: str, message: str) -> AuthError:
    return _auth_error(error, integration_id) or AuthError(
        "MCP_TOOL_FAILED", message, 502, integration_id
    )


class _ConfiguredTool(BaseTool):
    """An MCP tool with Agent Bricks approval and request-user error handling.

    ``McpToolset`` applies one confirmation policy to all of its tools; this wrapper gates the tools
    named in ``require_approval`` (ADK's tool caller pauses any tool whose
    ``check_require_confirmation`` is true) and maps request-user failures to ``AuthError``.
    """

    def __init__(
        self, tool: BaseTool, *, integration_id: str, require_approval: bool, request_user: bool
    ) -> None:
        super().__init__(
            name=tool.name,
            description=tool.description,
            is_long_running=tool.is_long_running,
            custom_metadata=tool.custom_metadata,
        )
        self._tool = tool
        self._integration_id = integration_id
        self._require_approval = require_approval
        self._request_user = request_user

    def _get_declaration(self) -> types.FunctionDeclaration | None:
        return self._tool._get_declaration()

    async def process_llm_request(self, *, tool_context: ToolContext, llm_request: Any) -> None:
        await self._tool.process_llm_request(tool_context=tool_context, llm_request=llm_request)
        # Route the model's calls to this wrapper, so its approval gate applies.
        llm_request.tools_dict[self.name] = self

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> bool:
        return self._require_approval

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        try:
            result = await self._tool.run_async(args=args, tool_context=tool_context)
        except Exception as error:
            if not self._request_user:
                raise
            raise _request_user_error(
                error, self._integration_id, "The configured MCP tool failed."
            ) from None
        if self._request_user and isinstance(result, dict):
            if result.get("isError") or result.get("is_error"):
                structured = result.get("structuredContent", result.get("structured_content"))
                if error := _tool_error(
                    SimpleNamespace(structuredContent=structured), self._integration_id
                ):
                    raise error
        return result


class _DatabricksMcpToolset(McpToolset):
    """An ``McpToolset`` for one declared binding, authenticated as its workspace client.

    App-auth bindings keep best-effort discovery: a server that fails to list its tools is skipped
    for that model step with a warning. Request-user failures propagate as ``AuthError``.
    """

    def __init__(
        self,
        *,
        integration_id: str,
        url: str,
        client: WorkspaceClient,
        request_user: bool,
        require_approval: Mapping[str, bool],
    ) -> None:
        super().__init__(
            connection_params=StreamableHTTPConnectionParams(url=url, timeout=_TIMEOUT),
            header_provider=lambda _context: _auth_headers(client),
            tool_list_cache_ttl_seconds=_TOOL_LIST_TTL,
        )
        self.integration_id = integration_id
        self._request_user = request_user
        self._require_approval = dict(require_approval)

    async def get_tools(self, readonly_context: ReadonlyContext | None = None) -> list[BaseTool]:
        try:
            tools = await super().get_tools(readonly_context)
        except Exception as error:
            if self._request_user or isinstance(error, AuthError):
                raise _request_user_error(
                    error, self.integration_id, "Could not discover configured MCP tools."
                ) from None
            logger.warning(
                "Failed to list tools from MCP server %r; continuing without it.",
                self.integration_id,
                exc_info=True,
            )
            return []
        return [
            _ConfiguredTool(
                tool,
                integration_id=self.integration_id,
                require_approval=self._require_approval.get(tool.name, False),
                request_user=self._request_user,
            )
            if self._request_user or self._require_approval.get(tool.name, False)
            else tool
            for tool in tools
        ]


class _SandboxTool(BaseTool):
    """One sandbox MCP tool that sends the binding's protected ``_meta`` on every call."""

    def __init__(self, mcp_tool: Any, toolset: DatabricksSandboxToolset) -> None:
        super().__init__(name=mcp_tool.name, description=mcp_tool.description or "")
        self._input_schema = _field(mcp_tool, "inputSchema", "input_schema")
        self._toolset = toolset

    def _get_declaration(self) -> types.FunctionDeclaration:
        return types.FunctionDeclaration(
            name=self.name,
            description=self.description,
            parameters_json_schema=self._input_schema,
        )

    async def check_require_confirmation(
        self, args: dict[str, Any], tool_context: ToolContext
    ) -> bool:
        return self._toolset.require_approval.get(self.name, False)

    async def run_async(self, *, args: dict[str, Any], tool_context: ToolContext) -> Any:
        # ADK's tool caller has already applied the approval gate before this runs.
        return await self._toolset.call_tool(self.name, args)


class DatabricksSandboxToolset(BaseToolset):
    """The tools of a ``system.ai.sandbox`` binding, downscoped by the binding's policy.

    Each ``tools/call`` sends ``sandbox_meta(tool)`` (``downscope`` and
    ``databricks_access_token_included``) in the request ``_meta``, next to the trace context.
    Each call opens its own MCP session and is not retried: code may already have run when a
    session drops. MCP errors come back as a result for the model, so a failed call does not end
    the run (request-user auth failures raise ``AuthError``).
    """

    def __init__(
        self,
        tool: ToolRecord,
        *,
        url: str,
        client: WorkspaceClient,
        request_user: bool = False,
        require_approval: Mapping[str, bool] | None = None,
        session_manager_factory: Callable[[StreamableHTTPConnectionParams], Any] | None = None,
    ) -> None:
        super().__init__()
        self.integration_id = tool.id
        self.url = url
        self.require_approval = dict(require_approval or {})
        self._record = tool
        self._client = client
        self._request_user = request_user
        self._session_manager_factory = session_manager_factory or MCPSessionManager
        self._tools: list[BaseTool] | None = None

    def protected_meta(self) -> dict[str, Any]:
        """The ``_meta`` sent with every call: the trace context, then the binding's policy."""
        from opentelemetry import propagate

        carrier: dict[str, Any] = {}
        propagate.inject(carrier)
        return {**carrier, **sandbox_meta(self._record)}

    async def get_tools(self, readonly_context: ReadonlyContext | None = None) -> list[BaseTool]:
        if self._tools is not None:
            return self._tools
        try:
            listed = await self._with_session(lambda session: session.list_tools())
        except Exception as error:
            if self._request_user or isinstance(error, AuthError):
                raise _request_user_error(
                    error, self.integration_id, "Could not discover configured MCP tools."
                ) from None
            logger.warning(
                "Failed to list tools from MCP server %r; continuing without it.",
                self.integration_id,
                exc_info=True,
            )
            return []
        self._tools = [_SandboxTool(tool, self) for tool in listed.tools]
        return self._tools

    async def call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Call ``name`` with the model's ``args`` and the binding's protected ``_meta``."""
        meta = self.protected_meta()
        try:
            result = await self._with_session(
                lambda session: session.call_tool(name, arguments=args, meta=meta)
            )
        except Exception as error:
            if self._request_user or isinstance(error, AuthError):
                raise _request_user_error(
                    error, self.integration_id, "The configured MCP tool failed."
                ) from None
            logger.warning("Sandbox tool %r failed.", name, exc_info=True)
            return {"error": f"The sandbox tool {name} failed: {type(error).__name__}."}
        if self._request_user and _field(result, "isError", "is_error"):
            structured = _field(result, "structuredContent", "structured_content")
            if error := _tool_error(
                SimpleNamespace(structuredContent=structured), self.integration_id
            ):
                raise error
        return result.model_dump(mode="json", exclude_none=True, by_alias=True)

    async def _with_session(self, operation: Callable[[Any], Any]) -> Any:
        manager = self._session_manager_factory(
            StreamableHTTPConnectionParams(url=self.url, timeout=_TIMEOUT)
        )
        try:
            session = await manager.create_session(headers=_auth_headers(self._client))
            return await operation(session)
        finally:
            await manager.close()


def _toolset_from_tool(
    tool: ToolRecord,
    *,
    workspace_client_for: mcp_auth.WorkspaceClientResolver | None = None,
    require_approval: Mapping[str, bool],
) -> BaseToolset | None:
    if tool.kind not in {"sandbox", "mcp", "uc_function", "genie_one"}:
        return None
    mode = tool.auth or "app"
    client = mcp_auth.resolve_mcp_workspace_client(
        mode, tool.id, workspace_client_for, workspace_client
    )
    host = client.config.host.rstrip("/")
    if tool.kind == "uc_function":
        catalog, schema, function_name = (tool.function or "").split(".")
        url = f"{host}/api/2.0/mcp/functions/{catalog}/{schema}/{function_name}"
    elif tool.kind == "genie_one":
        url = f"{host}/api/2.0/mcp/genie"
    else:
        url = f"{host}/ai-gateway/mcp-services/{tool.service}"
    if tool.kind == "sandbox":
        return DatabricksSandboxToolset(
            tool,
            url=url,
            client=client,
            request_user=mode == "user",
            require_approval=require_approval,
        )
    return _DatabricksMcpToolset(
        integration_id=tool.id,
        url=url,
        client=client,
        request_user=mode == "user",
        require_approval=require_approval,
    )


def mcp_toolsets(
    extra_toolsets: list[BaseToolset] | None = None,
    *,
    workspace_client_for: mcp_auth.WorkspaceClientResolver | None = None,
    require_approval: Mapping[str, bool] | None = None,
) -> list[BaseToolset]:
    """Build the agent's declared MCP toolsets with request identity and sandbox downscoping.

    Includes the bindings declared in ``agent.toml``; pass ``extra_toolsets`` to add toolsets the
    agent builds itself (they keep their own policy). ``require_approval`` maps exposed tool names to
    approval requirements for declared bindings; unlisted tools run without approval. Construction
    makes no network calls; request-user resolution failures raise ``AuthError`` here.
    """
    approval = dict(require_approval or {})
    return [
        *(
            toolset
            for tool in load_tools(expected_framework=_FRAMEWORK)
            if (
                toolset := _toolset_from_tool(
                    tool, workspace_client_for=workspace_client_for, require_approval=approval
                )
            )
            is not None
        ),
        *(extra_toolsets or []),
    ]
