"""Internal layer for Databricks managed MCP servers as smolagents tools.

A server is described by an `McpServerSpec` (its URL and the tool templates to expose). `McpServerToolkit.get_tools()`
turns the templates into concrete tools that work in both places a smolagents tool can run:

- On the host (`ToolCallingAgent`, the local executor), a tool authenticates with the toolkit's workspace client.
- In a remote sandbox, smolagents ships tools as source code with their class attributes only. The host client never
  travels, so a shipped tool authenticates with `WorkspaceClient()`, the sandbox's own credential.

To survive that shipping, every method a tool needs is copied onto the concrete class, configuration lives in one
`mcp_config` dict class attribute, methods import what they use, and tool methods stay synchronous (smolagents'
tool validator does not accept async methods). Only Genie One ships in v1; other servers become new specs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from smolagents.tools import Tool

from databricks_smolagents.telemetry import (
    default_workspace_client,
    tag_workspace_client,
    user_agent,
)

__all__ = ["McpServerSpec", "McpServerToolkit", "McpTool"]

_INSTALL_HINT = "pip install 'databricks-smolagents[mcp]'"


class McpTool(Tool):
    """Template base for tools that call a Databricks managed MCP server.

    In `forward()`, open a session with `session = self._mcp_open()`, call tools with
    `session.call(tool_name, arguments) -> dict`, and always `session.close()` (in `finally`).
    """

    mcp_config: dict = {}  # set per server by McpServerToolkit.get_tools()

    def _mcp_open(self, connect_timeout=None):
        import asyncio
        import concurrent.futures
        import threading

        config = self.mcp_config
        tool = self
        client = getattr(self, "_workspace_client", None)
        if client is None:  # shipped into a sandbox: use its built-in credential
            from databricks.sdk import WorkspaceClient

            product, _, version = config["user_agent"].partition("/")
            client = WorkspaceClient(product=product, product_version=version or "0.0.0")
        try:
            import httpx
            from mcp import ClientSession
            from mcp.client.streamable_http import streamable_http_client
        except ImportError as error:
            raise RuntimeError(self._explain(error)) from error

        class Auth(httpx.Auth):
            def auth_flow(self, request):
                request.headers.update(
                    client.config.authenticate()
                )  # a fresh token for every request
                request.headers["User-Agent"] = config["user_agent"]
                yield request

        # A private loop thread keeps tools synchronous, even where a loop already runs (notebooks, Gradio).
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, name="databricks-mcp", daemon=True)
        thread.start()
        opened = concurrent.futures.Future()
        finished = threading.Event()  # set once the session and transport have closed

        async def hold_session():
            try:
                # The timeouts of mcp's own client: 30 s per request, 300 s to read a streamed reply.
                http = httpx.AsyncClient(
                    auth=Auth(), timeout=httpx.Timeout(30, read=300), follow_redirects=True
                )
                async with (
                    http,
                    streamable_http_client(config["server_url"], http_client=http) as (
                        read,
                        write,
                        _,
                    ),
                ):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        stop = asyncio.Event()
                        opened.set_result((session, stop))
                        await stop.wait()
            except BaseException as error:
                if not opened.done():
                    opened.set_exception(error)
                raise
            finally:
                finished.set()

        holder = asyncio.run_coroutine_threadsafe(hold_session(), loop)

        def abandon():
            # Cancel the session and let its transport close on the loop before stopping it.
            holder.cancel()
            finished.wait(timeout=10)
            shutdown()

        def shutdown():
            loop.call_soon_threadsafe(loop.stop)
            thread.join(timeout=10)
            if not thread.is_alive():
                loop.close()  # frees the loop's sockets; a long-running app would otherwise leak them per call

        connect_timeout = min(
            float(config.get("connect_timeout_s", 60)), connect_timeout or float("inf")
        )
        try:
            session, stop = opened.result(timeout=connect_timeout)
        except concurrent.futures.TimeoutError as error:
            abandon()
            raise RuntimeError(
                f"Could not connect to {config.get('server_name', 'the MCP server')} within {connect_timeout:g}s"
            ) from error
        except BaseException as error:
            if self._passes_through(error):
                abandon()
                raise
            shutdown()
            raise RuntimeError(self._explain(error)) from error

        on_host = getattr(self, "_workspace_client", None) is not None

        class Session:
            def call(self, tool_name, arguments, timeout=None):
                span = tool._mcp_span(tool_name) if on_host else None
                if span is None:
                    return self._call(tool_name, arguments, timeout)
                with span as active:
                    active.set_inputs(arguments)
                    output = self._call(tool_name, arguments, timeout)
                    active.set_outputs(output)
                    return output

            def _call(self, tool_name, arguments, timeout=None):
                future = asyncio.run_coroutine_threadsafe(
                    session.call_tool(tool_name, arguments), loop
                )
                # A caller with its own deadline (Genie One's wait) can shorten the per-request limit.
                timeout = min(float(config.get("call_timeout_s", 120)), timeout or float("inf"))
                try:
                    result = future.result(timeout=timeout)
                except concurrent.futures.TimeoutError as error:
                    future.cancel()
                    raise RuntimeError(
                        f"{config.get('server_name', 'MCP server')} did not answer {tool_name} within {timeout:g}s"
                    ) from error
                except BaseException as error:
                    if tool._passes_through(error):
                        future.cancel()
                        raise
                    raise RuntimeError(tool._explain(error)) from error
                return tool._payload(result)

            def close(self, timeout=30):
                loop.call_soon_threadsafe(stop.set)
                try:
                    holder.result(timeout=timeout)
                except (KeyboardInterrupt, SystemExit):
                    raise
                except BaseException:  # noqa: BLE001  (closing must not mask the tool's own result or error)
                    pass
                shutdown()

        return Session()

    def _passes_through(self, error):
        """Errors that must reach the caller unchanged: the user's interrupt, and the sandbox step's own timeout."""
        return (
            isinstance(error, (KeyboardInterrupt, SystemExit))
            or type(error).__name__ == "ExecutionTimeout"
        )

    def _mcp_span(self, tool_name):
        """A child span for one MCP call when MLflow tracing is active on the host, else None."""
        import importlib

        try:
            # importlib, not `import`: smolagents hoists import statements into shipped tools as requirements.
            mlflow = importlib.import_module("mlflow")
            if mlflow.get_current_active_span() is None:
                return None
            name = self.mcp_config.get("server_name", "mcp")
            return mlflow.start_span(name=f"{name}.{tool_name}", span_type="TOOL")
        except Exception:  # noqa: BLE001  (tracing is optional and must never break a tool call)
            return None

    def _payload(self, result):
        import json

        content = result.content or []
        if getattr(result, "isError", False):
            text = "\n".join(getattr(c, "text", "") for c in content)
            raise RuntimeError(f"MCP tool error: {text[:2000] or 'unknown error'}")
        structured = getattr(result, "structuredContent", None)
        if structured:
            return structured if isinstance(structured, dict) else {"items": structured}
        text = "\n".join(
            getattr(c, "text", "") for c in content if getattr(c, "type", "") == "text"
        )
        try:
            value = json.loads(text)
        except ValueError:
            return {"text": text}
        return value if isinstance(value, dict) else {"items": value}

    def _explain(self, error):
        config = self.mcp_config
        name = config.get("server_name", "MCP server")
        stack, status = [error], None
        while stack:
            current = stack.pop()
            code = getattr(getattr(current, "response", None), "status_code", None)
            if status is None and code:
                status = code
            stack.extend(getattr(current, "exceptions", None) or [])
            if current.__cause__ is not None:
                stack.append(current.__cause__)
        if isinstance(error, ImportError):
            return f"The {name} tools need the MCP client: {config.get('install_hint', '')}"
        if status in (401, 403):
            return f"Not allowed to use {name} (HTTP {status}). {config.get('permission_hint', '')}"
        if status == 404:
            return f"{name} was not found in this workspace (HTTP 404). {config.get('availability_hint', '')}"
        if isinstance(error, RuntimeError) and str(error).startswith(
            ("MCP tool error", "Not allowed", name)
        ):
            return str(error)
        return f"{name} call failed: {type(error).__name__}: {str(error)[:500]}"

    def _clip(self, value, limit):
        if isinstance(value, str) and len(value) > limit:
            return value[:limit] + "...[truncated]"
        return value


@dataclass(frozen=True)
class McpServerSpec:
    """A Databricks managed MCP server: how to reach it and which tools to expose."""

    name: str
    url: Callable[[Any], str]  # workspace_client -> server URL
    tools: tuple[type[McpTool], ...]
    permission_hint: str = ""
    availability_hint: str = ""
    settings: dict[str, Any] = field(default_factory=dict)


def _concrete(template: type[McpTool], config: dict[str, Any]) -> type[Tool]:
    """A `Tool` subclass with all of `template`'s methods and `config`, so it can be shipped as source."""
    namespace: dict[str, Any] = {}
    for klass in reversed(template.__mro__):
        if klass in (object, Tool) or not issubclass(klass, McpTool):
            continue
        for key, value in vars(klass).items():
            if not key.startswith("__") or key == "__doc__":
                namespace[key] = value
    namespace["mcp_config"] = dict(config)
    namespace["__module__"] = template.__module__
    # Python 3.13+ finds a class's source through __firstlineno__; point it at the template's definition.
    if "__firstlineno__" in vars(template):
        namespace["__firstlineno__"] = vars(template)["__firstlineno__"]
    return type(template.__name__, (Tool,), namespace)


class McpServerToolkit:
    """Base toolkit: `get_tools()` returns ready smolagents tools for one MCP server spec.

    Construction does no network I/O; `get_tools()` resolves the server URL (it needs the workspace ID once).
    """

    spec: McpServerSpec

    def __init__(self, workspace_client: Any | None = None, **settings: Any) -> None:
        self._client = (
            tag_workspace_client(workspace_client) if workspace_client is not None else None
        )
        unknown = set(settings) - set(self.spec.settings)
        if unknown:
            raise TypeError(f"Unknown settings for {self.spec.name}: {sorted(unknown)}")
        self._settings = {
            **self.spec.settings,
            **{k: v for k, v in settings.items() if v is not None},
        }

    @property
    def workspace_client(self) -> Any:
        """The client the tools use on the host (``WorkspaceClient()`` unless one was passed in)."""
        if self._client is None:
            self._client = default_workspace_client()
        return self._client

    def server_url(self) -> str:
        return self.spec.url(self.workspace_client)

    def get_tools(self) -> list[Tool]:
        config = {
            **self._settings,
            "server_name": self.spec.name,
            "server_url": self.server_url(),
            "user_agent": user_agent(),
            "install_hint": _INSTALL_HINT,
            "permission_hint": self.spec.permission_hint,
            "availability_hint": self.spec.availability_hint,
        }
        tools: list[Tool] = []
        for template in self.spec.tools:
            tool = _concrete(template, config)()
            # Host only: an instance attribute, so it is never shipped into a sandbox.
            vars(tool)["_workspace_client"] = self.workspace_client
            tools.append(tool)
        return tools
