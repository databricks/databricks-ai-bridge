"""Expose only manifest-bound UC functions over the SDK's in-process MCP channel."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

import httpx
from claude_agent_sdk import SdkMcpTool
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import TextContent

from databricks_agentkit.claude._gateway import log_failure
from databricks_agentkit.runtime.errors import describe_failure
from databricks_agentkit.runtime.tool_manifest import load_tools


async def _bind(session: ClientSession, name: str, function: str) -> SdkMcpTool[Any]:
    await session.initialize()
    listing = await session.list_tools()
    expected = function.replace(".", "__")
    if listing.nextCursor or [tool.name for tool in listing.tools] != [expected]:
        raise ValueError("The UC endpoint must expose exactly the configured function.")
    spec = listing.tools[0]

    async def call(arguments: dict[str, Any]) -> dict[str, Any]:
        try:
            result = await session.call_tool(expected, arguments)
            if not result.isError and all(item.type == "text" for item in result.content):
                text = "\n".join(
                    item.text for item in result.content if isinstance(item, TextContent)
                )
                if len(text) <= 16_384:
                    return {"content": [{"type": "text", "text": text}]}
        except Exception as exc:  # Never include workspace exceptions in the model context.
            log_failure("mcp_tool", describe_failure(exc))
        else:
            log_failure("mcp_tool", None)
        return {"is_error": True, "content": [{"type": "text", "text": "UC function failed."}]}

    # The SDK treats a schema without properties as a map of Python argument types.
    schema = {"properties": {}, **spec.inputSchema}
    return SdkMcpTool(name, spec.description or name, schema, call)


@asynccontextmanager
async def managed_tools(host: str, headers: dict[str, str]) -> AsyncIterator[list[SdkMcpTool[Any]]]:
    # HTTP failures in MCP background tasks surface only when the task groups exit.
    discovered = False
    try:
        async with AsyncExitStack() as stack:
            tools = await _discover(stack, host, headers)
            discovered = True
            yield tools
    except Exception as exc:
        log_failure("mcp_tool" if discovered else "mcp_discovery", describe_failure(exc))
        raise


async def _discover(
    stack: AsyncExitStack, host: str, headers: dict[str, str]
) -> list[SdkMcpTool[Any]]:
    bindings = load_tools(expected_framework="claude")
    tools = []
    for binding in bindings:
        assert binding.function is not None
        url = host + "/api/2.0/mcp/functions/" + binding.function.replace(".", "/")
        http = await stack.enter_async_context(
            httpx.AsyncClient(headers=headers, trust_env=False, timeout=20)
        )
        reader, writer, _ = await stack.enter_async_context(
            streamable_http_client(url, http_client=http)
        )
        session = await stack.enter_async_context(ClientSession(reader, writer))
        tools.append(await _bind(session, binding.id, binding.function))
    return tools
