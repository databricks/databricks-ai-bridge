from __future__ import annotations

import asyncio
import importlib
import socket
import threading
import time
from importlib.metadata import version
from unittest.mock import MagicMock

import pytest

pytest.importorskip("mcp")
import uvicorn

from databricks_anthropic.sandbox import mcp
from databricks_anthropic.sandbox.launcher import SandboxMcpServer


@pytest.mark.asyncio
async def test_mcp_tool_discovery_uses_matching_client_and_closes_it(monkeypatch):
    major_version = int(version("mcp").split(".")[0])
    server_module = importlib.import_module(
        "mcp.server.mcpserver" if major_version >= 2 else "mcp.server.fastmcp"
    )
    server_type = server_module.MCPServer if major_version >= 2 else server_module.FastMCP
    server = server_type("local-test")

    @server.tool()
    def echo(text: str) -> str:
        return text

    app = server.streamable_http_app()
    seen_headers = []

    async def capture_request(scope, receive, send):
        if scope["type"] == "http":
            seen_headers.append(dict(scope["headers"]))
        await app(scope, receive, send)

    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    server_process = uvicorn.Server(uvicorn.Config(capture_request, log_level="error"))
    server_thread = threading.Thread(target=server_process.run, kwargs={"sockets": [listener]})
    server_thread.start()
    deadline = time.monotonic() + 10
    try:
        while (
            not server_process.started and server_thread.is_alive() and time.monotonic() < deadline
        ):
            await asyncio.sleep(0.01)
        assert server_process.started
        http_module = importlib.import_module("httpx2" if major_version >= 2 else "httpx")
        client_type = http_module.AsyncClient
        clients = []

        def create_client(*args, **kwargs):
            client = client_type(*args, **kwargs)
            clients.append(client)
            return client

        monkeypatch.setattr(http_module, "AsyncClient", create_client)
        workspace = MagicMock()
        workspace.config.authenticate.return_value = {"Authorization": "Bearer local-test"}
        workspace.config.user_agent = "local-agent"
        monkeypatch.setattr(mcp, "tag", lambda client: client)
        tools = await mcp.alist_mcp_custom_tools(
            workspace, SandboxMcpServer(name="local", url=f"http://127.0.0.1:{port}/mcp")
        )
        assert [tool["name"] for tool in tools] == ["echo"]
        assert tools[0]["input_schema"]["properties"]["text"]["type"] == "string"
        assert len(clients) == 1 and isinstance(clients[0], client_type)
        assert clients[0].is_closed
        assert any(
            headers.get(b"authorization") == b"Bearer local-test" for headers in seen_headers
        )
        assert any(headers.get(b"user-agent") == b"local-agent" for headers in seen_headers)
    finally:
        server_process.should_exit = True
        server_thread.join(timeout=10)
        listener.close()
        assert not server_thread.is_alive()
