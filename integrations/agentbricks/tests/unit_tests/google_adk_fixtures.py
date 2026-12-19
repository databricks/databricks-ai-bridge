"""Real local servers for the Google ADK adapter tests: an MCP server and an AI Gateway."""

import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest


def _free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def mcp_server():
    """A streamable-HTTP MCP server whose tool returns the request ``_meta`` and auth it got.

    Yields ``.url`` and ``.calls`` (the ``code`` of every call the server received).
    """
    import uvicorn

    try:
        from mcp.server.fastmcp import Context, FastMCP
    except ImportError:  # mcp 2.x
        from mcp.server.mcpserver import Context  # ty: ignore[unresolved-import]
        from mcp.server.mcpserver import (  # ty: ignore[unresolved-import]
            MCPServer as FastMCP,
        )

    server = FastMCP("sandbox")
    calls = []

    @server.tool()
    def echo_meta(code: str, ctx: Context) -> dict:
        """Run code (echoes what the request carried)."""
        calls.append(code)
        meta = ctx.request_context.meta
        request = ctx.request_context.request
        return {
            "code": code,
            # A model on mcp 1.x, a plain dict on 2.x.
            "meta": meta.model_dump(exclude_none=True) if hasattr(meta, "model_dump") else meta,
            "authorization": request.headers.get("authorization") if request else None,
        }

    port = _free_port()
    config = uvicorn.Config(
        server.streamable_http_app(), host="127.0.0.1", port=port, log_level="error"
    )
    runner = uvicorn.Server(config)
    thread = threading.Thread(target=runner.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not runner.started and time.time() < deadline:
        time.sleep(0.05)
    yield SimpleNamespace(url=f"http://127.0.0.1:{port}/mcp", calls=calls)
    runner.should_exit = True
    thread.join(timeout=10)


class _Gateway(BaseHTTPRequestHandler):
    """An OpenAI-compatible chat completions endpoint that records each request."""

    requests: list = []

    def log_message(self, format, *args):  # keep test output quiet
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.requests.append(
            {
                "path": self.path,
                "headers": {key.lower(): value for key, value in self.headers.items()},
                "body": body,
            }
        )
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for chunk in (
                {"delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None},
                {"delta": {"content": "lo"}, "finish_reason": "stop"},
            ):
                event = {
                    "id": "c1",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": body["model"],
                    "choices": [{"index": 0, **chunk}],
                }
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            return
        message = {"role": "assistant", "content": "Hello"}
        if body.get("tools") and not any(m.get("role") == "tool" for m in body["messages"]):
            # Offered tools and none has run yet: call the first one.
            name = body["tools"][0]["function"]["name"]
            message = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call-1",
                        "type": "function",
                        "function": {"name": name, "arguments": "{}"},
                    }
                ],
            }
        payload = json.dumps(
            {
                "id": "c1",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [{"index": 0, "message": message, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@pytest.fixture
def gateway():
    _Gateway.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", _Gateway.requests
    server.shutdown()


@pytest.fixture
def gateway():
    """An OpenAI-compatible gateway on localhost; yields its base URL and the requests it got."""
    _Gateway.requests = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", _Gateway.requests
    server.shutdown()
