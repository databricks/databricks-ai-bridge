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


CLAUDE_SIGNATURE = "CAQSqwUKDAgBEAEYAiIEdGVzdA=="


def claude_reasoning(text: str, signature: str = "") -> list[dict]:
    """A Claude 5.x reasoning content part as the AI Gateway returns it."""
    return [
        {
            "type": "reasoning",
            "summary": [{"type": "summary_text", "text": text, "signature": signature}],
        }
    ]


class _Gateway(BaseHTTPRequestHandler):
    """An OpenAI-compatible chat completions endpoint that records each request."""

    requests: list = []
    claude5 = False
    # Requests left to reject with the gateway's rate-limit error before answering.
    throttled = 0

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
        if _Gateway.throttled:
            _Gateway.throttled -= 1
            payload = json.dumps({"error_code": "REQUEST_LIMIT_EXCEEDED"}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(payload)
            return
        if self.claude5:
            self._claude5(body)
            return
        # Offered tools and none has run yet: call the first one.
        call_tool = body.get("tools") and not any(m.get("role") == "tool" for m in body["messages"])
        tool_call = {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": call_tool and body["tools"][0]["function"]["name"],
                "arguments": "{}",
            },
        }
        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            calling = {"role": "assistant", "tool_calls": [{"index": 0, **tool_call}]}
            chunks = [
                {"delta": {"role": "assistant", "content": "Hel"}, "finish_reason": None},
                {"delta": {"content": "lo"}, "finish_reason": "stop"},
            ]
            if call_tool:
                chunks = [{"delta": calling, "finish_reason": "tool_calls"}]
            for chunk in chunks:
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
        if call_tool:
            message = {"role": "assistant", "content": None, "tool_calls": [tool_call]}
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
        self._json(payload)

    def _json(self, payload: bytes):
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _claude5(self, body):
        """Claude 5.x replies: signed reasoning parts, then a tool call (before any tool has run)
        or a text part."""
        called = any(m.get("role") == "tool" for m in body["messages"])
        thought = "Answer now." if called else "Check the clock."
        reasoning = claude_reasoning(thought) + claude_reasoning("", CLAUDE_SIGNATURE)
        tool_call = {
            "id": "toolu_1",
            "type": "function",
            "function": {"name": body["tools"][0]["function"]["name"], "arguments": "{}"},
        }
        answer = [{"type": "text", "text": "It is noon."}]
        finish = "stop" if called else "tool_calls"
        if not body.get("stream"):
            message = {"role": "assistant", "content": reasoning + (answer if called else [])}
            if not called:
                message["tool_calls"] = [tool_call]
            choice = {"index": 0, "message": message, "finish_reason": finish}
            self._json(
                json.dumps(
                    {
                        "id": "c1",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [choice],
                    }
                ).encode()
            )
            return
        # Streamed as the gateway does: one reasoning part per chunk, the signature last.
        deltas = [{"role": "assistant", "content": claude_reasoning(thought[:5])}]
        deltas += [{"content": claude_reasoning(thought[5:])}]
        deltas += [{"content": claude_reasoning("", CLAUDE_SIGNATURE)}]
        deltas += [{"content": answer}] if called else [{"tool_calls": [{"index": 0, **tool_call}]}]
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for index, delta in enumerate(deltas):
            choice = {
                "index": 0,
                "delta": delta,
                "finish_reason": finish if index == len(deltas) - 1 else None,
            }
            event = {
                "id": "c1",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": body["model"],
                "choices": [choice],
            }
            self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
        self.wfile.write(b"data: [DONE]\n\n")


def _serve(claude5: bool):
    _Gateway.requests = []
    _Gateway.claude5 = claude5
    _Gateway.throttled = 0
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Gateway)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


@pytest.fixture
def gateway():
    """An OpenAI-compatible gateway on localhost; yields its base URL and the requests it got."""
    server = _serve(claude5=False)
    yield f"http://127.0.0.1:{server.server_port}", _Gateway.requests
    server.shutdown()


@pytest.fixture
def claude5_gateway():
    """Like ``gateway``, but replies as Claude 5.x does: signed ``reasoning`` content parts first.

    It calls the first offered tool until a tool result is in the history, then answers in text.
    """
    server = _serve(claude5=True)
    yield f"http://127.0.0.1:{server.server_port}", _Gateway.requests
    server.shutdown()
