"""Invocation-local relay. Neither Pi nor model arguments select workspace URLs or credentials."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import httpx
from aiohttp import ClientSession, ClientTimeout, StreamReader, web
from anyio import fail_after
from databricks.sdk import WorkspaceClient
from mcp import ClientSession as MCPSession
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult, TextContent, Tool

from databricks_agentkit import InvocationContext
from databricks_agentkit.pi._rpc import run_process
from databricks_agentkit.runtime.errors import InvocationError, InvocationFailure, describe_failure
from databricks_agentkit.runtime.pi_manifest import validate_pi_manifest
from databricks_agentkit.runtime.tool_manifest import parse_tools, project_root, tomllib
from databricks_agentkit.runtime.workspace import workspace_headers

_logger = logging.getLogger(__name__)
_MCP_TIMEOUT = 20.0


async def _caller_headers(client: WorkspaceClient) -> dict[str, str]:
    return {**workspace_headers(), **await asyncio.to_thread(client.config.authenticate)}


@dataclass(frozen=True)
class _UCClient:
    """Use MCP directly to avoid databricks-mcp 0.9.2's blocking diagnostic POST."""

    server_url: str
    workspace_client: WorkspaceClient

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[MCPSession]:
        # Bound the whole exchange, even if the server keeps a stream open with heartbeats.
        with fail_after(_MCP_TIMEOUT):
            headers = await _caller_headers(self.workspace_client)
            authorization = headers.get("Authorization", "")
            if not authorization.startswith("Bearer ") or not authorization[7:].strip():
                raise ValueError("UC functions require request-user bearer authentication.")
            async with (
                httpx.AsyncClient(headers=headers, trust_env=False, timeout=_MCP_TIMEOUT) as http,
                streamable_http_client(self.server_url, http_client=http) as (reader, writer, _),
                MCPSession(reader, writer) as session,
            ):
                await session.initialize()
                yield session

    async def alist_tools(self) -> list[Tool]:
        async with self._session() as session:
            listing = await session.list_tools()
            if listing.nextCursor:
                raise ValueError("Expected a single UC function.")
            return listing.tools

    async def acall_tool(self, name: str, arguments: dict[str, Any]) -> CallToolResult:
        async with self._session() as session:
            return await session.call_tool(name, arguments)


@dataclass(frozen=True)
class _Function:
    client: _UCClient
    remote_name: str
    schema: dict[str, Any]


async def _functions(client: WorkspaceClient) -> dict[str, _Function]:
    with (project_root() / "agent.toml").open("rb") as source:
        document = tomllib.load(source)
    validate_pi_manifest(document)
    bindings = parse_tools(document, expected_framework="pi")
    functions = {}
    for binding in bindings:
        assert binding.function
        path = binding.function.replace(".", "/")
        url = f"{client.config.host.rstrip('/')}/api/2.0/mcp/functions/{path}"
        mcp = _UCClient(server_url=url, workspace_client=client)
        (tool,) = await mcp.alist_tools()
        if tool.name != binding.function.replace(".", "__"):
            raise ValueError("Unexpected UC function returned by discovery.")
        name = "managed_" + binding.id
        functions[name] = _Function(
            mcp,
            tool.name,
            {
                "name": name,
                "description": tool.description or binding.function,
                "parameters": tool.inputSchema,
            },
        )
    return functions


class GatewayError(RuntimeError):
    """Only forward numeric status and retry information to the runtime error mapper."""

    def __init__(self, status: int, retry_after: str | None = None):
        super().__init__("Databricks AI Gateway request failed.")
        self.status_code = status
        self.retry_after_secs = (
            int(retry_after)
            if retry_after and len(retry_after) <= 9 and retry_after.isdecimal()
            else None
        )


def safe_failure(exc: Exception) -> InvocationError:
    """Keep runtime status classification without retaining upstream bodies or diagnostics."""
    failure = describe_failure(
        GatewayError(504) if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) else exc
    )
    details = {
        key: failure.error[key]
        for key in ("code", "retry_after", "upstream_status")
        if key in failure.error
    }
    details["type"] = "InvocationError"
    details["message"] = (
        "Pi turn failed. Check the runtime installation, model and tool permissions."
    )
    return InvocationError(InvocationFailure(details, failure.status_code))


async def _gateway_lines(content: StreamReader) -> AsyncIterator[bytes]:
    # A signed block can exceed aiohttp's version-dependent readline limit.
    remaining = 2_000_000
    pending = bytearray()
    async for chunk in content.iter_chunked(8192):
        remaining -= len(chunk)
        if remaining < 0:
            raise ValueError("Gateway response too large.")
        start = 0
        while (end := chunk.find(b"\n", start)) >= 0:
            pending.extend(chunk[start : end + 1])
            yield bytes(pending)
            pending.clear()
            start = end + 1
        pending.extend(chunk[start:])
    if pending:
        yield bytes(pending)


class _GatewayReply:
    """Translate one streamed gateway response to the text deltas Pi understands."""

    def __init__(self, model: str) -> None:
        # Request-local diagnostics must never include values supplied by Pi or the gateway.
        self.stage = "model request"
        self.follow_up = False
        self.done = False
        self.call_id: str | None = None
        self.signed: list[dict[str, Any]] = []
        self._summary: list[str] = []
        self._claude = "claude" in model.lower()

    def restore_content(self, message: dict[str, Any]) -> None:
        content = message.get("content")
        if self.signed:
            parts = [{"type": "text", "text": content}] if content else []
            message["content"] = [*self.signed, *parts]
        elif self._claude and not content:
            # Claude rejects an empty assistant message even when it calls a tool.
            message["content"] = " "

    def _text(self, parts: list[Any]) -> str:
        text = []
        for part in parts:
            if isinstance(part, str):
                text.append(part)
            elif part["type"] == "text":
                text.append(part.get("text") or "")
            elif part["type"] == "reasoning":
                for fragment in part["summary"]:
                    self._summary.append(fragment.get("text") or "")
                    if signature := fragment.get("signature"):
                        summary = {
                            "type": "summary_text",
                            "text": "".join(self._summary),
                            "signature": signature,
                        }
                        self.signed.append({"type": "reasoning", "summary": [summary]})
                        self._summary.clear()
            else:
                raise ValueError("Unsupported gateway content.")
        return "".join(text)

    def translate(self, line: bytes) -> bytes:
        if not line.startswith(b"data:"):
            return line
        if line[5:].strip() == b"[DONE]":
            self.done = True
            return line
        self.stage = "SSE parsing"
        event = json.loads(line[5:])
        # A service alias can be repointed. Prefer the model served for this particular reply.
        if isinstance(model := event.get("model"), str) and model:
            self._claude = "claude" in model.lower()
        changed = False
        choices = event.get("choices") or []
        if len(choices) > 1:
            raise ValueError("Expected a single model response.")
        for choice in choices:
            delta = choice.get("delta") or {}
            if calls := delta.get("tool_calls"):
                self.stage = "tool assembly"
                self.call_id = self.call_id or calls[0].get("id")
            if isinstance(content := delta.get("content"), list):
                self.stage = "SSE content translation"
                delta["content"] = self._text(content)
                changed = True
        return b"data: " + json.dumps(event).encode() + b"\n" if changed else line


class _Broker:
    def __init__(
        self,
        client: WorkspaceClient,
        model: str,
        history: list[dict[str, str]],
        functions: dict[str, _Function],
    ):
        self.client = client
        self.model = model
        self.history = history
        self.functions = functions
        self.token = secrets.token_hex(32)
        self.failure: InvocationError | None = None
        self.remaining = 12
        # Claude requires signed blocks on tool follow-ups. Keep them in this relay only,
        # keyed by the first tool call of each assistant message, never in Pi or history.
        self._tool_replies: dict[str, _GatewayReply] = {}

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if not hmac.compare_digest(
            request.headers.get("Authorization", ""), "Bearer " + self.token
        ):
            raise web.HTTPUnauthorized()
        self.remaining -= 1
        reply = _GatewayReply(self.model)
        is_tool = request.path == "/tool"
        if is_tool:
            reply.stage = "tool request"
        try:
            if self.remaining < 0 or self.failure:
                raise ValueError
            data = await request.json()
            if is_tool:
                fn = self.functions[data["name"]]
                args = data["args"]
                if not isinstance(args, dict):
                    raise ValueError
                reply.stage = "tool execution"
                result = await fn.client.acall_tool(fn.remote_name, args)
                if result.isError:
                    raise ValueError
                parts = []
                for item in result.content:
                    if not isinstance(item, TextContent):
                        raise ValueError
                    parts.append(item.text)
                text = "\n".join(parts)
                if len(text) > 32768:
                    raise ValueError
                return web.Response(text=text)
            return await self._chat(request, data, reply)
        except Exception as exc:
            if not self.failure:
                _logger.warning(
                    "Pi relay failed during %s%s",
                    reply.stage,
                    " (tool follow-up)" if reply.follow_up else "",
                )
                self.failure = safe_failure(exc)
            raise web.HTTPBadRequest(text="Pi request failed.") from None

    async def _chat(
        self, request: web.Request, data: dict[str, Any], reply: _GatewayReply
    ) -> web.StreamResponse:
        if data["model"] != self.model or data["stream"] is not True:
            raise ValueError
        messages = data["messages"]
        for message in messages:
            if message.get("role") != "assistant" or not (calls := message.get("tool_calls")):
                continue
            reply.stage = "tool replay"
            if previous := self._tool_replies.get(calls[0]["id"]):
                previous.restore_content(message)
            reply.follow_up = True
        reply.stage = "tool validation"
        offset = int(messages[0]["role"] in {"system", "developer"})
        body = {
            "messages": [*messages[:offset], *self.history, *messages[offset:]],
            "model": self.model,
            "stream": True,
            "max_tokens": 4096,
        }
        if self.functions:
            if {tool["function"]["name"] for tool in data["tools"]} != set(self.functions):
                raise ValueError
            body["tools"] = [
                {"type": "function", "function": fn.schema} for fn in self.functions.values()
            ]
        elif data.get("tools"):
            raise ValueError
        reply.stage = "model authentication"
        url = self.client.config.host.rstrip("/") + "/ai-gateway/mlflow/v1/chat/completions"
        headers = await _caller_headers(self.client)
        reply.stage = "model transport"
        async with ClientSession(timeout=ClientTimeout(total=75)) as session:
            async with session.post(
                url, headers=headers, json=body, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise GatewayError(response.status, response.headers.get("Retry-After"))
                if response.content_type != "text/event-stream":
                    raise GatewayError(502)
                reply.stage = "SSE delivery"
                stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await stream.prepare(request)
                reply.stage = "SSE read"
                async for line in _gateway_lines(response.content):
                    translated = reply.translate(line)
                    if reply.call_id:
                        reply.stage = "tool assembly"
                        self._tool_replies[reply.call_id] = reply
                    reply.stage = "SSE delivery"
                    if reply.done:
                        # Pi closes its reader at [DONE]. Finish in the same write so a late
                        # gateway keepalive cannot turn a completed response into a failure.
                        await stream.write_eof(b"data: [DONE]\n\n")
                        return stream
                    await stream.write(translated)
                    reply.stage = "SSE read"
                reply.stage = "SSE delivery"
                await stream.write_eof()
                return stream


async def complete(
    prompt: str,
    context: InvocationContext,
    model: str,
    client: WorkspaceClient,
    history: list[dict[str, str]],
) -> str:
    functions = await _functions(client)
    broker = _Broker(client, model, history, functions)
    app = web.Application(client_max_size=512 * 1024)
    app.router.add_post("/chat/completions", broker.handle)
    app.router.add_post("/tool", broker.handle)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=1)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        url = f"http://127.0.0.1:{runner.addresses[0][1]}"
        try:
            answer = await run_process(
                prompt, context, model, url, broker.token, [fn.schema for fn in functions.values()]
            )
        except Exception:
            if broker.failure:
                raise broker.failure from None
            _logger.warning("Pi process failed during RPC")
            raise
        if broker.failure:
            raise broker.failure
        if broker.remaining == 12:
            raise RuntimeError("Pi did not complete through the configured gateway.")
        return answer
    finally:
        await runner.cleanup()
