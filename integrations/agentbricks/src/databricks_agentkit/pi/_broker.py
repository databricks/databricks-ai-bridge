"""Invocation-local relay. Neither Pi nor model arguments select workspace URLs or credentials."""

from __future__ import annotations

import asyncio
import hmac
import secrets
from dataclasses import dataclass
from typing import Any

from aiohttp import ClientSession, ClientTimeout, web
from databricks.sdk import WorkspaceClient
from databricks_mcp import DatabricksMCPClient

from databricks_agentkit import InvocationContext
from databricks_agentkit.pi._rpc import run_process
from databricks_agentkit.runtime.errors import InvocationError, InvocationFailure, describe_failure
from databricks_agentkit.runtime.pi_manifest import validate_pi_manifest
from databricks_agentkit.runtime.tool_manifest import parse_tools, project_root, tomllib
from databricks_agentkit.runtime.workspace import workspace_headers


@dataclass(frozen=True)
class _Function:
    client: DatabricksMCPClient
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
        mcp = DatabricksMCPClient(server_url=url, workspace_client=client)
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
    failure = describe_failure(GatewayError(504) if isinstance(exc, asyncio.TimeoutError) else exc)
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

    async def handle(self, request: web.Request) -> web.StreamResponse:
        if not hmac.compare_digest(
            request.headers.get("Authorization", ""), "Bearer " + self.token
        ):
            raise web.HTTPUnauthorized()
        self.remaining -= 1
        try:
            if self.remaining < 0 or self.failure:
                raise ValueError
            data = await request.json()
            if request.path == "/tool":
                fn = self.functions[data["name"]]
                args = data["args"]
                if not isinstance(args, dict):
                    raise ValueError
                result = await fn.client.acall_tool(fn.remote_name, args)
                if result.isError or any(item.type != "text" for item in result.content):
                    raise ValueError
                text = "\n".join(item.text for item in result.content if item.type == "text")
                if len(text) > 32768:
                    raise ValueError
                return web.Response(text=text)
            return await self._chat(request, data)
        except Exception as exc:
            self.failure = self.failure or safe_failure(exc)
            raise web.HTTPBadRequest(text="Pi request failed.") from None

    async def _chat(self, request: web.Request, data: dict[str, Any]) -> web.StreamResponse:
        if data["model"] != self.model or data["stream"] is not True:
            raise ValueError
        messages = data["messages"]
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
        url = self.client.config.host.rstrip("/") + "/ai-gateway/mlflow/v1/chat/completions"
        headers = {
            **workspace_headers(),
            **await asyncio.to_thread(self.client.config.authenticate),
        }
        async with ClientSession(timeout=ClientTimeout(total=75)) as session:
            async with session.post(
                url, headers=headers, json=body, allow_redirects=False
            ) as response:
                if response.status != 200:
                    raise GatewayError(response.status, response.headers.get("Retry-After"))
                if response.content_type != "text/event-stream":
                    raise GatewayError(502)
                stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await stream.prepare(request)
                size = 0
                async for chunk in response.content.iter_chunked(8192):
                    size += len(chunk)
                    if size > 2_000_000:
                        raise ValueError
                    await stream.write(chunk)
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
            raise
        if broker.failure:
            raise broker.failure
        if broker.remaining == 12:
            raise RuntimeError("Pi did not complete through the configured gateway.")
        return answer
    finally:
        await runner.cleanup()
