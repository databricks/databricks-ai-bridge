"""One ephemeral Messages endpoint per turn. Databricks credentials stay in the host."""

from __future__ import annotations

import asyncio
import logging
import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal

import httpx
from aiohttp import web

from databricks_agentkit.runtime.errors import InvocationError, InvocationFailure, describe_failure


class ConversationTooLong(ValueError):
    """The host cannot send another turn with the current history."""


class UnsupportedRuntime(RuntimeError):
    """The bundled CLI cannot run in this environment."""


_HOST_MESSAGES: dict[type[Exception], str] = {
    ConversationTooLong: "Conversation is too long. Start a new session.",
    UnsupportedRuntime: "Use an isolated Linux runtime without system Claude configuration.",
}


def log_failure(
    stage: Literal["gateway", "mcp_discovery", "mcp_tool"], failure: InvocationFailure | None
) -> None:
    # Log neither the exception nor request metadata. Even the URL can identify a private tool.
    status = failure.error.get("upstream_status", failure.status_code) if failure else None
    logging.getLogger(__name__).warning(
        "Claude failure stage=%s status=%s",
        stage,
        status if type(status) is int and 100 <= status <= 599 else "unknown",
    )


def turn_error(exc: Exception) -> InvocationError:
    """Keep runtime status and retry metadata, without returning CLI or workspace text."""
    if isinstance(exc, asyncio.TimeoutError):
        exc = httpx.TimeoutException("Claude turn timed out.")
    failure = describe_failure(exc)
    safe = {
        key: value
        for key, value in failure.error.items()
        if key in {"code", "type", "upstream_status", "retry_after"}
    }
    safe["message"] = _HOST_MESSAGES.get(
        type(exc), "Claude turn failed. Check the model, tool access and session configuration."
    )
    return InvocationError(InvocationFailure(error=safe, status_code=failure.status_code))


@asynccontextmanager
async def messages_gateway(
    host: str, headers: dict[str, str], model: str
) -> AsyncIterator[tuple[str, str, asyncio.Future[InvocationError]]]:
    key = secrets.token_hex(32)
    failed: asyncio.Future[InvocationError] = asyncio.get_running_loop().create_future()

    async def messages(request: web.Request) -> web.StreamResponse:
        if request.headers.get("x-api-key") != key:
            raise web.HTTPUnauthorized()
        body = await request.json()
        if body.get("model") != model or body.get("stream") is not True:
            raise web.HTTPBadRequest()
        body["max_tokens"] = min(body["max_tokens"], 4096)
        try:
            return await forward(request, body)
        except httpx.HTTPError as exc:
            error = turn_error(exc)
            if not failed.done():
                log_failure("gateway", error.failure)
                failed.set_result(error)
            return web.Response(status=error.failure.status_code)

    async def forward(request: web.Request, body: dict) -> web.StreamResponse:
        async with httpx.AsyncClient(trust_env=False, timeout=60) as http:
            async with http.stream(
                "POST",
                host + "/ai-gateway/anthropic/v1/messages",
                headers={**headers, "anthropic-version": "2023-06-01"},
                json=body,
            ) as response:
                response.raise_for_status()
                if response.status_code != 200:
                    raise web.HTTPBadGateway()
                stream = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
                await stream.prepare(request)
                async for chunk in response.aiter_bytes():
                    await stream.write(chunk)
                return stream

    app = web.Application()
    app.router.add_post("/v1/messages", messages)
    runner = web.AppRunner(app, access_log=None, shutdown_timeout=2, handler_cancellation=True)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", key, failed
    finally:
        await runner.cleanup()
