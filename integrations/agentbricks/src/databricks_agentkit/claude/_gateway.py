"""One ephemeral Messages endpoint per turn. Databricks credentials stay in the host."""

from __future__ import annotations

import secrets
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from aiohttp import web


@asynccontextmanager
async def messages_gateway(
    host: str, headers: dict[str, str], model: str
) -> AsyncIterator[tuple[str, str]]:
    key = secrets.token_hex(32)

    async def messages(request: web.Request) -> web.StreamResponse:
        if request.headers.get("x-api-key") != key:
            raise web.HTTPUnauthorized()
        body = await request.json()
        if body.get("model") != model or body.get("stream") is not True:
            raise web.HTTPBadRequest()
        body["max_tokens"] = min(body["max_tokens"], 4096)
        async with httpx.AsyncClient(trust_env=False, timeout=60) as http:
            async with http.stream(
                "POST",
                host + "/ai-gateway/anthropic/v1/messages",
                headers={**headers, "anthropic-version": "2023-06-01"},
                json=body,
            ) as response:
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
        yield f"http://127.0.0.1:{runner.addresses[0][1]}", key
    finally:
        await runner.cleanup()
