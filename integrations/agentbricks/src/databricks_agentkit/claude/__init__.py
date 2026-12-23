"""Run Claude Agent SDK turns through the Databricks Anthropic Messages API."""

from __future__ import annotations

import asyncio
import json
import re
import tempfile
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack, suppress
from typing import Any

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    SdkMcpTool,
    StreamEvent,
    create_sdk_mcp_server,
)
from databricks.sdk import WorkspaceClient

from databricks_agentkit.claude._gateway import messages_gateway
from databricks_agentkit.claude._gateway import turn_error as turn_error
from databricks_agentkit.claude._sessions import Conversation as Conversation
from databricks_agentkit.claude._tools import managed_tools
from databricks_agentkit.claude._transport import BundledCLI
from databricks_agentkit.runtime.workspace import workspace_headers


async def _interrupt(client: ClaudeSDKClient) -> None:
    await client.interrupt()
    async for message in client.receive_response():
        if isinstance(message, ResultMessage):
            break


async def _stream(
    client: ClaudeSDKClient, prompt: str, on_delta: Callable[[str], Awaitable[None]]
) -> str:
    await client.query(prompt)
    size = 0
    async for message in client.receive_response():
        if isinstance(message, StreamEvent) and message.parent_tool_use_id is None:
            event = message.event
            delta = event.get("delta", {})
            if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
                text = delta["text"]
                size += len(text)
                if size > 32_768:
                    raise ValueError("Claude output limit exceeded.")
                if text:
                    await on_delta(text)
        elif isinstance(message, AssistantMessage) and message.error:
            raise RuntimeError("Claude model request failed.")
        elif isinstance(message, ResultMessage):
            if (
                message.is_error
                or message.subtype != "success"
                or message.permission_denials
                or message.deferred_tool_use
                or message.terminal_reason not in (None, "completed")
                or not message.result
                or len(message.result) > 32_768
            ):
                raise RuntimeError("Claude did not complete this turn.")
            return message.result
    raise RuntimeError("Claude closed without a result.")


async def _run_cli(
    prompt: str,
    *,
    gateway: str,
    token: str,
    model: str,
    instructions: str,
    tools: list[SdkMcpTool[Any]],
    on_delta: Callable[[str], Awaitable[None]],
) -> str:
    with tempfile.TemporaryDirectory(prefix="agentbricks-claude-") as directory:
        env = {
            "HOME": directory,
            "TMPDIR": directory,
            "CLAUDE_CONFIG_DIR": directory,
            "CLAUDE_CODE_ENTRYPOINT": "sdk-py",
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS": "1",
            "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "4096",
            "ANTHROPIC_BASE_URL": gateway,
            "ANTHROPIC_API_KEY": token,
            "ENABLE_TOOL_SEARCH": "false",
        }
        transport = BundledCLI(directory, env, model, instructions, [tool.name for tool in tools])
        options = ClaudeAgentOptions(
            verbatim_prompts=True,
            mcp_servers={"managed": create_sdk_mcp_server("managed", tools=tools)} if tools else {},
        )
        client = ClaudeSDKClient(options=options, transport=transport)
        try:
            await asyncio.wait_for(client.connect(), 20)
            try:
                return await _stream(client, prompt, on_delta)
            except BaseException:
                with suppress(Exception):
                    await asyncio.wait_for(_interrupt(client), 2)
                raise
        finally:
            try:
                await asyncio.wait_for(client.disconnect(), 5)
            finally:
                await transport.close()


async def run_turn(
    question: str,
    *,
    model: str,
    instructions: str,
    conversation: Conversation,
    workspace: WorkspaceClient,
    on_delta: Callable[[str], Awaitable[None]],
) -> str:
    """Run one bounded turn with the runtime's caller-namespaced session and user client."""
    host = workspace.config.host.rstrip("/")
    if not re.fullmatch(r"https://[A-Za-z0-9.-]+", host) or not re.fullmatch(
        r"system\.ai\.claude-[a-z0-9-]+", model
    ):
        raise ValueError("Claude requires a workspace and a Claude model service.")
    headers = {**await asyncio.to_thread(workspace.config.authenticate), **workspace_headers()}
    history = await conversation.history()
    prompt = json.dumps({"history": history, "question": question}, ensure_ascii=False)
    if len(prompt.encode()) > 128_000:
        raise ValueError("Conversation is too long. Start a new session.")
    async with AsyncExitStack() as stack:
        tools = await managed_tools(stack, host, headers)
        async with messages_gateway(host, headers, model) as (gateway, key, failed):
            cli = asyncio.create_task(
                _run_cli(
                    prompt,
                    gateway=gateway,
                    token=key,
                    model=model,
                    instructions=instructions,
                    tools=tools,
                    on_delta=on_delta,
                )
            )
            try:
                # Stop before the CLI can retry or replace the upstream error with SDK text.
                await asyncio.wait((cli, failed), return_when=asyncio.FIRST_COMPLETED)
            finally:
                cli.cancel()
                await asyncio.gather(cli, return_exceptions=True)
    # MCP task groups wrap errors raised inside the stack in an ExceptionGroup.
    # Read both results after clean shutdown so runtime status and retry metadata survive.
    if failed.done():
        raise failed.result()
    answer = cli.result()
    await asyncio.to_thread(conversation.append, question, answer)
    return answer
