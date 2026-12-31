"""A minimal stream-json transport for the pinned, bundled Claude Code CLI."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from contextlib import suppress
from importlib.resources import files
from pathlib import Path
from typing import Any

from claude_agent_sdk import Transport

from databricks_agentkit.claude._gateway import UnsupportedRuntime


class BundledCLI(Transport):
    """The default SDK transport merges os.environ. Apps must start with a clean environment."""

    def __init__(
        self, directory: str, env: dict[str, str], model: str, instructions: str, tools: list[str]
    ):
        self.directory = directory
        self.env = env
        self.process: asyncio.subprocess.Process | None = None
        self.args = [
            str(files("claude_agent_sdk").joinpath("_bundled").joinpath("claude")),
            "--input-format=stream-json",
            "--output-format=stream-json",
            "--verbose",
            "--print",
            "--disable-slash-commands",
            "--bare",
            "--restricted",
            "--no-session-persistence",
            "--setting-sources=",
            "--strict-mcp-config",
            "--tools=",
            "--permission-mode=dontAsk",
            "--include-partial-messages",
            "--max-turns=6",
            "--max-budget-usd=2",
            f"--model={model}",
            f"--system-prompt={instructions}",
        ]
        if tools:
            self.args.extend(
                [
                    "--mcp-config",
                    '{"mcpServers":{"managed":{"type":"sdk","name":"managed"}}}',
                    "--allowedTools=" + ",".join(f"mcp__managed__{name}" for name in tools),
                ]
            )

    async def connect(self) -> None:
        # Managed policy can still inject hooks, credentials and plugins under --bare.
        policy = Path("/etc/claude-code")
        if sys.platform != "linux" or any(policy.glob("managed-*")):
            raise UnsupportedRuntime()
        self.process = await asyncio.create_subprocess_exec(
            *self.args,
            cwd=self.directory,
            env=self.env,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            limit=2**20,
        )

    def is_ready(self) -> bool:
        return self.process is not None and self.process.returncode is None

    async def write(self, data: str) -> None:
        assert self.process and self.process.stdin
        self.process.stdin.write(data.encode())
        await self.process.stdin.drain()

    async def read_messages(self) -> AsyncIterator[dict[str, Any]]:
        assert self.process and self.process.stdout
        async for line in self.process.stdout:
            yield json.loads(line)

    async def end_input(self) -> None:
        if self.process and self.process.stdin:
            self.process.stdin.close()

    async def close(self) -> None:
        process = self.process
        if process and process.returncode is None:
            await self.end_input()
            try:
                await asyncio.wait_for(process.wait(), 1)
            except asyncio.TimeoutError:
                # Expiring the grace period requests a kill. Only failed cleanup should lose a result.
                pass
            finally:
                if process.returncode is None:
                    with suppress(ProcessLookupError):
                        process.kill()
                    await asyncio.wait_for(process.wait(), 2)
