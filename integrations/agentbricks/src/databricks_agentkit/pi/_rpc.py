"""One private, supervised Pi JSONL session per invocation."""

from __future__ import annotations

import asyncio
import json
import os
import signal
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from databricks_agentkit import InvocationContext
from databricks_agentkit.runtime.tool_manifest import project_root

_MAX_LINE = 512 * 1024
_MAX_OUTPUT = 64 * 1024


async def _stop(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if process.stdin:
        with suppress(BrokenPipeError, ConnectionResetError):
            process.stdin.write(b'{"type":"clear_queue"}\n{"type":"abort"}\n')
            process.stdin.close()
    try:
        await asyncio.wait_for(process.wait(), 1)
    except asyncio.TimeoutError:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        # Drain stdout too. A full StreamReader can otherwise keep wait() pending after exit.
        await asyncio.wait_for(process.communicate(), 2)


async def _prompt(
    process: asyncio.subprocess.Process,
    prompt: str,
    model: str,
    context: InvocationContext,
    allowed_tools: set[str],
) -> str:
    assert process.stdin and process.stdout
    # The subprocess transport has already attached stdout. Read a correlated state response
    # before submitting anything, then handle events even if they precede the prompt ACK.
    process.stdin.write(b'{"id":"state","type":"get_state"}\n')
    accepted = settled = sent = False
    final = ""
    emitted = 0
    for _ in range(8192):
        line = await process.stdout.readline()
        if not line or not line.endswith(b"\n"):
            raise RuntimeError("Pi stopped before completion.")
        event = json.loads(line)
        kind = event["type"]
        if kind == "response":
            if event.get("success") is not True:
                raise RuntimeError("Pi rejected the command.")
            if not sent and event["id"] == "state" and event["command"] == "get_state":
                selected = event["data"]["model"]
                if selected["provider"] != "databricks" or selected["id"] != model:
                    raise RuntimeError("Pi selected an unexpected model.")
                command = {"type": "prompt", "id": "turn", "message": prompt}
                process.stdin.write(json.dumps(command).encode() + b"\n")
                await process.stdin.drain()
                sent = True
            elif sent and event["id"] == "turn" and event["command"] == "prompt":
                accepted = event["data"]["disposition"] == "started"
                if not accepted:
                    raise RuntimeError("Pi did not start the turn.")
            else:
                raise RuntimeError("Unexpected Pi response.")
        elif kind in ("extension_ui_request", "extension_error", "error"):
            raise RuntimeError("Pi requested unsupported interaction.")
        elif not sent:
            raise RuntimeError("Unexpected Pi startup event.")
        elif kind == "tool_execution_start" and event["toolName"] not in allowed_tools:
            raise RuntimeError("Pi requested an unavailable tool.")
        elif kind == "tool_execution_end" and event["isError"]:
            raise RuntimeError("Managed tool failed.")
        elif kind == "auto_retry_end" and not event["success"]:
            raise RuntimeError("Pi exhausted its retries.")
        elif kind == "message_update":
            update = event["assistantMessageEvent"]
            if update["type"] == "text_delta":
                delta = update["delta"]
                emitted += len(delta)
                if not isinstance(delta, str) or emitted > _MAX_OUTPUT:
                    raise RuntimeError("Pi exceeded the output limit.")
                await context.emit({"type": "delta", "content": delta, "id": context.invocation_id})
        elif kind == "message_end" and event["message"]["role"] == "assistant":
            message = event["message"]
            final = ""
            for part in message["content"]:
                if part["type"] == "toolCall" and part["name"] not in allowed_tools:
                    raise RuntimeError("Pi requested an unavailable tool.")
            if message["stopReason"] == "stop":
                final = "".join(p["text"] for p in message["content"] if p["type"] == "text")
        elif kind == "agent_settled":
            if event["aborted"] is not False or not final or len(final) > _MAX_OUTPUT:
                raise RuntimeError("Pi did not produce a complete answer.")
            settled = True
        if accepted and settled:
            return final
    raise RuntimeError("Pi exceeded the event limit.")


async def run_process(
    prompt: str,
    context: InvocationContext,
    model: str,
    url: str,
    token: str,
    tools: list[dict[str, Any]],
) -> str:
    modules = project_root() / "node_modules"
    pi = modules / "@earendil-works/pi-coding-agent"
    node = modules / "node-linux-x64"
    for package, version in ((pi, "1.10.0"), (node, "24.22.1")):
        if json.loads((package / "package.json").read_bytes())["version"] != version:
            raise RuntimeError("Unexpected Pi runtime version.")
    with TemporaryDirectory() as directory:
        root = Path(directory)
        provider = {
            "baseUrl": url,
            "api": "openai-completions",
            "apiKey": token,
            "models": [{"id": model, "maxTokens": 4096, "contextWindow": 65536}],
        }
        (root / "models.json").write_text(json.dumps({"providers": {"databricks": provider}}))
        (root / "tools.json").write_text(json.dumps(tools))
        flags = ["--no-tools"]
        if tools:
            flags = ["--no-builtin-tools", "-e", str(Path(__file__).with_name("_tools.mjs"))]
        process = await asyncio.create_subprocess_exec(
            node / "bin/node",
            pi / "dist/bundle/cli.js",
            "--mode",
            "rpc",
            "--provider",
            "databricks",
            "--model",
            model,
            "--agent-dir",
            directory,
            "--session-dir",
            str(root / "sessions"),
            "--offline",
            "--no-extensions",
            "--no-mcp",
            "--no-context-files",
            "--no-skills",
            "--no-prompt-templates",
            "--no-themes",
            "--system-prompt",
            "You are a helpful assistant. Use only the provided tools.",
            *flags,
            cwd=directory,
            env={"HOME": directory, "TMPDIR": directory},
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
            limit=_MAX_LINE,
        )
        try:
            return await _prompt(process, prompt, model, context, {tool["name"] for tool in tools})
        finally:
            await _stop(process)
