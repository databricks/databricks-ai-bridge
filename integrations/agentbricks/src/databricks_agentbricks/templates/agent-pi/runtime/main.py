"""Serve Pi through the Agent Bricks invocation API."""

import os
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi.responses import FileResponse

from databricks_agentkit import DurableAgentServer, InvocationContext
from databricks_agentkit.pi import run_pi
from databricks_agentkit.runtime.store import runtime_store_from_environment
from databricks_agentkit.runtime.tool_manifest import project_root, resolve_model_service

root = project_root()
load_dotenv(root / ".env", override=False)
MODEL = resolve_model_service() or "system.ai.claude-sonnet-5-5"

store = runtime_store_from_environment()
app = DurableAgentServer(runtime_store=store)
if not app.auth_policy.user_required:
    raise RuntimeError("Pi requires [auth.user] required = true in agent.toml.")


@app.invoke
async def invoke(value: Any, context: InvocationContext) -> dict:
    return await run_pi(value, context, model=MODEL, runtime_store=store)


@app.recover
async def recover(value: Any, context: InvocationContext) -> dict:
    # Register for stale-work scans so an orphan cannot block the session. Request-user
    # recovery normally fails before this hook because the original credentials are gone.
    raise RuntimeError("Pi cannot replay an interrupted turn.")


if (root / "ui/index.html").is_file():

    @app.get("/")
    async def chat():
        return FileResponse(root / "ui/index.html")


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
