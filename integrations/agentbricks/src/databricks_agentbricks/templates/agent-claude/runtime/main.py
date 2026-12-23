"""Serve the managed invocation API, with the chat app when installed."""

import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi.staticfiles import StaticFiles

from databricks_agentkit import DurableAgentServer
from databricks_agentkit.runtime.auth import InvocationAuthPolicy
from runtime.adapter import invoke, recover

root = Path(__file__).resolve().parents[1]
if not os.getenv("DATABRICKS_APP_NAME"):
    load_dotenv(root / ".env", override=False)

# Keep the runtime's caller namespace even if someone removes auth from the manifest.
app = DurableAgentServer(auth_policy=InvocationAuthPolicy(user_required=True))
app.invoke(invoke)
app.recover(recover)
if (root / "ui").is_dir():
    app.mount("/", StaticFiles(directory=root / "ui", html=True), name="chat")


def main() -> None:
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
