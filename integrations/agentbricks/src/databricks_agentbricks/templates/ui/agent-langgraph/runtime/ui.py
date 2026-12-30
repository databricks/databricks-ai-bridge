"""Browser UI and managed-state demo controls for an Agent Bricks agent project."""

from __future__ import annotations

import asyncio
import json
import os
import re
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from databricks_agentkit import workspace_client
from databricks_agentkit.runtime.model_services import list_ai_gateway_model_services
from databricks_agentkit.runtime.store import runtime_store_is_persistent_environment

_UI_ROOT = Path(__file__).resolve().parent.parent / "ui"
_INSTANCE_ID = uuid.uuid4().hex[:12]  # identifies this process in the UI
_AGENTS_API = "/api/2.0/agents"
# Memory pipelines have no store filter, so the pane pages through the list up to this cap.
_PIPELINE_LIST_PAGES = 10
_PIPELINE_RUNS_SHOWN = 5
_PIPELINES_UNAVAILABLE = "Memory pipelines need a deployed app with sessions and memory bound."
_MESSAGE_ROLES = {
    "ai",
    "assistant",
    "developer",
    "function",
    "human",
    "human_decision",
    "system",
    "tool",
    "user",
}


class MemoryEntryRequest(BaseModel):
    path: str = Field(min_length=1, pattern=r"^/")
    content: str = Field(min_length=1)
    description: str | None = None


class MemorySearchRequest(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=10, ge=1, le=100)
    actor: str | None = None


class SessionItemsRequest(BaseModel):
    items: list[dict[str, Any]] = Field(min_length=1)


_USER_HEADERS = ("x-forwarded-email", "x-forwarded-user")
# Set by `agentbricks dev` (display only; memory stays off locally). Spelled out rather than imported
# from databricks_agentkit so the chat app still loads against an older SDK, which just never sets it.
_DEV_BOUND_MEMORY_STORE_ENV = "AGENTBRICKS_DEV_BOUND_MEMORY_STORE"


def _memory_store() -> str:
    # Same resolution the agent uses (AGENT_MEMORY_STORE env → agent.toml binding), so the demo
    # panels reflect exactly the store the agent reads/writes.
    from databricks_agentkit.runtime.tool_manifest import resolve_memory_store

    return (resolve_memory_store() or "").strip().strip("/")


def _session_store() -> str:
    from databricks_agentkit.runtime.tool_manifest import resolve_session_store

    return (resolve_session_store() or "").strip()


def _request_actor(request: Request) -> str:
    """The actor for a demo request — the signed-in user, so the panels show that user's own data.

    Mirrors how the agent resolves its actor (same forwarded-identity headers), so the memory and
    session views here list exactly what the agent reads/writes for the current user. Falls back to
    ``"agent"`` locally / when unauthenticated.
    """
    for header in _USER_HEADERS:
        if value := request.headers.get(header):
            return value
    return "agent"


def _request_session_id(request: Request) -> str:
    """Read the chat session from the session_id query parameter that demoUrl() sends."""
    session_id = request.query_params.get("session_id")
    if not session_id:
        raise HTTPException(status_code=400, detail="session_id is required")
    return str(session_id)


def _is_deployed() -> bool:
    app_url = os.getenv("DATABRICKS_APP_URL", "")
    is_local = app_url.startswith(("http://localhost", "http://127.0.0.1"))
    return bool(os.getenv("DATABRICKS_APP_NAME")) and not is_local


# Tracing turns on only with both a destination and an experiment, mirroring
# the runtime tracing setup so the UI card matches what the agent actually does.
_TRACING_DESTINATION_VARS = ("MLFLOW_TRACKING_URI", "MLFLOW_TRACING_DESTINATION")


@lru_cache(maxsize=1)
def _workspace_host() -> str:
    """Best-effort workspace host for building MLflow links; never raises.

    Cached because building a WorkspaceClient blocks on auth, and the async config route calls this
    on every page load.
    """
    try:
        host = workspace_client().config.host or ""
    except Exception:  # noqa: BLE001 - host is best-effort; a failure must not break the config route
        host = os.getenv("DATABRICKS_HOST", "")
    return host.rstrip("/")


def _tracing() -> dict:
    """Whether MLflow tracing is configured, plus a best-effort link to its experiment."""
    destination = ""
    for var in _TRACING_DESTINATION_VARS:
        if value := os.getenv(var):
            destination = value
            break
    experiment_id = os.getenv("MLFLOW_EXPERIMENT_ID", "").strip()
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "").strip()
    enabled = bool(destination) and bool(experiment_id or experiment_name)
    url: str | None = None
    if enabled:
        if destination.startswith(("http://", "https://")) and "databricks" not in destination:
            # A local OSS MLflow server: link into its own UI.
            base = destination.rstrip("/")
            url = f"{base}/#/experiments/{experiment_id}" if experiment_id else base
        else:
            host = _workspace_host()
            if host:
                url = (
                    f"{host}/ml/experiments/{experiment_id}"
                    if experiment_id
                    else f"{host}/ml/experiments"
                )
    return {"enabled": enabled, "experiment_id": experiment_id or None, "url": url}


def _default_model() -> str:
    """The agent's configured default endpoint (``agent.agent.MODEL``), imported lazily.

    Imported inside the function, not at module load, so the light UI import path doesn't pull in the
    agent stack (matching ``_checkpoint_history`` below).
    """
    from agent.agent import MODEL

    return MODEL


def _rank_models(default: str, names: list[str]) -> list[str]:
    """Pin the default first, then every remaining gateway model, without duplicates."""
    ordered = [default, *sorted(n for n in names if n != default)]
    seen: set[str] = set()
    return [n for n in ordered if not (n in seen or seen.add(n))]


def _discover_chat_models() -> list[str]:
    """The AI Gateway chat models for the picker: default first, then every listed model.

    Best-effort: if listing fails (missing permission, repeated transient errors), fall back to just
    the default so the picker still works. The default is always present and first.
    """
    default = _default_model()
    try:
        names = list_ai_gateway_model_services(workspace_client())
    except Exception:  # noqa: BLE001 - a broken listing must not break the whole config endpoint
        names = []
    return _rank_models(default, names)


# The framework this overlay's agent.toml declares; load_tools rejects a manifest for another one.
_FRAMEWORK = "langgraph"
# Readable type names for the agent.toml [[tools]] kinds, shown as badges in the Tools pane.
_TOOL_LABELS = {
    "mcp": "MCP service",
    "uc_function": "UC function",
    "genie_one": "Genie One",
    "genie_agent": "Genie Agent",
    "sandbox": "Sandbox",
}
# The `agentbricks tools add` recipes the Tools pane offers to copy (the ones
# `agentbricks tools list` prints), plus the command that discovers more MCP services. `placeholder`
# marks the part of a command the user replaces, so the pane can set it off.
_ADD_COMMANDS = (
    {
        "kind": "mcp",
        "label": "Managed MCP service",
        "command": "agentbricks tools add mcp system.ai.web_search",
    },
    {
        "kind": "uc-function",
        "label": "Unity Catalog function",
        "command": "agentbricks tools add uc-function catalog.schema.function",
        "placeholder": "catalog.schema.function",
    },
    {"kind": "genie-one", "label": "Genie One", "command": "agentbricks tools add genie-one"},
    {
        "kind": "genie-agent",
        "label": "Genie Agent",
        "command": "agentbricks tools add genie-agent SPACE_ID",
        "placeholder": "SPACE_ID",
    },
    {
        "kind": "sandbox",
        "label": "Sandbox",
        "command": "agentbricks tools add sandbox",
    },
    {
        "kind": "discover",
        "label": "Find more MCP services",
        "command": "agentbricks tools list --kind mcp",
    },
)


def _connected_tools() -> list[dict[str, str]]:
    """The managed ``[[tools]]`` bindings in agent.toml, in manifest order.

    Uses the same parser the adapters use, re-reading agent.toml on every call so a binding added or
    removed with ``agentbricks tools add``/``remove`` shows up without restarting the app.
    """
    from databricks_agentkit.runtime.tool_manifest import load_tools

    connected = []
    for tool in load_tools(expected_framework=_FRAMEWORK):
        if tool.kind == "sandbox":
            source = ", ".join(f"{scope.kind}:{scope.value}" for scope in tool.downscope)
            source = source or tool.service or ""
        else:
            source = tool.service or tool.function or tool.space_id or ""
        connected.append(
            {
                "id": tool.id,
                "kind": tool.kind,
                "label": _TOOL_LABELS.get(tool.kind, tool.kind),
                "source": source,
                # Unset auth runs as the app, matching the adapters' `tool.auth or "app"`.
                "auth": tool.auth or "app",
            }
        )
    return connected


def _local_tools() -> list[dict[str, str]]:
    """The Python tools the agent is built with (``agent.tools.all_tools()``), imported lazily."""
    from agent.tools import all_tools

    local = []
    for tool in all_tools():
        lines = (getattr(tool, "description", "") or "").strip().splitlines()
        local.append({"name": tool.name, "description": lines[0].strip() if lines else ""})
    return local


def _tools() -> dict[str, Any]:
    """The Tools pane payload. Each section fails on its own so one bad source can't hide the rest."""
    errors: list[dict[str, str]] = []
    try:
        connected = _connected_tools()
    except Exception as exc:  # noqa: BLE001 - surface a bad agent.toml in the pane, not as a 500
        connected = []
        errors.append({"section": "connected", "message": str(exc)})
    try:
        local = _local_tools()
    except Exception as exc:  # noqa: BLE001 - surface a broken agent.tools import in the pane
        local = []
        errors.append({"section": "local", "message": f"Could not load agent.tools: {exc}"})
    return {
        "connected": connected,
        "local": local,
        "add_commands": [dict(command) for command in _ADD_COMMANDS],
        "errors": errors,
    }


class _ManagedStateClient:
    def __init__(self) -> None:
        self._workspace = workspace_client()

    def _do(
        self,
        method: str,
        path: str,
        *,
        query: dict[str, Any] | None = None,
        body: dict[str, Any] | None = None,
    ) -> dict:
        result = self._workspace.api_client.do(method, path, query=query, body=body)
        if not isinstance(result, dict):
            raise RuntimeError(
                f"Expected an object response from {path}, got {type(result).__name__}"
            )
        return result

    def create_memory_entry(self, actor: str, request: MemoryEntryRequest, session_id: str) -> dict:
        body = {
            "actor_id": actor,
            "path": request.path,
            "content": request.content,
            "session_id": session_id,
        }
        if request.description:
            body["description"] = request.description
        return self._do("POST", f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries", body=body)

    def list_memory_entries(self, actor: str, path_prefix: str | None = None) -> dict:
        query = {"actor_id": actor, "page_size": 100}
        if path_prefix:
            query["path_prefix"] = path_prefix
        return self._do(
            "GET", f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries", query=query
        )

    def search_memory_entries(self, actor: str, request: MemorySearchRequest) -> dict:
        return self._do(
            "POST",
            f"{_AGENTS_API}/memory-stores/{_memory_store()}/entries:search",
            body={
                "actor_id": actor,
                "query": request.query,
                "limit": request.limit,
            },
        )

    def ensure_session(self, actor: str, session_id: str, public_id: str | None = None) -> dict:
        metadata = {"client": "agentbricks-demo-ui"}
        if public_id is not None:
            metadata["public_session_id"] = public_id
        try:
            return self._do(
                "POST",
                f"{_AGENTS_API}/session-stores/{_session_store()}/sessions",
                query={"session_id": session_id},
                body={
                    "actor_id": actor,
                    "metadata": metadata,
                },
            )
        except Exception as exc:
            code = str(getattr(exc, "error_code", "")).upper()
            already_exists = code in {"ALREADY_EXISTS", "RESOURCE_ALREADY_EXISTS"}
            if not already_exists and "already exists" not in str(exc).lower():
                raise
            return self._do(
                "GET",
                f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}",
            )

    def get_session(self, session_id: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}",
        )

    def list_sessions(self, actor: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions",
            query={
                "filter": f"actor_id = {json.dumps(actor)}",
                "order_by": "last_activity_time desc",
                "page_size": 50,
            },
        )

    def append_session_items(self, session_id: str, items: list[dict[str, Any]]) -> dict:
        return self._do(
            "POST",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}/items:append",
            body={"items": [{"data": item} for item in items]},
        )

    def list_session_items(self, session_id: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/session-stores/{_session_store()}/sessions/{session_id}/items",
            query={"order_by": "create_time asc", "page_size": 100},
        )

    def find_memory_pipeline(self) -> dict | None:
        """The pipeline for the bound session store + memory store pair (at most one exists)."""
        token = None
        for _ in range(_PIPELINE_LIST_PAGES):
            query: dict[str, Any] = {"page_size": 100}
            if token:
                query["page_token"] = token
            result = self._do("GET", f"{_AGENTS_API}/memory-pipelines", query=query)
            for pipeline in result.get("memory_pipelines", []):
                if isinstance(pipeline, dict) and _is_bound_pipeline(pipeline):
                    return pipeline
            token = result.get("next_page_token")
            if not token:
                break
        return None

    def list_memory_pipeline_runs(self, pipeline: str) -> dict:
        return self._do(
            "GET",
            f"{_AGENTS_API}/{_pipeline_path(pipeline)}/runs",
            query={"page_size": _PIPELINE_RUNS_SHOWN},
        )

    def run_memory_pipeline(self, pipeline: str) -> dict:
        return self._do("POST", f"{_AGENTS_API}/{_pipeline_path(pipeline)}/run", body={})


def _store_id(name: Any) -> str:
    # Pipelines name their stores as resources ("memory-stores/<id>"); compare the trailing id.
    return str(name or "").strip("/").split("/")[-1]


def _is_bound_pipeline(pipeline: dict[str, Any]) -> bool:
    return _store_id(pipeline.get("memory_store")) == _store_id(_memory_store()) and _store_id(
        pipeline.get("session_store")
    ) == _store_id(_session_store())


def _pipeline_path(name: str) -> str:
    if not re.fullmatch(r"memory-pipelines/[^/]+", name):
        raise ValueError(f"Invalid memory pipeline name: {name!r}")
    return name


def _recent_runs(result: dict[str, Any]) -> list[dict[str, Any]]:
    runs = [run for run in result.get("pipeline_runs", []) if isinstance(run, dict)]
    runs.sort(key=lambda run: str(run.get("create_time") or ""), reverse=True)
    return runs[:_PIPELINE_RUNS_SHOWN]


@lru_cache(maxsize=1)
def _state_client() -> _ManagedStateClient:
    return _ManagedStateClient()


def _api_error(exc: Exception) -> HTTPException:
    code = getattr(exc, "error_code", None)
    detail = f"{code}: {exc}" if code else str(exc)
    return HTTPException(status_code=502, detail=detail)


async def _managed_call(operation, *args):
    try:
        return await asyncio.to_thread(operation, *args)
    except HTTPException:
        raise
    except Exception as exc:
        raise _api_error(exc) from exc


def _require_memory() -> None:
    if not _memory_store():
        raise HTTPException(
            status_code=503,
            detail="No memory store configured. Run `agentbricks memory bind <store>`.",
        )


def _require_session() -> None:
    if not _session_store():
        raise HTTPException(
            status_code=503,
            detail="No session store configured. Run `agentbricks sessions bind <store>`.",
        )


def _require_pipeline_stores() -> None:
    # A pipeline reads one session store and writes one memory store, so it needs both bound.
    if not (_memory_store() and _session_store()):
        raise HTTPException(status_code=503, detail=_PIPELINES_UNAVAILABLE)


async def _run_memory_pipeline(pipeline: str) -> dict | JSONResponse:
    try:
        return await asyncio.to_thread(_state_client().run_memory_pipeline, pipeline)
    except Exception as exc:
        if str(getattr(exc, "error_code", "")).upper() != "ABORTED":
            raise _api_error(exc) from exc
        # One run at a time: ABORTED names the run already in progress.
        active = re.search(r"memory-pipelines/[^/\s]+/runs/[0-9]+", str(exc))
        return JSONResponse(
            status_code=409,
            content={
                "detail": "A run is already in progress.",
                "active_run": active.group(0) if active else None,
            },
        )


async def _checkpoint_history(session_id: str, actor: str) -> dict[str, Any]:
    from databricks_agentkit.langgraph import read_history

    return await read_history(session_id, actor)


def _chat_sessions(result: dict[str, Any]) -> list[dict[str, Any]]:
    sessions = []
    for session in result.get("sessions", []):
        if not isinstance(session, dict):
            continue
        metadata = session.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        if metadata.get("public_session_id"):
            continue
        sessions.append(session)
    return sessions


def _chat_session_items(result: dict[str, Any]) -> dict[str, Any]:
    items = []
    for item in result.get("session_items", []):
        if not isinstance(item, dict):
            continue
        data = item.get("data")
        if not isinstance(data, dict) or data.get("event_type") or "content" not in data:
            continue
        role = str(data.get("role") or data.get("type") or "").lower()
        if role in _MESSAGE_ROLES:
            items.append(item)
    return {**result, "session_items": items}


def _public_session(session: dict, scope, public_id: str) -> dict:
    if session.get("actor_id") != scope.caller_id or session.get("session_id") != scope.session_id(
        public_id
    ):
        raise HTTPException(403, "Session belongs to another actor.")
    return {
        "session_id": public_id,
        "actor_id": "me",
        "create_time": session.get("create_time"),
        "last_activity_time": session.get("last_activity_time"),
    }


def _caller_memories(result: dict) -> dict:
    entries = [
        {k: v for k, v in entry.items() if k not in ("actor_id", "session_id")}
        for entry in result.get("managed_memory_entries", [])
    ]
    return {"managed_memory_entries": entries}


def install_ui(app: FastAPI) -> None:
    """Mount the Agent Bricks UI and its runtime control endpoints."""
    app.mount("/ui-assets", StaticFiles(directory=_UI_ROOT), name="agentbricks-demo-ui-assets")

    # Older SDKs have no caller policy. Opting in checks SDK support at startup.
    resolve_scope = getattr(app, "caller_scope", None)

    def caller_scope(request: Request):
        return resolve_scope(request) if resolve_scope else None

    @app.middleware("http")
    async def disable_ui_caching(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/ui-assets/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(_UI_ROOT / "index.html")

    @app.get("/api/ui/config", include_in_schema=False)
    async def ui_config(request: Request) -> dict:
        scope = caller_scope(request)
        actor = "me" if scope else _request_actor(request)
        memory_store = _memory_store()
        session_store = _session_store()
        default_model = _default_model()
        runtime_store_persistent = runtime_store_is_persistent_environment()
        runtime_store_mode = (
            "Runtime Store" if runtime_store_persistent else "In-process Runtime Store"
        )
        return {
            "session_id": _request_session_id(request),
            **({"caller_scoped": True} if scope else {}),
            "instance_id": _INSTANCE_ID,
            # None when there is no signed-in identity; the page then shows a generic label.
            "viewer": actor if actor != "agent" else None,
            "deployed": _is_deployed(),
            # The Databricks profile the agent signs in with locally (same setting it reads).
            "profile": os.getenv("DATABRICKS_CONFIG_PROFILE") or None,
            "models": {"default": default_model, "available": [default_model]},
            "streaming": {
                "enabled": True,
                "transport": "Server-sent events",
                "persistent": runtime_store_persistent,
                "mode": runtime_store_mode,
            },
            "background": {
                "enabled": True,
                "persistent": runtime_store_persistent,
                "mode": runtime_store_mode,
            },
            "session": {
                "durable": bool(session_store),
                "managed": bool(session_store),
                "history": True,
                "mode": "Managed Session Store" if session_store else "In-process checkpointer",
                "store": session_store or None,
                "actor": actor,
            },
            "memory": {
                "enabled": bool(memory_store),
                "store": f"memory-stores/{memory_store}" if memory_store else None,
                "actor": actor,
                # Memory is off under `agentbricks dev`, so pipelines need a deployed app.
                "pipelines": not scope and _is_deployed() and bool(memory_store and session_store),
                # Under `agentbricks dev`, the store bound in agent.toml that connects on deploy.
                "bound_store": os.getenv(_DEV_BOUND_MEMORY_STORE_ENV) or None,
            },
            "tracing": _tracing(),
        }

    @app.get("/api/demo/models", include_in_schema=False)
    async def demo_models() -> dict:
        # Model discovery can take several seconds in a large workspace. Keep it separate from the
        # runtime config so the rest of the UI becomes interactive immediately.
        available_models = await asyncio.to_thread(_discover_chat_models)
        return {"default": _default_model(), "available": available_models}

    @app.get("/api/demo/tools", include_in_schema=False)
    async def demo_tools() -> dict:
        return await asyncio.to_thread(_tools)

    @app.post("/api/demo/memory/entries", include_in_schema=False)
    async def create_memory_entry(request: Request, payload: MemoryEntryRequest) -> dict:
        scope = caller_scope(request)
        _require_memory()
        public_id = _request_session_id(request)
        entry = await _managed_call(
            _state_client().create_memory_entry,
            scope.caller_id if scope else _request_actor(request),
            payload,
            scope.session_id(public_id) if scope else public_id,
        )
        return {**entry, "actor_id": "me", "session_id": public_id} if scope else entry

    @app.get("/api/demo/memory/entries", include_in_schema=False)
    async def list_memory_entries(
        request: Request,
        path_prefix: str | None = Query(default=None),
        actor: str | None = Query(default=None),
    ) -> dict:
        scope = caller_scope(request)
        _require_memory()
        owner = scope.caller_id if scope else actor or _request_actor(request)
        result = await _managed_call(_state_client().list_memory_entries, owner, path_prefix)
        return _caller_memories(result) if scope else result

    @app.post("/api/demo/memory/search", include_in_schema=False)
    async def search_memory_entries(request: Request, payload: MemorySearchRequest) -> dict:
        scope = caller_scope(request)
        _require_memory()
        owner = scope.caller_id if scope else payload.actor or _request_actor(request)
        result = await _managed_call(_state_client().search_memory_entries, owner, payload)
        return _caller_memories(result) if scope else result

    @app.get("/api/demo/memory/pipeline", include_in_schema=False)
    async def get_memory_pipeline(request: Request) -> dict:
        if caller_scope(request):
            raise HTTPException(403, "Memory pipelines operate on the entire store.")
        _require_pipeline_stores()
        pipeline = await _managed_call(_state_client().find_memory_pipeline)
        if pipeline is None:
            return {"pipeline": None, "runs": []}
        runs = await _managed_call(_state_client().list_memory_pipeline_runs, pipeline["name"])
        return {"pipeline": pipeline, "runs": _recent_runs(runs)}

    @app.post("/api/demo/memory/pipeline/run", include_in_schema=False, response_model=None)
    async def run_memory_pipeline(request: Request) -> dict | JSONResponse:
        if caller_scope(request):
            raise HTTPException(403, "Memory pipelines operate on the entire store.")
        _require_pipeline_stores()
        pipeline = await _managed_call(_state_client().find_memory_pipeline)
        if pipeline is None:
            raise HTTPException(status_code=404, detail="No pipeline for this store pair.")
        return await _run_memory_pipeline(pipeline["name"])

    @app.post("/api/demo/sessions", include_in_schema=False)
    async def ensure_session(request: Request) -> dict:
        scope = caller_scope(request)
        _require_session()
        session_id = _request_session_id(request)
        if scope:
            session = await _managed_call(
                _state_client().ensure_session,
                scope.caller_id,
                scope.session_id(session_id),
                session_id,
            )
            return _public_session(session, scope, session_id)
        return await _managed_call(
            _state_client().ensure_session, _request_actor(request), session_id
        )

    @app.get("/api/demo/sessions", include_in_schema=False)
    async def list_sessions(request: Request) -> dict:
        scope = caller_scope(request)
        session_id = _request_session_id(request)
        actor = scope.caller_id if scope else _request_actor(request)
        if not _session_store():
            return {
                "sessions": [
                    {
                        "session_id": session_id,
                        "actor_id": "me" if scope else actor,
                        "metadata": {"client": "agentbricks-demo-ui-local"},
                    }
                ],
                "current_session_id": session_id,
                "managed": False,
            }
        result = await _managed_call(_state_client().list_sessions, actor)
        if scope:
            sessions = []
            for row in result.get("sessions", []):
                metadata = row.get("metadata") if isinstance(row, dict) else None
                if not isinstance(metadata, dict):
                    continue
                public_id = metadata.get("public_session_id")
                if (
                    isinstance(public_id, str)
                    and public_id
                    and row.get("actor_id") == scope.caller_id
                    and row.get("session_id") == scope.session_id(public_id)
                ):
                    sessions.append(_public_session(row, scope, public_id))
            return {"sessions": sessions, "current_session_id": session_id, "managed": True}
        return {
            **result,
            "sessions": _chat_sessions(result),
            "current_session_id": session_id,
            "managed": True,
        }

    @app.post("/api/demo/sessions/{session_id}/open", include_in_schema=False)
    async def open_session(request: Request, session_id: str) -> JSONResponse:
        scope = caller_scope(request)
        _require_session()
        key = scope.session_id(session_id) if scope else session_id
        session = await _managed_call(_state_client().get_session, key)
        if scope:
            _public_session(session, scope, session_id)
        elif session.get("actor_id") != _request_actor(request):
            raise HTTPException(status_code=403, detail="Session belongs to another actor.")
        return JSONResponse(
            {
                "session_id": session_id,
                "previous_session_id": _request_session_id(request),
                "managed": True,
            }
        )

    @app.get("/api/demo/session", include_in_schema=False)
    async def get_session(request: Request) -> dict:
        scope = caller_scope(request)
        _require_session()
        public_id = _request_session_id(request)
        key = scope.session_id(public_id) if scope else public_id
        session = await _managed_call(_state_client().get_session, key)
        return _public_session(session, scope, public_id) if scope else session

    @app.post("/api/demo/session/items", include_in_schema=False)
    async def append_session_items(request: Request, payload: SessionItemsRequest) -> dict:
        scope = caller_scope(request)
        _require_session()
        public_id = _request_session_id(request)
        key = scope.session_id(public_id) if scope else public_id
        result = await _managed_call(_state_client().append_session_items, key, payload.items)
        return {"session_items": result.get("session_items", [])} if scope else result

    @app.get("/api/demo/session/items", include_in_schema=False)
    async def list_session_items(request: Request) -> dict:
        scope = caller_scope(request)
        session_id = _request_session_id(request)
        if scope:
            result = await _checkpoint_history(scope.session_id(session_id), scope.caller_id)
            return {**result, "session_id": session_id}
        actor = _request_actor(request)
        if not app.auth_policy.requires_user:
            return await _checkpoint_history(session_id, actor)

        from databricks_agentkit.runtime.auth import RequestAuthContext

        auth = RequestAuthContext.from_headers(request.headers)
        try:
            result = await _checkpoint_history(
                auth.namespace("session", session_id), auth.namespace("actor", actor)
            )
            return {**result, "session_id": session_id}
        finally:
            auth.close()
