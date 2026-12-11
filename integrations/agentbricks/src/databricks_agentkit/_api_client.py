"""Private transport for the managed agent store APIs.

The public SDK is the resource-oriented :class:`databricks_agentkit.AgentKitClient`.
This module temporarily owns the one-method-per-endpoint transport used by that
wrapper and the CLI. It can be replaced by the generated ``WorkspaceClient.mason``
service without changing the public resource surface.
"""

from __future__ import annotations

import configparser
import os
import pathlib
import re
import time
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import quote

import requests
from databricks.sdk.errors import DatabricksError
from databricks.sdk.errors.platform import (
    Cancelled,
    DeadlineExceeded,
    InternalError,
    TemporarilyUnavailable,
)

from databricks_agentbricks.errors import TRANSIENT_ERROR_CODES, AgentCliError, wrap_api_error
from databricks_agentkit import models
from databricks_agentkit._pagination import validate_page_size
from databricks_agentkit._permissions import (
    MAX_PERMISSION_PAGE_SIZE,
    principal_body,
    validate_permission,
)
from databricks_agentkit.runtime import model_services, prompt_registry
from databricks_agentkit.runtime.workspace import (
    PostMayHaveAppliedError,
    _never_sent,
    post_once,
)

if TYPE_CHECKING:
    from databricks.sdk import WorkspaceClient

_BASE = "/api/2.0/agents"
_MCP_SERVICES_PATH = "/api/2.1/unity-catalog/mcp-services"
_MODEL_SERVICES_PATH = "/api/2.1/unity-catalog/model-services"

# Transient backend failures (e.g. a CANCELLED RPC) usually clear on a retry, so retry safe
# requests once before surfacing them. Mutating requests must opt in explicitly: their first
# attempt may have committed even when its response was lost.
_MAX_ATTEMPTS = 2
_RETRY_BASE_DELAY_S = 0.2

# Bound the SDK's own retry budget (default 300s). The SDK retries every HTTP 429/503 as platform
# throttling, so an interactive command otherwise hangs up to 5 minutes on a sustained 429 before
# surfacing anything; cap it so throttling fails fast with a clear error.
_CLI_RETRY_TIMEOUT_S = 60


def _query(**kwargs: Any) -> dict[str, Any]:
    """Build a query dict, dropping None and empty values."""
    return {k: v for k, v in kwargs.items() if v is not None and v != ""}


def _body(**kwargs: Any) -> dict[str, Any]:
    """Build a request body while retaining meaningful empty values."""
    return {k: v for k, v in kwargs.items() if v is not None}


def _as(cls: type, resp: Any) -> Any:
    """Wrap a JSON response in a typed model, passing non-dicts through unchanged."""
    return cls(resp) if isinstance(resp, dict) else resp


def memory_store_path(name: str) -> str:
    """Normalize a store id or name into the `memory-stores/{id}` resource segment.

    Validate locally so malformed resource names do not produce misleading endpoint errors.
    """
    raw = (name or "").strip()
    if raw.startswith("memory-stores/"):
        raw = raw[len("memory-stores/") :]
    raw = raw.strip().strip("/")
    if not raw:
        raise AgentCliError("A memory store id or resource name is required.")
    if "/" in raw:
        raise AgentCliError(f"Invalid memory store id or resource name: {name!r}")
    return f"memory-stores/{raw}"


def session_store_path(name: str) -> str:
    """Normalize a session store name into the `session-stores/{name}` resource segment."""
    raw = (name or "").strip()
    if raw.startswith("session-stores/"):
        raw = raw[len("session-stores/") :]
    raw = raw.strip().strip("/")
    if not raw:
        raise AgentCliError("A session store name is required.")
    return f"session-stores/{raw}"


def memory_pipeline_path(name: str) -> str:
    """Normalize a pipeline id or resource name into ``memory-pipelines/{id}``."""
    raw = (name or "").strip()
    if raw.startswith("memory-pipelines/"):
        raw = raw[len("memory-pipelines/") :]
    raw = raw.strip().strip("/")
    if not raw:
        raise AgentCliError("A memory pipeline id or resource name is required.")
    if "/" in raw:
        raise AgentCliError(f"Invalid memory pipeline id or resource name: {name!r}")
    return f"memory-pipelines/{raw}"


# CLI trigger names → API `DreamerPolicy.Trigger` values.
MEMORY_PIPELINE_TRIGGERS = {
    "manual": "MANUAL_ONLY",
    "scheduled": "SCHEDULED",
    "always-on": "ALWAYS_ON",
}


def memory_entry_path(store: str, entry: str) -> str:
    entry = (entry or "").strip().strip("/")
    if entry.startswith("memory-stores/"):
        return entry
    if not entry:
        raise AgentCliError("A memory entry id or resource name is required.")
    return f"{memory_store_path(store)}/entries/{entry}"


# Server errors after which a sent request may still have committed. A 4xx is a definite answer.
_MAY_HAVE_APPLIED_ERRORS = (Cancelled, DeadlineExceeded, InternalError, TemporarilyUnavailable)
_MAY_HAVE_APPLIED_ERROR_CODES = TRANSIENT_ERROR_CODES - {"ABORTED"}


def _may_have_applied(exc: Exception) -> bool:
    """Whether a failed session-item POST may have reached the server and committed there."""
    if isinstance(exc, PostMayHaveAppliedError):
        return True
    # post_once retries a request that was never sent (and a 429) until its budget runs out, then
    # raises a plain TimeoutError: nothing was applied.
    if isinstance(exc, TimeoutError):
        return False
    # post_once re-raises a sent failure the SDK would not retry for a POST (on SDK 0.172+ a read
    # timeout, or a 503 without Retry-After) as is.
    if isinstance(exc, requests.RequestException):
        return not _never_sent(exc)
    if isinstance(exc, DatabricksError):
        return (
            isinstance(exc, _MAY_HAVE_APPLIED_ERRORS)
            or exc.error_code in _MAY_HAVE_APPLIED_ERROR_CODES
        )
    return False


def _session_item_post_error(exc: Exception, store: str, session_id: str) -> AgentCliError:
    error = wrap_api_error(exc)
    if not _may_have_applied(exc):
        return error
    # Re-running an append or pop that already landed adds or removes a second item.
    return AgentCliError(
        f"{error.message.rstrip('.')}. The request may have been applied, so it was not resent.",
        error_code=error.error_code,
        hint=(
            "Check the session's items (`agentbricks sessions items list --store "
            f"{store} --session-id {session_id}`) before re-running the command."
        ),
    )


def _memory_change_id(value: str, label: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,255}", value):
        raise AgentCliError(f"{label} must contain 1-255 letters, digits, hyphens, or underscores.")
    return value


def _memory_changes_path(store: str) -> str:
    name = memory_store_path(store)
    _memory_change_id(name.split("/", 1)[1], "Store id")
    return f"{_BASE}/{name}/changes"


def _memory_change_filter_path(path: Optional[str]) -> Optional[str]:
    if path and (
        not path.startswith("/")
        or "\x00" in path
        or "//" in path
        or any(part in {".", ".."} for part in path.split("/"))
    ):
        raise AgentCliError(
            "Path must be absolute, like /preferences/tools.md, "
            "without repeated slashes or . / .. segments."
        )
    return path


def _profile_host(profile: str) -> Optional[str]:
    config_path = pathlib.Path(
        os.getenv("DATABRICKS_CONFIG_FILE", pathlib.Path.home() / ".databrickscfg")
    )
    parser = configparser.ConfigParser()
    try:
        parser.read(config_path)
    except (OSError, configparser.Error):
        return None
    return parser.get(profile, "host", fallback=None)


def _bound_retry_timeout(client: WorkspaceClient) -> WorkspaceClient:
    # Shorten the SDK's default 300s retry budget so 429/503 throttling fails in ~1 min, not ~5.
    try:
        client.api_client._api_client._retry_timeout_seconds = _CLI_RETRY_TIMEOUT_S
    except AttributeError:
        pass
    return client


def _workspace_client(profile: Optional[str]) -> WorkspaceClient:
    # Imported here (not at module top) so the ~0.7s databricks.sdk import is paid only when a
    # command actually builds a client, not on every CLI invocation.
    from databricks.sdk import WorkspaceClient

    client = _bound_retry_timeout(WorkspaceClient(profile=profile))
    if not profile or not client.config.workspace_id:
        return client

    configured_host = _profile_host(profile)
    resolved_host = client.config.host
    if not configured_host or configured_host.rstrip("/") == (resolved_host or "").rstrip("/"):
        return client

    workspace_id = str(client.config.workspace_id)
    return _bound_retry_timeout(
        WorkspaceClient(
            profile=profile,
            host=configured_host,
            custom_headers={"X-Databricks-Org-Id": workspace_id},
        )
    )


class _AgentBricksApiClient:
    """Private transport for the 2.0 agents API until the generated SDK is available."""

    def __init__(
        self,
        profile: Optional[str] = None,
        *,
        workspace_client: Optional[WorkspaceClient] = None,
    ) -> None:
        if profile is not None and workspace_client is not None:
            raise ValueError("profile and workspace_client are mutually exclusive")
        try:
            self._w = workspace_client or _workspace_client(profile)
        except Exception as exc:  # noqa: BLE001 - surfaced as a clean CLI error
            raise AgentCliError(
                f"Could not initialize Databricks auth: {exc}",
                hint="Select an existing profile with `agentbricks --profile <name> <command>` "
                "or authenticate and save it with `agentbricks login --profile <name>`.",
            ) from exc

    @property
    def host(self) -> str:
        return self._w.config.host or "unknown"

    @property
    def workspace_client(self) -> WorkspaceClient:
        """The SDK client used for workspace-native services."""
        return self._w

    @property
    def current_user(self) -> str:
        """The authenticated user's name (used to derive the app source workspace path)."""
        return str(self._w.current_user.me().user_name or "unknown")

    def ensure_workspace_dir(self, path: str) -> None:
        """Create a workspace directory (and parents), idempotently.

        MLflow's create_experiment won't create the intermediate folder for a nested experiment
        path, so callers make the parent dir first.
        """
        self._w.workspace.mkdirs(path)

    def create_runtime_store(
        self,
        runtime_store_id: str,
        app_service_principal_id: str,
        *,
        app_name: str,
        retry_transient: bool = False,
    ) -> models.RuntimeStore:
        """Create the deployment's Runtime Store through Conversation Store."""
        return _as(
            models.RuntimeStore,
            self._do(
                "POST",
                f"{_BASE}/runtime-stores",
                query={"runtime_store_id": runtime_store_id},
                body={
                    "owner": {
                        "app": {
                            "name": app_name,
                            "service_principal_id": app_service_principal_id,
                        }
                    }
                },
                safe_to_retry=retry_transient,
            ),
        )

    def get_runtime_store(self, runtime_store_id: str) -> models.RuntimeStore:
        """Resolve the service-managed backend and app owner before reusing a store."""
        return _as(
            models.RuntimeStore,
            self._do("GET", f"{_BASE}/runtime-stores/{quote(runtime_store_id, safe='')}"),
        )

    def delete_runtime_store(self, runtime_store_id: str) -> dict:
        """Delete a deployment's Runtime Store and its dedicated database."""
        return self._do(
            "DELETE",
            f"{_BASE}/runtime-stores/{quote(runtime_store_id, safe='')}",
            safe_to_retry=True,
        )

    def _do(
        self,
        method: str,
        path: str,
        *,
        query: Optional[dict] = None,
        body: Optional[dict] = None,
        safe_to_retry: bool = False,
    ) -> Any:
        retry_allowed = method == "GET" or safe_to_retry
        delay = _RETRY_BASE_DELAY_S
        for attempt in range(1, _MAX_ATTEMPTS + 1):
            try:
                return self._w.api_client.do(method, path, query=query, body=body)
            except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError
                retryable = (
                    retry_allowed and getattr(exc, "error_code", None) in TRANSIENT_ERROR_CODES
                )
                if not retryable or attempt == _MAX_ATTEMPTS:
                    raise wrap_api_error(exc) from exc
                time.sleep(delay)
                delay *= 2

    # --- Unity Catalog MCP Services -----------------------------------------

    def get_mcp_service(self, service: str) -> dict:
        """Look up a managed MCP service visible to the authenticated user."""
        return self._do("GET", f"{_MCP_SERVICES_PATH}/{quote(service, safe='')}")

    def list_mcp_services(
        self, schema: str = "system.ai", page_token: Optional[str] = None
    ) -> dict:
        """List MCP Services visible to the user in a Unity Catalog schema."""
        return self._do(
            "GET",
            _MCP_SERVICES_PATH,
            query=_query(parent=f"schemas/{schema}", page_token=page_token),
        )

    # --- Unity Catalog AI Gateway model services -----------------------------

    def get_model_service(self, name: str) -> dict:
        """Look up a model service by its three-part name (``catalog.schema.name``)."""
        return self._do("GET", model_services.service_path(name))

    def create_model_service(self, name: str, model: str, *, comment: str | None = None) -> dict:
        """Create a model service routed 100% to ``model``, creating its parent schema if missing."""
        try:
            model_services.ensure_schema(self._w, name)
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError
            raise wrap_api_error(exc) from exc
        query, body = model_services.create_request(
            name, model_services.foundation_model(self._w, model), comment
        )
        return self._do("POST", _MODEL_SERVICES_PATH, query=query, body=body)

    def set_model_service_model(self, name: str, model: str) -> dict:
        """Repoint a model service's (single) destination to ``model`` (a ``system.ai.*`` name)."""
        query, body = model_services.set_model_request(
            model_services.foundation_model(self._w, model)
        )
        return self._do(
            "PATCH", model_services.service_path(name), query=query, body=body, safe_to_retry=True
        )

    def grant_model_service_execute(self, name: str, principal: str) -> None:
        """Grant ``principal`` EXECUTE on a model service, plus best-effort USE CATALOG / SCHEMA.

        The parent grants are best-effort (see ``model_services.grant_requests``); EXECUTE raises.
        """
        for path, body, required in model_services.grant_requests(name, principal):
            try:
                self._do("PATCH", path, body=body, safe_to_retry=True)
            except AgentCliError:
                if required:
                    raise

    def grant_prompt_access(self, schema: str, principal: str) -> None:
        """Let ``principal`` load Prompt Registry prompts in ``catalog.schema``.

        Grants the schema privileges the Prompt Registry requires (see ``prompt_registry``), plus
        best-effort USE CATALOG.
        """
        for path, body, required in prompt_registry.grant_requests(schema, principal):
            try:
                self._do("PATCH", path, body=body, safe_to_retry=True)
            except AgentCliError:
                if required:
                    raise

    def can_execute_model(self, model: str) -> Optional[bool]:
        """Whether the caller can execute ``model``'s registered model (None if unknown)."""
        return model_services.can_execute(self._w, model, self.current_user)

    def list_chat_model_services(self) -> list[str]:
        """The chat-capable ``system.ai.*`` model services in this workspace, sorted."""
        return model_services.list_ai_gateway_model_services(self._w)

    # --- workspace files + one-time job runs (used by `agentbricks experimental models upgrade`) --------

    def upload_workspace_file(self, path: str, content: str) -> None:
        """Write a workspace file at ``path`` (overwriting), creating its parent folder."""
        import io  # noqa: PLC0415

        from databricks.sdk.service.workspace import ImportFormat  # noqa: PLC0415

        try:
            self._w.workspace.mkdirs(path.rsplit("/", 1)[0])
            self._w.workspace.upload(
                path, io.BytesIO(content.encode("utf-8")), format=ImportFormat.AUTO, overwrite=True
            )
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError
            raise wrap_api_error(exc) from exc

    def submit_serverless_python_run(
        self,
        *,
        run_name: str,
        python_file: str,
        parameters: list[str],
        dependencies: list[str],
        environment_version: str,
        timeout_seconds: int,
    ) -> int:
        """Submit a one-time serverless run of a workspace Python file; returns the run id.

        ``dependencies`` take any requirements.txt form, including workspace paths to Python
        projects (a directory with a pyproject.toml).
        """
        from databricks.sdk.service import compute, jobs  # noqa: PLC0415

        try:
            waiter = self._w.jobs.submit(
                run_name=run_name,
                tasks=[
                    jobs.SubmitTask(
                        task_key="model_upgrade",
                        spark_python_task=jobs.SparkPythonTask(
                            python_file=python_file,
                            parameters=parameters,
                            source=jobs.Source.WORKSPACE,
                        ),
                        environment_key="default",
                    )
                ],
                environments=[
                    jobs.JobEnvironment(
                        environment_key="default",
                        spec=compute.Environment(
                            environment_version=environment_version, dependencies=dependencies
                        ),
                    )
                ],
                timeout_seconds=timeout_seconds,
            )
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError
            raise wrap_api_error(exc) from exc
        return int(waiter.run_id)

    def get_run(self, run_id: int) -> Any:
        """A job run (state, run_page_url, tasks)."""
        try:
            return self._w.jobs.get_run(run_id)
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError
            raise wrap_api_error(exc) from exc

    # --- memory stores -------------------------------------------------------

    def create_memory_store(
        self,
        display_name: str,
        description: Optional[str] = None,
        *,
        retry_transient: bool = False,
    ) -> models.MemoryStore:
        body = _body(display_name=display_name, description=description)
        return _as(
            models.MemoryStore,
            self._do(
                "POST",
                f"{_BASE}/memory-stores",
                query={"managed_memory_store_id": display_name},
                body=body,
                safe_to_retry=retry_transient,
            ),
        )

    def get_memory_store(self, name: str) -> models.MemoryStore:
        return _as(models.MemoryStore, self._do("GET", f"{_BASE}/{memory_store_path(name)}"))

    def list_memory_stores(
        self, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> models.MemoryStoreList:
        return _as(
            models.MemoryStoreList,
            self._do(
                "GET",
                f"{_BASE}/memory-stores",
                query=_query(page_size=page_size, page_token=page_token),
            ),
        )

    def update_memory_store(
        self, name: str, display_name: Optional[str] = None, description: Optional[str] = None
    ) -> models.MemoryStore:
        body = _body(display_name=display_name, description=description)
        if not body:
            raise AgentCliError("No fields to update. Provide a display name and/or description.")
        mask = ",".join(body.keys())
        return _as(
            models.MemoryStore,
            self._do(
                "PATCH",
                f"{_BASE}/{memory_store_path(name)}",
                query=_query(update_mask=mask),
                body=body,
            ),
        )

    def delete_memory_store(self, name: str) -> dict:
        return self._do("DELETE", f"{_BASE}/{memory_store_path(name)}")

    # --- memory changes ------------------------------------------------------

    def list_memory_changes(
        self,
        store: str,
        *,
        actor_id: Optional[str] = None,
        source_type: Optional[str] = None,
        path_prefix: Optional[str] = None,
        memory_entry_id: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
    ) -> dict:
        """Read one page of change headers without entry contents."""
        validate_page_size(page_size)
        if memory_entry_id:
            _memory_change_id(memory_entry_id, "Memory entry id")
        return self._do(
            "GET",
            _memory_changes_path(store),
            query=_query(
                actor_id=actor_id,
                source_type=source_type,
                path_prefix=_memory_change_filter_path(path_prefix),
                memory_entry_id=memory_entry_id,
                page_size=page_size,
                page_token=page_token,
            ),
        )

    def get_memory_change(self, store: str, change_id: str) -> dict:
        """Read one change with the entry versions it wrote and their predecessor links."""
        resource = _memory_changes_path(store) + "/" + _memory_change_id(change_id, "Change id")
        return self._do("GET", resource)

    # --- memory entries ------------------------------------------------------

    def create_memory_entry(
        self,
        store: str,
        actor_id: str,
        path: str,
        content: Optional[str] = None,
        description: Optional[str] = None,
        session_id: Optional[str] = None,
        source_type: Optional[str] = None,
    ) -> models.MemoryEntry:
        body = _body(
            actor_id=actor_id,
            path=path,
            content=content,
            description=description,
            session_id=session_id,
            source_type=source_type,
        )
        return _as(
            models.MemoryEntry,
            self._do("POST", f"{_BASE}/{memory_store_path(store)}/entries", body=body),
        )

    def get_memory_entry(
        self, store: str, entry: str, read_mask: Optional[str] = None
    ) -> models.MemoryEntry:
        return _as(
            models.MemoryEntry,
            self._do(
                "GET",
                f"{_BASE}/{memory_entry_path(store, entry)}",
                query=_query(read_mask=read_mask),
            ),
        )

    def list_memory_entries(
        self,
        store: str,
        actor_id: str,
        path_prefix: Optional[str] = None,
        session_id: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
        read_mask: Optional[str] = None,
        path: Optional[str] = None,
    ) -> models.MemoryEntryList:
        return _as(
            models.MemoryEntryList,
            self._do(
                "GET",
                f"{_BASE}/{memory_store_path(store)}/entries",
                query=_query(
                    actor_id=actor_id,
                    path_prefix=path_prefix,
                    session_id=session_id,
                    page_size=page_size,
                    page_token=page_token,
                    read_mask=read_mask,
                    path=path,
                ),
            ),
        )

    def search_memory_entries(
        self,
        store: str,
        actor_id: str,
        query: str,
        limit: Optional[int] = None,
        page_size: Optional[int] = None,
        path_prefix: Optional[str] = None,
        session_id: Optional[str] = None,
        read_mask: Optional[str] = None,
    ) -> models.MemorySearchResult:
        body = _body(
            actor_id=actor_id,
            query=query,
            limit=limit,
            page_size=page_size,
            path_prefix=path_prefix,
            session_id=session_id,
            read_mask=read_mask,
        )
        return _as(
            models.MemorySearchResult,
            self._do(
                "POST",
                f"{_BASE}/{memory_store_path(store)}/entries:search",
                body=body,
                safe_to_retry=True,
            ),
        )

    def update_memory_entry(
        self,
        store: str,
        entry: str,
        content: Optional[str] = None,
        description: Optional[str] = None,
    ) -> models.MemoryEntry:
        body = _body(content=content, description=description)
        if not body:
            raise AgentCliError("No fields to update. Provide content and/or a description.")
        mask = ",".join(body.keys())
        return _as(
            models.MemoryEntry,
            self._do(
                "PATCH",
                f"{_BASE}/{memory_entry_path(store, entry)}",
                query=_query(update_mask=mask),
                body=body,
            ),
        )

    def delete_memory_entry(self, store: str, entry: str) -> dict:
        return self._do("DELETE", f"{_BASE}/{memory_entry_path(store, entry)}")

    # --- session stores ------------------------------------------------------

    def create_session_store(
        self,
        name: str,
        description: Optional[str] = None,
        metadata: Optional[dict] = None,
        *,
        retry_transient: bool = False,
    ) -> models.SessionStore:
        body = _body(description=description, metadata=metadata)
        return _as(
            models.SessionStore,
            self._do(
                "POST",
                f"{_BASE}/session-stores",
                query={"session_store_name": name, "session_store_id": name},
                body=body,
                safe_to_retry=retry_transient,
            ),
        )

    def get_session_store(self, name: str) -> models.SessionStore:
        return _as(models.SessionStore, self._do("GET", f"{_BASE}/{session_store_path(name)}"))

    def list_session_stores(
        self, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> models.SessionStoreList:
        return _as(
            models.SessionStoreList,
            self._do(
                "GET",
                f"{_BASE}/session-stores",
                query=_query(page_size=page_size, page_token=page_token),
            ),
        )

    def update_session_store(
        self, name: str, description: Optional[str] = None, metadata: Optional[dict] = None
    ) -> models.SessionStore:
        body = _body(description=description, metadata=metadata)
        if not body:
            raise AgentCliError("No fields to update. Provide a description and/or metadata.")
        mask = ",".join(body.keys())
        return _as(
            models.SessionStore,
            self._do(
                "PATCH",
                f"{_BASE}/{session_store_path(name)}",
                query=_query(update_mask=mask),
                body=body,
            ),
        )

    def delete_session_store(self, name: str) -> dict:
        return self._do("DELETE", f"{_BASE}/{session_store_path(name)}")

    # --- memory pipelines ---------------------------------------------------

    def create_memory_pipeline(
        self,
        *,
        memory_store: str,
        session_store: str,
        model: Optional[str] = None,
        display_name: Optional[str] = None,
        instructions: Optional[str] = None,
        trigger: Optional[str] = None,
    ) -> dict:
        policy = _body(model=model, instructions=instructions)
        if trigger is not None:
            if trigger not in MEMORY_PIPELINE_TRIGGERS:
                raise AgentCliError(
                    f"Unsupported memory pipeline trigger: {trigger!r}. "
                    f"Use one of: {', '.join(MEMORY_PIPELINE_TRIGGERS)}."
                )
            policy["trigger"] = MEMORY_PIPELINE_TRIGGERS[trigger]
        body = _body(
            display_name=display_name,
            session_store=session_store_path(session_store),
            memory_store=memory_store_path(memory_store),
            dreamer_policy=policy or None,
        )
        return self._do(
            "POST",
            f"{_BASE}/memory-pipelines",
            body=body,
        )

    def get_memory_pipeline(self, name: str) -> dict:
        return self._do("GET", f"{_BASE}/{memory_pipeline_path(name)}")

    def list_memory_pipelines(
        self, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> dict:
        return self._do(
            "GET",
            f"{_BASE}/memory-pipelines",
            query=_query(page_size=page_size, page_token=page_token),
        )

    def update_memory_pipeline(
        self,
        name: str,
        *,
        display_name: Optional[str] = None,
        instructions: Optional[str] = None,
        model: Optional[str] = None,
        trigger: Optional[str] = None,
    ) -> dict:
        body = _body(display_name=display_name)
        policy = _body(model=model, instructions=instructions)
        if trigger is not None:
            if trigger not in MEMORY_PIPELINE_TRIGGERS:
                raise AgentCliError(
                    f"Unsupported memory pipeline trigger: {trigger!r}. "
                    f"Use one of: {', '.join(MEMORY_PIPELINE_TRIGGERS)}."
                )
            policy["trigger"] = MEMORY_PIPELINE_TRIGGERS[trigger]
        if policy:
            body["dreamer_policy"] = policy
        if not body:
            raise AgentCliError(
                "No fields to update. Provide --display-name, --instructions, --model, or --trigger."
            )
        mask = [key for key in body if key != "dreamer_policy"]
        mask.extend(f"dreamer_policy.{key}" for key in policy)
        return self._do(
            "PATCH",
            f"{_BASE}/{memory_pipeline_path(name)}",
            query={"update_mask": ",".join(mask)},
            body={"name": memory_pipeline_path(name), **body},
        )

    def delete_memory_pipeline(self, name: str) -> dict:
        return self._do("DELETE", f"{_BASE}/{memory_pipeline_path(name)}")

    def run_memory_pipeline(self, name: str) -> dict:
        return self._do("POST", f"{_BASE}/{memory_pipeline_path(name)}/run", body={})

    def list_memory_pipeline_runs(
        self, name: str, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> dict:
        return self._do(
            "GET",
            f"{_BASE}/{memory_pipeline_path(name)}/runs",
            query=_query(page_size=page_size, page_token=page_token),
        )

    def get_memory_pipeline_run(self, name: str) -> dict:
        return self._do("GET", f"{_BASE}/{quote(name, safe='/')}")

    # --- store permissions --------------------------------------------------

    def grant_session_store_permission(
        self,
        name: str,
        principal_client_id: str,
        permission: str,
        *,
        principal_type: str,
    ) -> dict:
        """Grant READ/WRITE as the store creator or a workspace admin."""
        validate_permission(permission)
        return self._do(
            "POST",
            f"{_BASE}/{session_store_path(name)}/permissions:grant",
            body={
                "principal": principal_body(principal_client_id, principal_type),
                "permission": permission,
            },
            safe_to_retry=True,
        )

    def grant_memory_store_permission(
        self,
        name: str,
        principal_client_id: str,
        permission: str,
        *,
        principal_type: str,
    ) -> dict:
        """Grant READ/WRITE as the store creator or a workspace admin."""
        validate_permission(permission)
        return self._do(
            "POST",
            f"{_BASE}/{memory_store_path(name)}/permissions:grant",
            body={
                "principal": principal_body(principal_client_id, principal_type),
                "permission": permission,
            },
            safe_to_retry=True,
        )

    def get_session_store_permission(self, name: str) -> dict:
        """Return the authenticated caller's effective permission."""
        return self._do("GET", f"{_BASE}/{session_store_path(name)}/permissions/self")

    def get_memory_store_permission(self, name: str) -> dict:
        """Return the authenticated caller's effective permission."""
        return self._do("GET", f"{_BASE}/{memory_store_path(name)}/permissions/self")

    def list_session_store_permissions(
        self, name: str, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> dict:
        """List direct grants, excluding implicit ownership and inherited access."""
        validate_page_size(page_size, maximum=MAX_PERMISSION_PAGE_SIZE)
        return self._do(
            "GET",
            f"{_BASE}/{session_store_path(name)}/permissions",
            query=_query(page_size=page_size, page_token=page_token),
        )

    def list_memory_store_permissions(
        self, name: str, page_size: Optional[int] = None, page_token: Optional[str] = None
    ) -> dict:
        """List direct grants, excluding implicit ownership and inherited access."""
        validate_page_size(page_size, maximum=MAX_PERMISSION_PAGE_SIZE)
        return self._do(
            "GET",
            f"{_BASE}/{memory_store_path(name)}/permissions",
            query=_query(page_size=page_size, page_token=page_token),
        )

    def revoke_session_store_permission(
        self, name: str, principal_id: str, *, principal_type: str = "SERVICE_PRINCIPAL"
    ) -> dict:
        """Remove both READ and WRITE grants for a principal; safe to repeat."""
        return self._do(
            "POST",
            f"{_BASE}/{session_store_path(name)}/permissions:revoke",
            body={"principal": principal_body(principal_id, principal_type)},
            safe_to_retry=True,
        )

    def revoke_memory_store_permission(
        self, name: str, principal_id: str, *, principal_type: str = "SERVICE_PRINCIPAL"
    ) -> dict:
        """Remove both READ and WRITE grants for a principal; safe to repeat."""
        return self._do(
            "POST",
            f"{_BASE}/{memory_store_path(name)}/permissions:revoke",
            body={"principal": principal_body(principal_id, principal_type)},
            safe_to_retry=True,
        )

    # --- sessions ------------------------------------------------------------

    def create_session(
        self,
        store: str,
        actor_id: str,
        session_id: Optional[str] = None,
        parent_session_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> models.Session:
        body = _body(actor_id=actor_id, parent_session_id=parent_session_id, metadata=metadata)
        return _as(
            models.Session,
            self._do(
                "POST",
                f"{_BASE}/session-stores/{store}/sessions",
                query=_query(session_id=session_id),
                body=body,
            ),
        )

    def list_sessions(
        self,
        store: str,
        filter: Optional[str] = None,
        order_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
    ) -> models.SessionList:
        return _as(
            models.SessionList,
            self._do(
                "GET",
                f"{_BASE}/session-stores/{store}/sessions",
                query=_query(
                    filter=filter, order_by=order_by, page_size=page_size, page_token=page_token
                ),
            ),
        )

    def get_session(self, session_id: str, store: str) -> models.Session:
        path = f"{_BASE}/session-stores/{store}/sessions/{session_id}"
        return _as(models.Session, self._do("GET", path))

    def update_session(self, store: str, session_id: str, metadata: dict) -> models.Session:
        return _as(
            models.Session,
            self._do(
                "PATCH",
                f"{_BASE}/session-stores/{store}/sessions/{session_id}",
                query={"update_mask": "metadata"},
                body=_body(metadata=metadata),
            ),
        )

    def delete_session(self, store: str, session_id: str, force: bool = False) -> dict:
        return self._do(
            "DELETE",
            f"{_BASE}/session-stores/{store}/sessions/{session_id}",
            query={"force": True} if force else None,
        )

    def fork_session(
        self,
        store: str,
        source_session_id: str,
        actor_id: str,
        up_to_item_id: Optional[str] = None,
        session_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> models.Session:
        body = _body(
            source_session_id=source_session_id,
            actor_id=actor_id,
            up_to_item_id=up_to_item_id,
            session_id=session_id,
            metadata=metadata,
        )
        return _as(
            models.Session,
            self._do("POST", f"{_BASE}/session-stores/{store}/sessions:fork", body=body),
        )

    # --- session items -------------------------------------------------------

    def list_session_items(
        self,
        store: str,
        session_id: str,
        order_by: Optional[str] = None,
        page_size: Optional[int] = None,
        page_token: Optional[str] = None,
    ) -> models.SessionItemList:
        return _as(
            models.SessionItemList,
            self._do(
                "GET",
                f"{_BASE}/session-stores/{store}/sessions/{session_id}/items",
                query=_query(order_by=order_by, page_size=page_size, page_token=page_token),
            ),
        )

    def append_session_items(
        self, store: str, session_id: str, items: list[dict]
    ) -> models.SessionItemList:
        # A lost append response must not be replayed by the SDK: the first attempt may have added the items.
        try:
            response = post_once(
                self._w.api_client,
                f"{_BASE}/session-stores/{store}/sessions/{session_id}/items:append",
                body={"items": [{"data": item} for item in items]},
            )
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError, as _do does
            raise _session_item_post_error(exc, store, session_id) from exc
        return _as(models.SessionItemList, response)

    def pop_session_item(self, store: str, session_id: str) -> models.PoppedSessionItem:
        # A lost pop response must not be replayed by the SDK: the first attempt may have removed an item.
        try:
            response = post_once(
                self._w.api_client,
                f"{_BASE}/session-stores/{store}/sessions/{session_id}/items:pop",
                body={},
            )
        except Exception as exc:  # noqa: BLE001 - normalized to AgentCliError, as _do does
            raise _session_item_post_error(exc, store, session_id) from exc
        return _as(models.PoppedSessionItem, response)

    def clear_session_items(self, store: str, session_id: str) -> dict:
        return self._do(
            "POST", f"{_BASE}/session-stores/{store}/sessions/{session_id}/items:clear", body={}
        )

    def extract_memories(
        self,
        store: str,
        session_id: str,
        memory_store: str,
        *,
        instructions: Optional[str] = None,
        dry_run: bool = False,
    ) -> models.ExtractMemoriesResponse:
        """Synchronously distill a session's transcript into memory entries.

        Writes the entries to `memory_store` and returns them; pass `dry_run=True` to return the
        extracted entries without persisting them.
        """
        body = _body(
            memory_store=memory_store_path(memory_store),
            instructions=instructions,
            dry_run=dry_run or None,
        )
        return _as(
            models.ExtractMemoriesResponse,
            self._do(
                "POST",
                f"{_BASE}/session-stores/{store}/sessions/{session_id}/extractions",
                body=body,
            ),
        )
