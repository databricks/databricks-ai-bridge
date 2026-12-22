"""Best-effort links to the workspace's gated custom-agent details UI."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import quote, urlencode

from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentbricks.clients.workspace_identity import WorkspaceIdentity

if TYPE_CHECKING:
    from databricks_agentkit._api_client import _AgentBricksApiClient

_DETAILS_LOOKUP_TIMEOUT_S = 2.0
_AGENT_UI_FLAG = "databricks.fe.customagents.agentCentricView.enable"
_RESOURCES_UI_FLAG = "databricks.fe.customagents.resources.enable"
_AGENT_PREVIEW = "agent_memory_sessions"


def _enabled(snapshot: dict[str, Any], name: str) -> bool:
    items = snapshot.get("flag_items")
    item = items.get(name) if isinstance(items, dict) else None
    if isinstance(item, dict):
        value = item.get("valueJsonStr")
    else:
        flags = snapshot.get("flags")
        value = flags.get(name) if isinstance(flags, dict) else None
    return value is True or value == "true"


class AgentDetailsClient:
    def __init__(self, api_client_provider: ApiClientProvider) -> None:
        self._api_client_provider = api_client_provider

    def get_url(
        self, deployment: str, *, expected_workspace: WorkspaceIdentity | None = None
    ) -> str | None:
        return self.get_urls([deployment], expected_workspace=expected_workspace).get(deployment)

    def get_urls(
        self, deployments: list[str], *, expected_workspace: WorkspaceIdentity | None = None
    ) -> dict[str, str]:
        """Share one bounded flag lookup across all rows in a command's output."""
        if not deployments:
            return {}
        target = _workspace_target(
            self._api_client_provider.get, _AGENT_UI_FLAG, expected_workspace
        )
        if target is None:
            return {}
        host, params = target
        suffix = f"?{urlencode(params)}" if params else ""
        return {
            deployment: f"{host}/ml/agents/details/{quote(deployment, safe='')}{suffix}"
            for deployment in deployments
        }


def store_details_url(
    get_client: Callable[[], _AgentBricksApiClient], resource_name: str
) -> str | None:
    collection, _, store_id = resource_name.partition("/")
    if not store_id or "/" in store_id:
        return None
    if collection == "memory-stores":
        section, selector = "memory", "memoryStore"
    elif collection == "session-stores":
        section, selector = "session-store", "store"
    else:
        return None
    target = _workspace_target(get_client, _RESOURCES_UI_FLAG)
    if target is None:
        return None
    host, params = target
    params.update({"resources": section, selector: resource_name})
    return f"{host}/ml/agents?{urlencode(params)}"


def _workspace_target(
    get_client: Callable[[], _AgentBricksApiClient],
    ui_flag: str,
    expected_workspace: WorkspaceIdentity | None = None,
) -> tuple[str, dict[str, str]] | None:
    result: queue.Queue[tuple[str, dict[str, str]] | None] = queue.Queue(maxsize=1)

    def fetch() -> None:
        try:
            result.put(_fetch_workspace_target(get_client(), ui_flag, expected_workspace))
        except Exception:  # noqa: BLE001 - optional UI discovery must not fail the command
            result.put(None)

    threading.Thread(target=fetch, name="agentbricks-details-link", daemon=True).start()
    try:
        return result.get(timeout=_DETAILS_LOOKUP_TIMEOUT_S)
    except queue.Empty:
        return None


def _fetch_workspace_target(
    client: _AgentBricksApiClient, ui_flag: str, expected_workspace: WorkspaceIdentity | None
) -> tuple[str, dict[str, str]] | None:
    if (
        expected_workspace is not None
        and WorkspaceIdentity.from_client(client) != expected_workspace
    ):
        return None
    workspace = client.workspace_client
    workspace_id = workspace.config.workspace_id
    params = {"o": str(workspace_id)} if workspace_id else {}
    # Request named items so SAFE's compact, hashed browser representation is unnecessary.
    snapshot = workspace.api_client.do(
        "GET", "/api/2.0/ui-flags", query={"shouldHashAndEncodeFlagItems": "false", **params}
    )
    if not isinstance(snapshot, dict):
        return None
    flags = cast(dict[str, Any], snapshot)
    if not all(_enabled(flags, flag) for flag in (ui_flag, _AGENT_PREVIEW)):
        return None
    host = client.host
    if not host or host == "unknown":
        return None
    return host.rstrip("/"), params
