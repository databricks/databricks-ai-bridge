"""Workspace Resources links for human-readable store command output."""

from databricks_agentbricks.clients.agent_details_client import store_details_url
from databricks_agentbricks.presentation import render


def store_link_field(obj, store: dict, *, legacy_session_name: str | None = None) -> dict:
    name = render.field(store, "name")
    if not name and legacy_session_name:
        name = f"session-stores/{legacy_session_name}"
    url = store_details_url(obj.client, name) if name else None
    return {"View in Resources": render.hyperlink(url, url)} if url else {}
