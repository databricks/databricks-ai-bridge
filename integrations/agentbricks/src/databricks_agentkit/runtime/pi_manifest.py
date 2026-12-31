"""Pi binding constraints shared by the CLI and runtime without importing the Pi extra."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from databricks_agentkit.runtime.tool_manifest import ToolManifestError, parse_user_auth

MAX_FUNCTIONS = 8


def validate_pi_function(tool_id: str, source: Mapping[str, Any], auth: object) -> None:
    if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_-]{0,55}", tool_id):
        raise ToolManifestError(
            "Pi function IDs must start with a letter and contain up to 56 letters, digits, "
            "underscores or hyphens. Choose an ID with --name."
        )
    function = source.get("function")
    if (
        source.get("kind") != "uc_function"
        or auth != "user"
        or set(source) != {"kind", "function"}
        or not isinstance(function, str)
        or not re.fullmatch(r"[\w-]+\.[\w-]+\.[\w-]+", function, re.ASCII)
        or len(function.replace(".", "__")) > 64
    ):
        raise ToolManifestError(
            "Pi supports only individual UC functions with --auth user and an MCP name "
            "of at most 64 characters."
        )


def validate_pi_manifest(document: Mapping[str, Any]) -> None:
    auth = parse_user_auth(document)
    if not auth.required or "ai-gateway" not in auth.additional_api_scopes:
        raise ToolManifestError("Pi requires request-user authorization with the ai-gateway scope.")
    if "memory_store" in document:
        raise ToolManifestError("Pi does not support memory store bindings.")
    tools = document.get("tools", [])
    if not isinstance(tools, list) or len(tools) > MAX_FUNCTIONS:
        raise ToolManifestError("Pi supports at most eight UC functions.")
    for raw in tools:
        if not isinstance(raw, Mapping) or set(raw) != {"id", "source", "auth"}:
            raise ToolManifestError(
                "Pi tools require id, source and auth only. Approval and tool policies are unsupported."
            )
        if not isinstance(raw["id"], str) or not isinstance(raw["source"], Mapping):
            raise ToolManifestError("Invalid Pi function ID or source.")
        validate_pi_function(raw["id"], raw["source"], raw["auth"])
