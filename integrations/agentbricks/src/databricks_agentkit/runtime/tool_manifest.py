"""Read the framework-neutral tool bindings in the project's ``agent.toml``."""

from __future__ import annotations

import os
import pathlib
import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, cast

try:
    import tomllib  # ty: ignore[unresolved-import]
except ModuleNotFoundError:
    import tomli as tomllib

# The env vars that carry the managed store bindings to the deployed runtime. (The agent.toml table
# names live in `agent_project`, next to the manifest parsing that reads them.)
MEMORY_STORE_ENV = "AGENT_MEMORY_STORE"
SESSION_STORE_ENV = "AGENT_SESSION_STORE"
# Display-only: under `agentbricks dev` (where memory is off), the name of the memory store bound in
# agent.toml, so the chat app can say it connects on deploy. Nothing resolves a store from it.
DEV_BOUND_MEMORY_STORE_ENV = "AGENTBRICKS_DEV_BOUND_MEMORY_STORE"
# The UC model service (catalog.schema.name) each LLM call site goes through the AI Gateway, one env
# var per role (`AGENT_MODEL_SERVICE_<ROLE>`), written by `agentbricks deploy` from agent.toml's
# [experimental.model_services.<role>] bindings. A single-model agent uses DEFAULT_MODEL_ROLE.
MODEL_SERVICE_ENV_PREFIX = "AGENT_MODEL_SERVICE_"
DEFAULT_MODEL_ROLE = "agent"


def model_service_env(role: str = DEFAULT_MODEL_ROLE) -> str:
    """The env var carrying ``role``'s model service name, e.g. ``AGENT_MODEL_SERVICE_ROUTER``."""
    return f"{MODEL_SERVICE_ENV_PREFIX}{role.upper()}"


# Enable only once Databricks Connect supports table downscoping.
SANDBOX_TABLE_SCOPES_ENABLED = False
# Enable only once the Sandbox API backend of system.ai.sandbox accepts resource policies; it
# currently rejects any non-empty `_meta.downscope`, so sandbox calls must send an empty one.
SANDBOX_DOWNSCOPE_ENABLED = False


# The MCP `_meta` key that carries a sandbox binding's environment, outside model-controlled
# arguments. system.ai.sandbox forwards it to the sandbox create request; it accepts only image_uri.
SANDBOX_ENVIRONMENT_SPEC_META_KEY = "com.databricks/environment_spec"


def downscope_unsupported_message(tool_id: str) -> str:
    """The action-oriented error for a manifest that declares a downscope while it is disabled."""
    return (
        f"Tool {tool_id!r} declares policy.downscope, which system.ai.sandbox does not support: "
        "sandbox code runs with the selected identity's own Unity Catalog access. "
        f"Remove policy.downscope from the [[tools]] entry with id = {tool_id!r} in agent.toml."
    )


class ToolManifestError(RuntimeError):
    """Invalid declarative tool configuration that runtime adapters must surface."""


@dataclass(frozen=True)
class UserAuthConfig:
    """Explicit request-user auth whose scopes supplement managed-tool inference."""

    required: bool = False
    additional_api_scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class ScopeRecord:
    kind: str
    value: str
    permission: str


@dataclass(frozen=True)
class ToolRecord:
    id: str
    kind: str
    service: str | None = None
    function: str | None = None
    downscope: tuple[ScopeRecord, ...] = ()
    databricks_access_token_included: bool = False
    space_id: str | None = None
    auth: str | None = None
    image_uri: str | None = None


def validate_image_uri(value: object) -> str:
    """Validate a sandbox custom image reference such as ``catalog.schema.image:tag``.

    The sandbox service resolves the reference and authorizes access to the image, so only reject
    values it can never accept.
    """
    if not isinstance(value, str) or not value:
        raise ToolManifestError("Sandbox environment.image_uri must be a non-empty string.")
    if any(
        character.isspace() or ord(character) < 32 or ord(character) == 127 for character in value
    ):
        raise ToolManifestError(
            "Sandbox environment.image_uri cannot contain whitespace or control characters."
        )
    return value


def parse_sandbox_environment(kind: str, value: object) -> str | None:
    """Parse a tool's optional ``environment`` table and return its image URI."""
    if value is None:
        return None
    if kind != "sandbox":
        raise ToolManifestError("Only sandbox bindings accept environment.")
    if not isinstance(value, Mapping):
        raise ToolManifestError("agent.toml tool environment must be a table.")
    value = cast(Mapping[str, Any], value)
    unexpected = set(value) - {"image_uri"}
    if unexpected:
        raise ToolManifestError(
            "Sandbox environment has unsupported fields: "
            f"{', '.join(sorted(str(field) for field in unexpected))}."
        )
    if "image_uri" not in value:
        raise ToolManifestError("Sandbox environment must declare image_uri.")
    return validate_image_uri(value["image_uri"])


def validate_genie_source(
    tool_id: str, source: Mapping[str, Any], *, has_downscope: bool = False
) -> None:
    """Validate Genie bindings consistently for CLI models and direct manifest reads."""
    kind = source.get("kind")
    if kind not in {"genie_one", "genie_agent"}:
        if "space_id" in source:
            raise ToolManifestError("Only genie_agent bindings accept source.space_id.")
        return
    if not isinstance(tool_id, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,47}", tool_id):
        raise ToolManifestError(
            f"Invalid Genie tool id {tool_id!r}: use a function-name prefix of at most 48 "
            "ASCII letters, digits, or underscores, starting with a letter or underscore."
        )
    allowed_fields = {"kind", "space_id"} if kind == "genie_agent" else {"kind"}
    unexpected = source.keys() - allowed_fields
    if unexpected:
        raise ToolManifestError(
            f"{kind} bindings do not accept source fields: {', '.join(sorted(unexpected))}."
        )
    if has_downscope:
        raise ToolManifestError("Genie bindings do not accept policy.downscope.")
    if kind == "genie_agent":
        space_id = source.get("space_id")
        if not isinstance(space_id, str) or not re.fullmatch(r"[0-9a-f]{32}", space_id):
            raise ToolManifestError(
                "Genie Agent space_id must be 32 lowercase hexadecimal characters."
            )


def project_root() -> pathlib.Path:
    """Resolve the agent project containing ``agent.toml``.

    This module ships in the databricks-agentbricks package, not inside the agent project, so locate the
    project relative to where the agent runs (the current working directory) — not this file's
    location. ``AGENTBRICKS_PROJECT_ROOT`` overrides for cases where the process starts elsewhere.
    """
    configured = os.getenv("AGENTBRICKS_PROJECT_ROOT")
    if configured:
        root = pathlib.Path(configured).expanduser().resolve()
        if (root / "agent.toml").is_file():
            return root
        raise RuntimeError(f"AGENTBRICKS_PROJECT_ROOT has no agent.toml: {root}")

    cwd = pathlib.Path.cwd().resolve()
    for candidate in (cwd, *cwd.parents):
        if (candidate / "agent.toml").is_file():
            return candidate
    raise RuntimeError(
        "Could not locate agent.toml; set AGENTBRICKS_PROJECT_ROOT to the project root."
    )


def parse_user_auth(document: Mapping[str, Any]) -> UserAuthConfig:
    """Parse the shared ``[auth.user]`` contract from a manifest document."""
    raw_auth = document.get("auth")
    if raw_auth is None:
        return UserAuthConfig()
    if not isinstance(raw_auth, Mapping):
        raise ToolManifestError("agent.toml auth must be a table.")
    raw_user = raw_auth.get("user")
    if raw_user is None:
        return UserAuthConfig()
    if not isinstance(raw_user, Mapping):
        raise ToolManifestError("agent.toml auth.user must be a table.")

    unexpected = set(raw_user) - {"required", "additional_api_scopes"}
    if unexpected:
        raise ToolManifestError(
            "agent.toml auth.user has unsupported fields: "
            f"{', '.join(sorted(str(field) for field in unexpected))}."
        )

    required = raw_user.get("required", False)
    if not isinstance(required, bool):
        raise ToolManifestError("agent.toml auth.user.required must be a boolean.")
    raw_scopes = raw_user.get("additional_api_scopes", [])
    if not isinstance(raw_scopes, list):
        raise ToolManifestError("agent.toml auth.user.additional_api_scopes must be an array.")

    scopes: list[str] = []
    for scope in raw_scopes:
        if not isinstance(scope, str):
            raise ToolManifestError(
                "agent.toml auth.user.additional_api_scopes must contain strings."
            )
        if not scope:
            raise ToolManifestError(
                "agent.toml auth.user.additional_api_scopes must contain non-empty scope names."
            )
        if scope != scope.strip():
            raise ToolManifestError(
                "agent.toml auth.user.additional_api_scopes cannot contain surrounding whitespace."
            )
        if any(ord(character) < 32 or ord(character) == 127 for character in scope):
            raise ToolManifestError(
                "agent.toml auth.user.additional_api_scopes cannot contain control characters."
            )
        scopes.append(scope)

    additional_api_scopes = tuple(dict.fromkeys(scopes))
    if additional_api_scopes and not required:
        raise ToolManifestError(
            "agent.toml auth.user.additional_api_scopes requires auth.user.required = true."
        )
    return UserAuthConfig(
        required=required,
        additional_api_scopes=additional_api_scopes,
    )


def load_user_auth() -> UserAuthConfig:
    """Load declarative user auth from the active project's manifest."""
    path = project_root() / "agent.toml"
    try:
        with path.open("rb") as source:
            document: dict[str, Any] = tomllib.load(source)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ToolManifestError(f"Could not read {path}: {exc}") from exc
    return parse_user_auth(document)


def _required_string(value: object, description: str) -> str:
    if not isinstance(value, str) or not value:
        raise RuntimeError(f"agent.toml must declare {description}.")
    return value


def _scope(value: object) -> ScopeRecord:
    if not isinstance(value, dict):
        raise RuntimeError("agent.toml downscope entries must be tables.")
    value = cast(dict[str, Any], value)
    resource = _required_string(value.get("resource"), "a downscope resource")
    kind, separator, resource_value = resource.partition(":")
    if kind == "table" and separator and not SANDBOX_TABLE_SCOPES_ENABLED:
        raise ToolManifestError(
            "Table sandbox scopes are not supported yet. "
            "Databricks Connect does not support table downscoping. "
            "Use volume:<name> instead."
        )
    if kind == "workspace" and separator:
        raise ToolManifestError(
            "Workspace sandbox scopes are not supported yet. Use volume:<name> instead."
        )
    if not separator or kind not in {"table", "volume"} or not resource_value:
        raise RuntimeError(f"Invalid agent.toml downscope resource: {resource!r}.")
    permission = _required_string(value.get("permission", "read_only"), "a permission")
    if permission not in {"read_only", "read_write"}:
        raise RuntimeError(f"Invalid agent.toml downscope permission: {permission!r}.")
    return ScopeRecord(kind=kind, value=resource_value, permission=permission)


def _tool(value: object) -> ToolRecord:
    if not isinstance(value, dict):
        raise RuntimeError("agent.toml tools must be tables.")
    value = cast(dict[str, Any], value)
    source = value.get("source")
    if not isinstance(source, dict):
        raise RuntimeError("Each agent.toml tool must declare a source table.")
    source = cast(dict[str, Any], source)
    policy = value.get("policy", {})
    if not isinstance(policy, dict):
        raise RuntimeError("agent.toml tool policy must be a table.")
    policy = cast(dict[str, Any], policy)
    raw_downscope = policy.get("downscope", [])
    if not isinstance(raw_downscope, list):
        raise RuntimeError("agent.toml policy.downscope must be an array.")
    kind = _required_string(source.get("kind"), "a tool source kind")
    databricks_access_token_included = policy.get("databricks_access_token_included", False)
    if not isinstance(databricks_access_token_included, bool):
        raise RuntimeError("agent.toml policy.databricks_access_token_included must be a boolean.")
    if kind != "sandbox" and "databricks_access_token_included" in policy:
        raise RuntimeError("Only sandbox bindings accept policy.databricks_access_token_included.")
    tool_id = _required_string(value.get("id"), "a tool id")
    validate_genie_source(tool_id, source, has_downscope="downscope" in policy)
    if raw_downscope and not SANDBOX_DOWNSCOPE_ENABLED:
        raise ToolManifestError(downscope_unsupported_message(tool_id))
    auth = value.get("auth")
    if auth is not None and auth not in ("user", "app"):
        raise ToolManifestError("Tool auth must be 'user' or 'app'.")
    if kind == "python":
        raise ToolManifestError(
            "Python tools are code-first and cannot be declared in agent.toml. "
            "Remove this entry; decorated tools in agent/tools remain active."
        )
    image_uri = parse_sandbox_environment(kind, value.get("environment"))
    record = ToolRecord(
        id=tool_id,
        kind=kind,
        service=source.get("service") if isinstance(source.get("service"), str) else None,
        function=source.get("function") if isinstance(source.get("function"), str) else None,
        space_id=source.get("space_id") if isinstance(source.get("space_id"), str) else None,
        downscope=tuple(_scope(item) for item in raw_downscope),
        databricks_access_token_included=databricks_access_token_included,
        auth=auth,
        image_uri=image_uri,
    )
    if record.kind == "sandbox" and record.service != "system.ai.sandbox":
        raise RuntimeError("Sandbox bindings require system.ai.sandbox.")
    if record.kind == "mcp" and not record.service:
        raise RuntimeError("MCP bindings require source.service.")
    if record.kind == "uc_function" and not record.function:
        raise RuntimeError("UC function bindings require source.function.")
    if record.kind not in {"sandbox", "mcp", "uc_function", "genie_one", "genie_agent"}:
        raise RuntimeError(f"Unsupported agent.toml tool kind: {record.kind!r}.")
    if record.kind != "sandbox" and record.downscope:
        raise RuntimeError("Only sandbox bindings accept policy.downscope.")
    return record


def validate_claude_tool_count(count: int) -> None:
    if count > 8:
        raise ToolManifestError("Claude supports at most eight UC functions.")


def validate_claude_tool(name: str, kind: str, auth: str | None, function: str | None) -> None:
    """A broker binding must be an exact function path and a literal SDK tool name."""
    if (
        kind != "uc_function"
        or auth != "user"
        or not re.fullmatch(r"[A-Za-z0-9_-]{1,48}", name)
        or not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+){2}", function or "")
    ):
        raise ToolManifestError("Claude supports only individual UC functions with --auth user.")


def parse_tools(document: Mapping[str, Any], *, expected_framework: str) -> tuple[ToolRecord, ...]:
    """Parse managed bindings from an already loaded manifest snapshot."""
    if document.get("schema_version") != 1:
        raise RuntimeError("Unsupported agent.toml schema; expected schema_version = 1.")
    agent = document.get("agent")
    if not isinstance(agent, dict) or agent.get("framework") != expected_framework:
        actual = agent.get("framework") if isinstance(agent, dict) else None
        raise RuntimeError(
            f"agent.toml framework {actual!r} does not match runtime {expected_framework!r}."
        )
    raw_tools = document.get("tools", [])
    if not isinstance(raw_tools, list):
        raise RuntimeError("agent.toml tools must be an array of tables.")
    tools = tuple(_tool(item) for item in raw_tools)
    if expected_framework == "claude":
        validate_claude_tool_count(len(tools))
        if "memory_store" in document:
            raise ToolManifestError("Claude does not support memory stores.")
        for raw, tool in zip(raw_tools, tools, strict=True):
            validate_claude_tool(tool.id, tool.kind, tool.auth, tool.function)
            if set(raw) != {"id", "auth", "source"} or set(raw["source"]) != {"kind", "function"}:
                raise ToolManifestError(
                    "Claude does not support additional tool policies or approvals."
                )
    ids = [tool.id for tool in tools]
    if len(ids) != len(set(ids)):
        raise RuntimeError("agent.toml tool ids must be unique.")
    return tools


def load_tools(*, expected_framework: str) -> tuple[ToolRecord, ...]:
    """Load a fresh immutable view so direct manifest edits apply on the next request."""
    path = project_root() / "agent.toml"
    try:
        with path.open("rb") as input_file:
            document: dict[str, Any] = tomllib.load(input_file)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RuntimeError(f"Could not read {path}: {exc}") from exc
    return parse_tools(document, expected_framework=expected_framework)


def resolve_memory_store(explicit: str | None = None) -> str | None:
    """The memory store id: ``explicit`` arg → ``AGENT_MEMORY_STORE`` env → None.

    The one place the store-resolution precedence lives, shared by the framework adapters and the
    chat-app UI so they always agree on which store is in effect. None means "no memory store".
    """
    return explicit or os.getenv(MEMORY_STORE_ENV) or None


def resolve_session_store(explicit: str | None = None) -> str | None:
    """The session store name: ``explicit`` arg → ``AGENT_SESSION_STORE`` env → None.

    Shared precedence for the framework adapters and the chat-app UI (see ``resolve_memory_store``).
    None means "no session store" (in-memory).
    """
    return explicit or os.getenv(SESSION_STORE_ENV) or None


def resolve_model_service(
    role: str = DEFAULT_MODEL_ROLE, explicit: str | None = None
) -> str | None:
    """``role``'s model service: ``explicit`` arg → ``AGENT_MODEL_SERVICE_<ROLE>`` env → None.

    None means "no bound model service": that call site falls back to its own default model. A bound
    service is a user-owned UC model service whose destination `agentbricks experimental models` can repoint,
    so upgrading the model needs no code change or redeploy. A compound agent resolves one per call
    site, e.g. ``resolve_model_service("router")`` and ``resolve_model_service("writer")``.
    """
    return explicit or os.getenv(model_service_env(role)) or None


def downscope_wire(tool: ToolRecord) -> dict[str, list[dict[str, str]]]:
    """Convert protected policy into the system.ai.sandbox MCP ``_meta`` shape."""
    fields = {
        "table": ("tables", "name"),
        "volume": ("volumes", "name"),
    }
    result: dict[str, list[dict[str, str]]] = {}
    for scope in tool.downscope:
        group, field = fields[scope.kind]
        result.setdefault(group, []).append({field: scope.value, "permission": scope.permission})
    return result


def sandbox_meta(tool: ToolRecord) -> dict[str, Any]:
    """Build the protected MCP metadata for a configured sandbox binding."""
    meta: dict[str, Any] = {
        "downscope": downscope_wire(tool),
        "databricks_access_token_included": tool.databricks_access_token_included,
    }
    if tool.image_uri is not None:
        meta[SANDBOX_ENVIRONMENT_SPEC_META_KEY] = {"image_uri": tool.image_uri}
    return meta
