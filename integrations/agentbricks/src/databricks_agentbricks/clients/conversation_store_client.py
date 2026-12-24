"""Managed conversation-store clients for memory and session stores.

Both use the same API client provider and error mapping.
Deployment-specific Runtime Store coordination lives in ``services.deployment.provisioners``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

from databricks_agentbricks.clients.api_client_provider import ApiClientProvider
from databricks_agentbricks.errors import AgentCliError

_STORE_PAGE_SIZE = 100  # the memory- and session-stores list APIs cap page_size at 100

_LAKEBASE_PERMISSION_DOCS = (
    "https://docs.databricks.com/aws/en/oltp/projects/manage-project-permissions"
)


def _field(payload: Any, name: str) -> Any:
    """Read snake_case or camelCase fields without importing the CLI rendering layer."""
    if isinstance(payload, dict):
        if name in payload:
            return payload[name]
        parts = name.split("_")
        return payload.get(parts[0] + "".join(part.title() for part in parts[1:]))
    return getattr(payload, name, None)


def _iter_stores(list_page: Callable[..., Any], key: str) -> Iterator[Any]:
    """Yield every store from a paged list API, following `next_page_token` at the maximum size.

    The stores APIs have no server-side filter, so finding a store by name means reading pages
    until it turns up (or the pages run out).
    """
    page_token: Optional[str] = None
    while True:
        listing = list_page(page_size=_STORE_PAGE_SIZE, page_token=page_token)
        yield from _field(listing, key) or []
        page_token = _field(listing, "next_page_token")
        if not page_token:
            return


def _raise_if_feature_disabled(list_page: Callable[..., Any]) -> None:
    """Raise the API's error if the stores API is turned off for this workspace, else return.

    A workspace that opted out of the Agent Memory Sessions preview answers every store call with
    HTTP 404 and ``FEATURE_DISABLED``. Only that code is raised: 404 alone also means a missing
    resource, and any other failure is left for the real operation to report in context.
    """
    try:
        list_page(page_size=1)
    except AgentCliError as exc:
        if exc.error_code == "FEATURE_DISABLED":
            raise


@dataclass(frozen=True)
class MemoryStoreReconcileResult:
    """Facts produced while reconciling a memory store."""

    store_id: Optional[str]
    resource_name: Optional[str]
    created: bool


@dataclass(frozen=True)
class SessionStoreReconcileResult:
    """Facts produced while reconciling a session store."""

    store_name: str
    created: bool


# The create APIs answer a workspace that already has its maximum number of stores with an error
# like "Workspace has reached the maximum of 150 managed memory stores", whether or not the store
# being reconciled already exists, so the ALREADY_EXISTS fallback never runs at the limit.
_STORE_LIMIT_CODES = frozenset({"RESOURCE_EXHAUSTED", "RESOURCE_LIMIT_EXCEEDED", "QUOTA_EXCEEDED"})
_STORE_LIMIT_MESSAGE = re.compile(r"reached the maximum", re.IGNORECASE)


def _bind_command(kind: str) -> str:
    return f"agentbricks {'memory' if kind == 'memory' else 'sessions'} bind <store>"


def _is_store_limit(exc: AgentCliError) -> bool:
    return exc.error_code in _STORE_LIMIT_CODES or bool(
        _STORE_LIMIT_MESSAGE.search(f"{exc.message} {exc.hint or ''}")
    )


def _store_limit_error(name: str, kind: str, cause: AgentCliError) -> AgentCliError:
    """The workspace is at its store limit and the declared store doesn't exist yet."""
    group = "memory" if kind == "memory" else "sessions"
    return AgentCliError(
        f"Can't create {kind} store '{name}': the workspace has reached its limit of {kind} stores.",
        error_code=cause.error_code,
        hint=(
            f"Bind an existing {kind} store you can access with `{_bind_command(kind)}` (list them "
            f"with `agentbricks {group} stores list`), or delete stores you no longer need with "
            f"`agentbricks {group} stores delete <name>`. Server message: {cause.message}"
        ),
    )


def _store_create_permission_error(name: str, kind: str, cause: AgentCliError) -> AgentCliError:
    """PERMISSION_DENIED on create: the workspace admin has restricted Lakebase project creation."""
    return AgentCliError(
        f"You don't have permission to create {kind} store '{name}'.",
        error_code=cause.error_code,
        hint=(
            "Creating a managed store provisions a Lakebase project, which your workspace admin "
            "has restricted. Ask your workspace admin to grant you permission to create Lakebase "
            f"projects ({_LAKEBASE_PERMISSION_DOCS}), or bind an existing store you can access "
            f"with `{_bind_command(kind)}`."
        ),
    )


def _store_access_error(name: str, kind: str) -> AgentCliError:
    """The store already exists but isn't accessible to the caller."""
    return AgentCliError(
        f"{kind.capitalize()} store '{name}' already exists but you don't have access to it.",
        hint=(
            "Ask the store's owner or your workspace admin to grant you access, or bind a "
            f"different store you can access with `{_bind_command(kind)}`."
        ),
    )


class MemoryStoreClient:
    """Provisions and grants access to the memory store declared in agent.toml.

    Holds the per-command API client provider, invoked lazily on first use. The deployment
    workflow supplies the App identity and reconciled store resource name to ``grant``.
    """

    def __init__(self, api_client_provider: ApiClientProvider) -> None:
        self._api_client_provider = api_client_provider

    def list_all(self) -> list[dict]:
        """Every memory store visible to the caller, read across all pages."""
        return list(self._iter())

    def find_by_display_name(self, display_name: str) -> list[dict]:
        """Every memory store whose display name is exactly `display_name` (names aren't unique)."""
        return [store for store in self._iter() if _field(store, "display_name") == display_name]

    def resolve(self, display_name: str) -> Optional[dict]:
        """Find the memory store by display name, paging through the list, or None if none matches.

        `get_memory_store` looks up by resource id (`memory-stores/<uuid>`), not the display name users
        pass, so resolving a name means listing and matching on `display_name`. Stops at the first
        match rather than reading the remaining pages.
        """
        return next(
            (store for store in self._iter() if _field(store, "display_name") == display_name),
            None,
        )

    def _iter(self) -> Iterator[Any]:
        return _iter_stores(
            self._api_client_provider.get().list_memory_stores, "managed_memory_stores"
        )

    def check_enabled(self) -> None:
        """Raise ``FEATURE_DISABLED`` if memory stores are turned off for this workspace."""
        _raise_if_feature_disabled(self._api_client_provider.get().list_memory_stores)

    def ensure(self, display_name: str) -> tuple[dict, bool]:
        """Create the memory store, or resolve it if it already exists. Returns (store, created)."""
        try:
            return self._api_client_provider.get().create_memory_store(
                display_name, retry_transient=True
            ), True
        except AgentCliError as exc:
            if exc.error_code == "PERMISSION_DENIED":
                raise _store_create_permission_error(display_name, "memory", exc) from exc
            at_limit = _is_store_limit(exc)
            if exc.error_code != "ALREADY_EXISTS" and not at_limit:
                raise
            store = self.resolve(display_name)
            if store is None and at_limit:
                raise _store_limit_error(display_name, "memory", exc) from exc
        if store is None:
            # ALREADY_EXISTS but not in the caller's listing: the store isn't accessible to them.
            raise _store_access_error(display_name, "memory")
        return store, False

    def reconcile(self, display_name: str) -> MemoryStoreReconcileResult:
        """Create the declared memory store if absent and return its identifiers and status.

        `agentbricks deploy` is the only verb that provisions stores. It reconciles to the name declared
        in agent.toml (by `agentbricks init` or `agentbricks memory bind`) - never inventing a name and
        never writing bindings back into the manifest. Presentation belongs to the provisioner; this
        client returns facts only. The bare id wires AGENT_MEMORY_STORE (the entries API is keyed
        by id), while the full resource name is retained for the later grant.
        """
        resolved, created = self.ensure(display_name)
        resource_name = _field(resolved, "name") or None
        store_id = resource_name.split("/", 1)[-1] if resource_name else None
        return MemoryStoreReconcileResult(
            store_id=store_id, resource_name=resource_name, created=created
        )

    def grant(self, resource_name: str, service_principal_id: str) -> Optional[str]:
        """Grant a service principal read/write on a resolved memory store.

        The managed store API provisions the SP's Lakebase role and runs the GRANT. The deployer
        must be the store creator or a workspace admin. A failure is returned, not raised,
        so a missing grant can be reported as a next step.
        """
        try:
            self._api_client_provider.get().grant_memory_store_permission(
                resource_name,
                service_principal_id,
                permission="WRITE",
                principal_type="SERVICE_PRINCIPAL",
            )
        except AgentCliError as exc:
            return exc.hint or str(exc)
        return None


class SessionStoreClient:
    """Provisions and grants access to the session store declared in agent.toml.

    The memory store's sibling, driven by ``SessionStoreProvisioner``. Session stores resolve by
    name, so that name is their grant identifier.
    """

    def __init__(self, api_client_provider: ApiClientProvider) -> None:
        self._api_client_provider = api_client_provider

    def list_all(self) -> list[dict]:
        """Every session store visible to the caller, read across all pages."""
        return list(
            _iter_stores(self._api_client_provider.get().list_session_stores, "session_stores")
        )

    def check_enabled(self) -> None:
        """Raise ``FEATURE_DISABLED`` if session stores are turned off for this workspace."""
        _raise_if_feature_disabled(self._api_client_provider.get().list_session_stores)

    def ensure(self, name: str) -> tuple[dict, bool]:
        """Create the session store, or resolve it if it already exists. Returns (store, created)."""
        try:
            return self._api_client_provider.get().create_session_store(
                name, retry_transient=True
            ), True
        except AgentCliError as exc:
            if exc.error_code == "PERMISSION_DENIED":
                raise _store_create_permission_error(name, "session", exc) from exc
            limit_error = exc if _is_store_limit(exc) else None
            if exc.error_code != "ALREADY_EXISTS" and limit_error is None:
                raise
        try:
            return self._api_client_provider.get().get_session_store(name), False
        except AgentCliError as exc:
            if exc.error_code == "PERMISSION_DENIED":
                raise _store_access_error(name, "session") from exc
            if limit_error is not None and exc.error_code in (
                "NOT_FOUND",
                "RESOURCE_DOES_NOT_EXIST",
            ):
                raise _store_limit_error(name, "session", limit_error) from exc
            raise

    def reconcile(self, name: str) -> SessionStoreReconcileResult:
        """Create the declared session store if absent and return its name and creation status.

        Like the memory store, reconciled to the name in agent.toml and never written back. Session
        stores resolve by name, so no resource id is needed. Presentation belongs to the provisioner.
        """
        store, created = self.ensure(name)
        return SessionStoreReconcileResult(
            store_name=_field(store, "name") or name, created=created
        )

    def grant(self, store_name: str, service_principal_id: str) -> Optional[str]:
        """Grant a service principal read/write on a resolved session store.

        Same managed-store-API path and best-effort contract as the memory grant.
        """
        try:
            self._api_client_provider.get().grant_session_store_permission(
                store_name,
                service_principal_id,
                permission="WRITE",
                principal_type="SERVICE_PRINCIPAL",
            )
        except AgentCliError as exc:
            return exc.hint or str(exc)
        return None
