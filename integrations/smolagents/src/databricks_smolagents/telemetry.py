"""The User-Agent this package sends on its own Databricks requests.

``databricks-smolagents/<version>`` (the package name, like the other Databricks AI Bridge integrations) is set on
the clients this package builds: SDK calls via ``Config(product=..., product_version=...)`` and Unity Gateway calls via the
request header. The process-global ``databricks.sdk.useragent.with_partner/with_product`` registration is
deliberately not used: this is a library, and those calls would change the host application's own
Databricks SDK traffic.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any, Final

#: Product part of the Databricks User-Agent.
USER_AGENT_PRODUCT: Final[str] = "databricks-smolagents"


def user_agent_version() -> str:
    """The installed package version (``0.0.0`` when running from an uninstalled source tree)."""
    try:
        return version("databricks-smolagents")
    except PackageNotFoundError:
        return "0.0.0"


def user_agent() -> str:
    """``databricks-smolagents/<version>``."""
    return f"{USER_AGENT_PRODUCT}/{user_agent_version()}"


def with_user_agent(existing: str | None) -> str:
    """Prefix ``existing`` (a client SDK's own User-Agent) with ours, once.

    The SDK's identifier (``OpenAI/Python 2.x``) is kept as a suffix so Databricks still sees which transport
    made the call.
    """
    ua = user_agent()
    existing = (existing or "").strip()
    if not existing:
        return ua
    if existing.startswith(f"{USER_AGENT_PRODUCT}/"):
        return existing
    return f"{ua} {existing}"


def tag_workspace_client(client: Any) -> Any:
    """Add this integration's product token to a ``WorkspaceClient``'s requests, once; return the client."""
    config = getattr(client, "config", None)
    if config is None or not hasattr(config, "with_user_agent_extra"):
        return client
    entry = (USER_AGENT_PRODUCT, user_agent_version())
    if entry not in (getattr(config, "_user_agent_other_info", None) or []):
        config.with_user_agent_extra(*entry)
    # The SDK copies the User-Agent into its REST client when the WorkspaceClient is built.
    base_client = getattr(getattr(client, "api_client", None), "_api_client", None)
    if base_client is not None and hasattr(base_client, "_user_agent_base"):
        base_client._user_agent_base = config.user_agent
    return client


def default_workspace_client(host: str | None = None) -> Any:
    """``WorkspaceClient()`` with the SDK's unified auth (optionally on ``host``), carrying this integration's token."""
    from databricks.sdk import WorkspaceClient

    kwargs: dict[str, Any] = {
        "product": USER_AGENT_PRODUCT,
        "product_version": user_agent_version(),
    }
    if host:
        kwargs["host"] = host
    return WorkspaceClient(**kwargs)
