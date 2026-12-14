"""Browser login for the case the Databricks SDK doesn't cover: a custom OAuth redirect URL.

`DatabricksModel`, `DatabricksSandboxExecutor` and `GenieOneToolkit` take ``workspace_client=`` (a ``databricks.sdk.WorkspaceClient``), so any SDK auth method
works: OAuth M2M, a CLI profile, the SDK's own browser login, a forwarded token. `DatabricksAuth` is an optional
helper that returns such a client for an OAuth U2M browser login:

- on a ``redirect_url`` of your choice (the SDK's own flow always listens on ``http://localhost:8020``), for example
  the one registered on a custom OAuth app;
- with the SDK's built-in OAuth app pinned, so a service principal's ``DATABRICKS_CLIENT_ID`` in the environment
  can't break it.

    w = DatabricksAuth(client_id="<app id>", redirect_url="http://localhost:8080/callback").workspace_client()
"""

from __future__ import annotations

import threading
from typing import Any

import httpx

from databricks_smolagents.telemetry import USER_AGENT_PRODUCT, user_agent_version

__all__ = ["DatabricksAuth", "DatabricksAuthError", "normalize_host"]

# The SDK's built-in public OAuth app for the browser flow.
_BUILTIN_U2M_CLIENT_ID = "databricks-cli"
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
# The redirect URL of the SDK's own external-browser flow.
_SDK_BROWSER_REDIRECT = "http://localhost:8020"


class DatabricksAuthError(ValueError):
    """Databricks credentials could not be resolved or used."""


def normalize_host(host: str) -> str:
    """Return ``host`` as ``https://<host>`` without a trailing slash or API path.

    Bearer tokens must not travel in cleartext, so only ``https://`` (or ``http://`` to a local test server) is
    accepted.
    """
    value = host.strip().rstrip("/")
    if not value:
        raise DatabricksAuthError("Databricks host cannot be empty")
    if "://" not in value:
        value = f"https://{value}"
    scheme = value.split("://", 1)[0].lower()
    if scheme != "https" and not (scheme == "http" and httpx.URL(value).host in _LOCAL_HOSTS):
        raise DatabricksAuthError(
            f"Databricks URLs must use https:// (got {host!r}); credentials are never sent unencrypted."
        )
    for marker in ("/ai-gateway", "/serving-endpoints", "/api/"):
        index = value.find(marker)
        if index != -1:
            value = value[:index]
    return value.rstrip("/")


def _sanitize_sdk_error(error: BaseException) -> str:
    """The SDK appends a ``Config: host=..., client_id=...`` dump; keep only the cause."""
    message = str(error).strip()
    for marker in (". Config:", " Config:"):
        index = message.find(marker)
        if index != -1:
            message = message[:index]
    return message


def _browser_strategy(client_id: str, client_secret: str | None, redirect_url: str) -> Any:
    """The SDK's ``external-browser`` flow (PKCE, refresh token, token cache) on a configurable redirect URL."""
    from databricks.sdk import oauth
    from databricks.sdk.credentials_provider import credentials_strategy

    @credentials_strategy("external-browser", ["host"], supports_group=True)
    def browser(cfg: Any) -> Any:
        # Pass the configured group through, as the SDK's own flow does, so a group login stays group-scoped.
        group_id = getattr(cfg, "group_id", None)
        oidc_endpoints = cfg.databricks_oidc_endpoints
        if not oidc_endpoints:
            raise DatabricksAuthError(f"{cfg.host} does not support OAuth")
        scopes = cfg.get_scopes()
        if not cfg.disable_oauth_refresh_token and "offline_access" not in scopes:
            scopes = [*scopes, "offline_access"]
        cache = oauth.TokenCache(
            host=cfg.host,
            oidc_endpoints=oidc_endpoints,
            client_id=client_id,
            client_secret=client_secret,
            redirect_url=redirect_url,
            scopes=scopes,
            profile=cfg.profile,
            group_id=group_id,
        )
        credentials = cache.load()
        if credentials:
            try:
                credentials.token()  # refresh now; fall back to a new login if the refresh token is gone
                return credentials(cfg)
            except Exception:
                pass
        consent = oauth.OAuthClient(
            oidc_endpoints=oidc_endpoints,
            client_id=client_id,
            redirect_url=redirect_url,
            client_secret=client_secret,  # ty: ignore[invalid-argument-type]  (SDK annotates `str = None`)
            scopes=scopes,
            group_id=group_id,  # ty: ignore[invalid-argument-type]  (SDK annotates `str = None`)
        ).initiate_consent()
        credentials = consent.launch_external_browser()
        cache.save(credentials)
        return credentials(cfg)

    return browser


class DatabricksAuth:
    """OAuth U2M browser login that returns a ``WorkspaceClient``.

    Args:
        host (`str`, *optional*): Workspace URL. Defaults to ``DATABRICKS_HOST`` or the profile's host.
        profile (`str`, *optional*): A ``~/.databrickscfg`` profile to read the host from.
        client_id (`str`, *optional*): A custom OAuth app's client ID. Defaults to the SDK's built-in app.
        client_secret (`str`, *optional*): The secret of a confidential custom OAuth app.
        redirect_url (`str`, *optional*): The OAuth redirect URL to listen on, e.g.
            ``"http://localhost:8080/callback"`` as registered on a custom OAuth app. Without it the SDK's own
            ``external-browser`` flow runs on ``http://localhost:8020``. With it the same PKCE flow (refresh token,
            SDK token cache) runs on the given ``localhost`` port.

    Nothing is resolved at construction: the browser opens on the first ``workspace_client()`` call. Instances are
    shared on copy (``copy``/``deepcopy`` return ``self``), and secrets never appear in ``repr``.
    """

    def __init__(
        self,
        *,
        host: str | None = None,
        profile: str | None = None,
        client_id: str | None = None,
        client_secret: str | None = None,
        redirect_url: str | None = None,
    ) -> None:
        self._host = normalize_host(host) if host else None
        self._profile = profile or None
        self._client_id = client_id or None
        self._client_secret = client_secret or None
        self._redirect_url = redirect_url or None
        if self._client_secret and not self._client_id:
            raise DatabricksAuthError(
                "client_secret needs the client_id of the same custom OAuth app"
            )
        if self._redirect_url:
            parsed = httpx.URL(self._redirect_url)
            if (
                parsed.scheme != "http"
                or parsed.host not in ("localhost", "127.0.0.1")
                or not parsed.port
            ):
                raise DatabricksAuthError(
                    f"redirect_url must be http://localhost:<port>[/path] (got {self._redirect_url!r})"
                )
        self._config: Any | None = None
        self._workspace_client: Any | None = None
        self._lock = threading.RLock()  # workspace_client() resolves config() under the lock

    def config(self) -> Any:
        """The resolved ``databricks.sdk.config.Config`` (signs in on first call)."""
        if self._config is not None:
            return self._config
        with self._lock:
            if self._config is None:
                self._config = self._build_config()
        return self._config

    def _build_config(self) -> Any:
        from databricks.sdk.config import Config

        client_id = self._client_id or _BUILTIN_U2M_CLIENT_ID
        client_secret = self._client_secret
        kwargs: dict[str, Any] = {
            "host": self._host,
            "profile": self._profile,
            "client_id": client_id,
            "client_secret": client_secret,
            "product": USER_AGENT_PRODUCT,
            "product_version": user_agent_version(),
        }
        # Always this strategy, so it uses only the client ID and secret given here: on the SDK's own flow, an
        # ambient DATABRICKS_CLIENT_SECRET would be paired with the built-in public app.
        kwargs["credentials_strategy"] = _browser_strategy(
            client_id, client_secret, self._redirect_url or _SDK_BROWSER_REDIRECT
        )
        # Naming the auth type tells the SDK this is the chosen method, so a DATABRICKS_TOKEN in the environment
        # isn't treated as a second, conflicting one.
        kwargs["auth_type"] = "external-browser"
        try:
            return Config(**{key: value for key, value in kwargs.items() if value is not None})
        except Exception as error:
            raise DatabricksAuthError(
                f"Databricks authentication could not be configured: {_sanitize_sdk_error(error)}"
            ) from error

    @property
    def host(self) -> str:
        """Workspace URL, e.g. ``https://dbc-123.cloud.databricks.com``."""
        host = getattr(self.config(), "host", None)
        if not host:
            raise DatabricksAuthError(
                "Databricks host is not configured. Set DATABRICKS_HOST, pass host=, or select a profile."
            )
        return normalize_host(host)

    def workspace_client(self) -> Any:
        """A ``WorkspaceClient`` on this login, built once and reused."""
        if self._workspace_client is None:
            from databricks.sdk import WorkspaceClient

            with self._lock:
                if self._workspace_client is None:
                    self._workspace_client = WorkspaceClient(config=self.config())
        return self._workspace_client

    def describe(self) -> str:
        """Human-readable auth method, safe to log (never includes secrets)."""
        if self._config is None:
            return "unresolved"
        profile = getattr(self._config, "profile", None)
        return "auth_type=external-browser" + (f", profile={profile}" if profile else "")

    def __copy__(self) -> DatabricksAuth:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> DatabricksAuth:
        return self

    def __repr__(self) -> str:
        return f"DatabricksAuth({self.describe()})"
