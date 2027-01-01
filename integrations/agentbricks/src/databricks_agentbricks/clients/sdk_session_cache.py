"""Reuse Databricks sign-in work that MLflow and the Databricks SDK repeat for every client.

With a `databricks auth login` (OAuth) profile, every new SDK `Config` runs
`databricks auth token --force-refresh`, a real token refresh over the network, and fetches the
host's `/.well-known/databricks-config`. MLflow builds a new `WorkspaceClient` each time it asks
for host credentials, which is once per REST call, so one `agentbricks eval` run signed in about
67 times and spent most of its time doing so. `install()` makes the rest of the process reuse
that work:

- MLflow's host credentials are built once per tracking URI.
- CLI tokens are shared by every SDK `Config` for the same CLI command, and the CLI's own token
  cache is read before forcing a refresh. A token is reused only while it has more than
  `_MIN_TOKEN_LIFETIME` left, so a forced refresh still runs when one is due.
- Host metadata, which is public discovery data and holds no credentials, is cached in memory and
  in a private file for `_HOST_METADATA_TTL_S`.

Each patch checks the internals it relies on and is skipped if a release changes them. The
credential cache lives for the process only, so install it in short-lived commands.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import pathlib
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

_FORCE_REFRESH = "--force-refresh"
_MIN_TOKEN_LIFETIME = timedelta(minutes=5)
_HOST_METADATA_TTL_S = 24 * 60 * 60

_lock = threading.Lock()
_installed: set[str] = set()
_tokens: dict[tuple[str, ...], Any] = {}
_host_metadata: dict[str, Any] = {}


def install() -> None:
    """Install the caches. Safe to call repeatedly.

    Call it after importing MLflow and before creating MLflow clients: MLflow's tracking stores
    capture `get_databricks_host_creds` when they are created. It never imports MLflow itself.
    """
    _install_once("host_metadata", _cache_host_metadata)
    _install_once("cli_tokens", _cache_cli_tokens)
    if "mlflow" in sys.modules:
        _install_once("mlflow_host_creds", _cache_mlflow_host_creds)


def _install_once(name: str, patch) -> None:
    with _lock:
        if name in _installed:
            return
        _installed.add(name)
    try:
        patch()
    except (ImportError, AttributeError, TypeError):
        # An SDK or MLflow release moved what this patch relies on; keep the library's behavior.
        pass


def _token_lifetime(token: Any) -> timedelta:
    expiry = getattr(token, "expiry", None)
    if not isinstance(expiry, datetime):
        return timedelta(0)
    return expiry - datetime.now(tz=expiry.tzinfo)


def _cache_cli_tokens() -> None:
    from databricks.sdk import credentials_provider

    source = credentials_provider.DatabricksCliTokenSource
    original_refresh = source.refresh
    if not hasattr(source, "_exec_cli_command"):
        return

    @functools.wraps(original_refresh)
    def refresh(self):
        command = getattr(self, "_cmd", None)
        if not isinstance(command, list):
            return original_refresh(self)
        key = tuple(arg for arg in command if arg != _FORCE_REFRESH)
        with _lock:
            cached = _tokens.get(key)
        if cached is not None and _token_lifetime(cached) > _MIN_TOKEN_LIFETIME:
            return cached
        token = None
        if _FORCE_REFRESH in command and cached is None:
            # The CLI's cache holds the token from the last refresh; use it while it is fresh.
            try:
                token = self._exec_cli_command(list(key))
            except (OSError, ValueError):
                token = None
            if token is not None and _token_lifetime(token) <= _MIN_TOKEN_LIFETIME:
                token = None
            if token is not None and getattr(self, "_requested_scopes", None):
                self._validate_token_scopes(token)
        if token is None:
            token = original_refresh(self)
        with _lock:
            _tokens[key] = token
        return token

    source.refresh = refresh  # ty: ignore[invalid-assignment]


def _cache_file(kind: str, host: str) -> pathlib.Path:
    base = os.environ.get("AGENTBRICKS_CONFIG_HOME")
    root = pathlib.Path(base) if base else pathlib.Path.home() / ".agentbricks"
    digest = hashlib.sha256(host.encode("utf-8")).hexdigest()[:32]
    return root / "cache" / kind / f"{digest}.json"


def _read_cached(kind: str, host: str) -> Any | None:
    try:
        record = json.loads(_cache_file(kind, host).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(record, dict) or record.get("host") != host:
        return None
    if time.time() - float(record.get("fetched_at", 0)) > _HOST_METADATA_TTL_S:
        return None
    return record.get("value")


def _write_cached(kind: str, host: str, value: Any) -> None:
    path = _cache_file(kind, host)
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        descriptor = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            json.dump({"host": host, "fetched_at": time.time(), "value": value}, output)
        os.replace(temporary, path)
    except OSError:
        pass


def cached_host_value(kind: str, host: str, fetch: Callable[[], str | None]) -> str | None:
    """A public, per-host value such as the workspace ID, cached in a private file.

    `fetch` runs on a miss; a `None` result is not cached, so the next command tries again.
    """
    key = str(host).rstrip("/")
    stored = _read_cached(kind, key)
    if isinstance(stored, str):
        return stored
    value = fetch()
    if value is not None:
        _write_cached(kind, key, value)
    return value


def _cache_host_metadata() -> None:
    from databricks.sdk import config as sdk_config
    from databricks.sdk import oauth

    original = sdk_config.get_host_metadata
    if not hasattr(oauth.HostMetadata, "from_dict") or not hasattr(oauth.HostMetadata, "as_dict"):
        return

    @functools.wraps(original)
    def get_host_metadata(host, *args, **kwargs):
        key = str(host).rstrip("/")
        with _lock:
            cached = _host_metadata.get(key)
        if cached is not None:
            return cached
        stored = _read_cached("host-metadata", key)
        if isinstance(stored, dict):
            try:
                metadata = oauth.HostMetadata.from_dict(stored)
            except (TypeError, ValueError, KeyError):
                metadata = None
            if metadata is not None:
                with _lock:
                    _host_metadata[key] = metadata
                return metadata
        metadata = original(host, *args, **kwargs)
        with _lock:
            _host_metadata[key] = metadata
        _write_cached("host-metadata", key, metadata.as_dict())
        return metadata

    sdk_config.get_host_metadata = get_host_metadata  # ty: ignore[invalid-assignment]


def _cache_mlflow_host_creds() -> None:
    from mlflow.utils import databricks_utils

    original = databricks_utils.get_databricks_host_creds
    if getattr(original, "__agentbricks_cached__", False):
        return
    cached = functools.lru_cache(maxsize=16)(original)
    cached.__agentbricks_cached__ = True  # ty: ignore[unresolved-attribute]
    # MLflow modules import the function by name, so rebind those names as well.
    for module in list(sys.modules.values()):
        name = getattr(module, "__name__", "")
        if (name == "mlflow" or name.startswith("mlflow.")) and getattr(
            module, "get_databricks_host_creds", None
        ) is original:
            module.get_databricks_host_creds = cached  # ty: ignore[unresolved-attribute]
