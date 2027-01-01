"""Tests for reusing Databricks sign-in work across SDK and MLflow clients."""

from __future__ import annotations

import os
import sys
import types
from datetime import datetime, timedelta

import pytest
from databricks.sdk import config as sdk_config
from databricks.sdk import credentials_provider, oauth

from databricks_agentbricks.clients import sdk_session_cache


@pytest.fixture
def cli_tokens(monkeypatch: pytest.MonkeyPatch):
    """Patch the CLI token source for one test; record every CLI command it runs."""
    source = credentials_provider.DatabricksCliTokenSource
    # Start from the SDK's own method: an earlier test in this process may have installed the cache.
    original = source.refresh
    while hasattr(original, "__wrapped__"):
        original = original.__wrapped__
    monkeypatch.setattr(source, "refresh", original)
    monkeypatch.setattr(sdk_session_cache, "_tokens", {})
    commands: list[list[str]] = []
    lifetimes: dict[bool, timedelta] = {False: timedelta(hours=1), True: timedelta(hours=1)}

    def run(self, command):
        commands.append(list(command))
        forced = "--force-refresh" in command
        return oauth.Token(
            access_token=f"token-{len(commands)}",
            token_type="Bearer",
            expiry=datetime.now() + lifetimes[forced],
        )

    monkeypatch.setattr(source, "_exec_cli_command", run)
    sdk_session_cache._cache_cli_tokens()

    def make_source():
        instance = object.__new__(source)
        instance._cmd = ["databricks", "auth", "token", "--profile", "p", "--force-refresh"]
        instance._requested_scopes = None
        return instance

    return types.SimpleNamespace(commands=commands, lifetimes=lifetimes, make_source=make_source)


def test_cli_token_reads_the_cli_cache_once_and_is_shared_by_later_clients(cli_tokens):
    first = cli_tokens.make_source().refresh()
    second = cli_tokens.make_source().refresh()

    assert first is second
    # One read of the CLI's own cache, without forcing a network refresh.
    assert cli_tokens.commands == [["databricks", "auth", "token", "--profile", "p"]]


def test_cli_token_close_to_expiry_forces_a_refresh(cli_tokens):
    cli_tokens.lifetimes[False] = timedelta(minutes=1)

    token = cli_tokens.make_source().refresh()

    assert cli_tokens.commands[-1][-1] == "--force-refresh"
    assert token.access_token == "token-2"


def test_shared_token_near_expiry_is_refreshed_instead_of_reused(cli_tokens):
    cli_tokens.make_source().refresh()
    key = tuple(cli_tokens.commands[0])
    sdk_session_cache._tokens[key].expiry = datetime.now() + timedelta(minutes=2)

    cli_tokens.make_source().refresh()

    assert cli_tokens.commands[-1][-1] == "--force-refresh"


@pytest.fixture
def host_metadata(monkeypatch: pytest.MonkeyPatch, tmp_path):
    monkeypatch.setenv("AGENTBRICKS_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(sdk_session_cache, "_host_metadata", {})
    fetched: list[str] = []

    def fetch(host, *args, **kwargs):
        fetched.append(host)
        return oauth.HostMetadata(oidc_endpoint="https://h/oidc", workspace_id="123")

    monkeypatch.setattr(sdk_config, "get_host_metadata", fetch)
    sdk_session_cache._cache_host_metadata()
    return fetched


def test_host_metadata_is_fetched_once_and_then_read_from_a_private_file(host_metadata, tmp_path):
    first = sdk_config.get_host_metadata("https://h")
    sdk_session_cache._host_metadata.clear()  # A later process starts with an empty memory cache.
    second = sdk_config.get_host_metadata("https://h/")

    assert host_metadata == ["https://h"]
    assert second.as_dict() == first.as_dict()
    (stored,) = list((tmp_path / "cache" / "host-metadata").iterdir())
    assert stored.stat().st_mode & 0o777 == 0o600


def test_expired_host_metadata_is_fetched_again(host_metadata, monkeypatch: pytest.MonkeyPatch):
    sdk_config.get_host_metadata("https://h")
    sdk_session_cache._host_metadata.clear()
    monkeypatch.setattr(sdk_session_cache, "_HOST_METADATA_TTL_S", -1)

    sdk_config.get_host_metadata("https://h")

    assert host_metadata == ["https://h", "https://h"]


def test_mlflow_host_credentials_are_built_once_per_uri_everywhere_mlflow_imported_them(
    monkeypatch: pytest.MonkeyPatch,
):
    from mlflow.utils import databricks_utils

    built: list[str | None] = []

    def build(server_uri=None):
        built.append(server_uri)
        return object()

    consumer = types.ModuleType("mlflow._agentbricks_test_consumer")
    consumer.get_databricks_host_creds = build  # ty: ignore[unresolved-attribute]
    monkeypatch.setitem(sys.modules, consumer.__name__, consumer)
    monkeypatch.setattr(databricks_utils, "get_databricks_host_creds", build)

    sdk_session_cache._cache_mlflow_host_creds()

    assert databricks_utils.get_databricks_host_creds(
        "databricks://p"
    ) is consumer.get_databricks_host_creds("databricks://p")
    assert built == ["databricks://p"]


def test_install_never_imports_mlflow(monkeypatch: pytest.MonkeyPatch):
    import subprocess

    script = (
        "import sys\n"
        "from databricks_agentbricks.clients import sdk_session_cache\n"
        "sdk_session_cache.install()\n"
        "assert 'mlflow' not in sys.modules\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, env=os.environ
    )

    assert result.returncode == 0, result.stderr
