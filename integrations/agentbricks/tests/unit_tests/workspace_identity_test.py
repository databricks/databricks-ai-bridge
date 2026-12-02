"""WorkspaceIdentity accepts only a host and workspace id that together name one workspace."""

from types import SimpleNamespace
from typing import Any, cast

import pytest

from databricks_agentbricks.clients.workspace_identity import WorkspaceIdentity


def _client(host: Any, workspace_id: Any) -> Any:
    return cast(
        Any,
        SimpleNamespace(
            host=host,
            workspace_client=SimpleNamespace(config=SimpleNamespace(workspace_id=workspace_id)),
        ),
    )


@pytest.mark.parametrize(
    ("host", "expected"),
    [
        ("https://workspace.example", "https://workspace.example"),
        ("https://workspace.example/", "https://workspace.example"),
        ("https://workspace.example///", "https://workspace.example"),
        ("HTTPS://Workspace.Example/", "https://workspace.example"),
    ],
    ids=["unchanged", "trailing-slash", "repeated-slashes", "mixed-case"],
)
def test_from_dict_normalizes_the_host(host: str, expected: str) -> None:
    assert WorkspaceIdentity.from_dict({"host": host, "workspace_id": "123"}) == WorkspaceIdentity(
        expected, "123"
    )


def test_from_dict_ignores_extra_keys() -> None:
    value = {"host": "https://workspace.example", "workspace_id": "123", "other": 1}

    assert WorkspaceIdentity.from_dict(value) == WorkspaceIdentity(
        "https://workspace.example", "123"
    )


@pytest.mark.parametrize(
    "value",
    [
        None,
        "https://workspace.example",
        ["https://workspace.example", "123"],
        {},
        {"host": "https://workspace.example"},
        {"workspace_id": "123"},
        {"host": "https://workspace.example", "workspace_id": ""},
        {"host": "https://workspace.example", "workspace_id": 123},
        {"host": "https://workspace.example", "workspace_id": None},
        {"host": None, "workspace_id": "123"},
        {"host": 7, "workspace_id": "123"},
        {"host": "", "workspace_id": "123"},
        {"host": "/", "workspace_id": "123"},
        {"host": "unknown", "workspace_id": "123"},
        {"host": "UNKNOWN/", "workspace_id": "123"},
    ],
    ids=[
        "none",
        "string",
        "list",
        "empty-dict",
        "missing-workspace-id",
        "missing-host",
        "empty-workspace-id",
        "int-workspace-id",
        "null-workspace-id",
        "null-host",
        "int-host",
        "empty-host",
        "slash-only-host",
        "unknown-host",
        "unknown-host-mixed-case-trailing-slash",
    ],
)
def test_from_dict_returns_none_for_a_value_that_does_not_name_one_workspace(value: Any) -> None:
    assert WorkspaceIdentity.from_dict(value) is None


def test_from_client_reads_the_host_and_the_configured_workspace_id() -> None:
    assert WorkspaceIdentity.from_client(
        _client("https://Workspace.Example/", "123")
    ) == WorkspaceIdentity("https://workspace.example", "123")


def test_from_client_without_a_configured_workspace_id_returns_none() -> None:
    assert WorkspaceIdentity.from_client(_client("https://workspace.example", None)) is None


@pytest.mark.parametrize(
    "client",
    [
        SimpleNamespace(
            workspace_client=SimpleNamespace(config=SimpleNamespace(workspace_id="123"))
        ),
        SimpleNamespace(host="https://workspace.example"),
        SimpleNamespace(host="https://workspace.example", workspace_client=SimpleNamespace()),
        SimpleNamespace(
            host="https://workspace.example",
            workspace_client=SimpleNamespace(config=SimpleNamespace()),
        ),
    ],
    ids=["no-host", "no-workspace-client", "no-config", "no-workspace-id"],
)
def test_from_client_missing_an_attribute_returns_none(client: Any) -> None:
    assert WorkspaceIdentity.from_client(client) is None
