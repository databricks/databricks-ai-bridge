"""Unit tests for the shared MCP auth helpers: error classification and client resolution."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from databricks.sdk.errors import PermissionDenied, Unauthenticated

from databricks_agentkit.runtime.auth import AuthError
from databricks_agentkit.runtime.mcp_auth import (
    mcp_auth_error,
    mcp_tool_error,
    resolve_mcp_workspace_client,
)

DENIED = ("MCP_PERMISSION_DENIED", 403, "MCP permission denied.")
INVALID = ("MCP_USER_AUTHORIZATION_INVALID", 401, "MCP authorization was rejected.")


class StatusError(Exception):
    def __init__(self, status_code=None, response_status=None, rpc_code=None):
        super().__init__("upstream body with secret")
        self.status_code = status_code
        if response_status is not None:
            self.response = SimpleNamespace(status_code=response_status)
        if rpc_code is not None:
            self.error = SimpleNamespace(code=rpc_code)


class Group(Exception):
    """Carries nested errors the way ExceptionGroup does, on every supported Python."""

    def __init__(self, *exceptions):
        super().__init__("group")
        self.exceptions = exceptions


def chained(outer: BaseException, *, cause=None, context=None) -> BaseException:
    outer.__cause__ = cause
    outer.__context__ = context
    return outer


def summary(error: AuthError | None):
    assert error is not None
    return error.code, error.status_code, str(error)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (PermissionError("secret"), DENIED),
        (PermissionDenied("secret"), DENIED),
        (StatusError(status_code=403), DENIED),
        (StatusError(response_status=403), DENIED),
        (Unauthenticated("secret"), INVALID),
        (StatusError(status_code=401), INVALID),
        (StatusError(response_status=401), INVALID),
        (
            StatusError(rpc_code=-32042),
            (
                "MCP_AUTHORIZATION_REQUIRED",
                401,
                "Authorize the configured service in Databricks before retrying.",
            ),
        ),
    ],
    ids=[
        "PermissionError",
        "sdk-PermissionDenied",
        "status_code-403",
        "response-403",
        "sdk-Unauthenticated",
        "status_code-401",
        "response-401",
        "jsonrpc-32042",
    ],
)
def test_auth_error_classifies_the_failure_without_upstream_detail(error, expected):
    classified = mcp_auth_error(error, "search")

    assert summary(classified) == expected
    assert classified is not None and classified.integration_id == "search"
    assert "secret" not in str(classified)


@pytest.mark.parametrize(
    "nesting",
    ["cause", "context", "group"],
)
def test_auth_error_finds_a_nested_failure(nesting):
    inner = StatusError(status_code=401)
    outer = RuntimeError("wrapper with secret")
    if nesting == "group":
        outer = Group(RuntimeError("other"), inner)
    else:
        chained(outer, **{nesting: inner})

    assert summary(mcp_auth_error(outer, "search")) == INVALID


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("secret"),
        StatusError(status_code=500),
        StatusError(response_status=404),
        StatusError(rpc_code=-32000),
    ],
    ids=["plain", "status-500", "response-404", "jsonrpc-other"],
)
def test_auth_error_returns_none_for_an_unclassified_failure(error):
    assert mcp_auth_error(error, "search") is None


def test_auth_error_stops_on_a_cyclic_chain():
    first = RuntimeError("first")
    second = RuntimeError("second")
    chained(first, cause=second)
    chained(second, context=first)
    looped = Group(RuntimeError("looped"))
    looped.exceptions[0].__cause__ = looped

    assert mcp_auth_error(first, "search") is None
    assert mcp_auth_error(looped, "search") is None


def test_auth_error_finds_a_failure_behind_a_cycle():
    first = RuntimeError("first")
    second = RuntimeError("second")
    chained(first, cause=second, context=PermissionError("secret"))
    chained(second, cause=first)

    assert summary(mcp_auth_error(first, "search")) == DENIED


def test_auth_error_keeps_an_auth_error_that_names_its_integration():
    error = AuthError("MCP_USER_AUTHORIZATION_MISSING", "Missing.", 401, "other")

    assert mcp_auth_error(error, "search") is error


def test_auth_error_stamps_the_integration_on_an_auth_error_without_one():
    error = AuthError("MCP_TOOL_FAILED", "Tool failed.", 502)

    stamped = mcp_auth_error(chained(RuntimeError("wrapper"), cause=error), "search")

    assert stamped is not None and stamped is not error
    assert (stamped.code, stamped.status_code, str(stamped), stamped.integration_id) == (
        "MCP_TOOL_FAILED",
        502,
        "Tool failed.",
        "search",
    )
    assert error.integration_id is None


@pytest.mark.parametrize(
    ("structured", "expected"),
    [
        ({"error": {"code": 403}}, DENIED),
        ({"error": {"code": "PERMISSION_DENIED"}}, DENIED),
        ({"error": {"code": "MCP_PERMISSION_DENIED"}}, DENIED),
        ({"error": {"code": 401}}, INVALID),
        ({"error": {"code": "UNAUTHENTICATED"}}, INVALID),
        ({"error": {"code": "MCP_USER_AUTHORIZATION_INVALID"}}, INVALID),
        (
            {"error": {"code": -32042}},
            ("MCP_AUTHORIZATION_REQUIRED", 401, "Authorize the configured service in Databricks."),
        ),
        ({"error": {"error_code": "UNAUTHENTICATED"}}, INVALID),
        ({"code": "PERMISSION_DENIED", "message": "top-level"}, DENIED),
    ],
    ids=[
        "403",
        "PERMISSION_DENIED",
        "MCP_PERMISSION_DENIED",
        "401",
        "UNAUTHENTICATED",
        "MCP_USER_AUTHORIZATION_INVALID",
        "jsonrpc-32042",
        "error_code-key",
        "top-level-code",
    ],
)
def test_tool_error_classifies_a_structured_auth_failure(structured, expected):
    result = SimpleNamespace(isError=True, structuredContent=structured)

    classified = mcp_tool_error(result, "search")

    assert summary(classified) == expected
    assert classified is not None and classified.integration_id == "search"


@pytest.mark.parametrize(
    "result",
    [
        SimpleNamespace(isError=True, structuredContent={"error": {"code": "PYTHON_ERROR"}}),
        SimpleNamespace(isError=True, structuredContent={"error": "PERMISSION_DENIED"}),
        SimpleNamespace(isError=True, structuredContent={"error": {}}),
        SimpleNamespace(isError=True, structuredContent="PERMISSION_DENIED"),
        SimpleNamespace(isError=True, structuredContent=["PERMISSION_DENIED"]),
        SimpleNamespace(isError=True, structuredContent=None),
        SimpleNamespace(isError=False),
    ],
    ids=[
        "other-code",
        "error-not-a-dict",
        "no-code",
        "string-content",
        "list-content",
        "none-content",
        "no-structured-content",
    ],
)
def test_tool_error_returns_none_for_other_results(result):
    assert mcp_tool_error(result, "search") is None


@pytest.fixture
def deployed(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_NAME", "my-agent")


@pytest.fixture
def local(monkeypatch):
    monkeypatch.delenv("DATABRICKS_APP_NAME", raising=False)


@pytest.mark.parametrize("environment", ["local", "deployed"])
@pytest.mark.parametrize("mode", ["user", "app"])
def test_resolver_supplies_the_client_for_the_binding_mode(request, environment, mode):
    request.getfixturevalue(environment)
    client = object()
    resolver = Mock(return_value=client)
    default_client = Mock()

    assert resolve_mcp_workspace_client(mode, "search", resolver, default_client) is client
    resolver.assert_called_once_with(mode)
    default_client.assert_not_called()


@pytest.mark.parametrize(
    ("environment", "mode"),
    [("local", "user"), ("local", "app"), ("local", None), ("deployed", "app"), ("deployed", None)],
)
def test_without_a_resolver_the_default_client_is_used(request, environment, mode):
    request.getfixturevalue(environment)
    client = object()

    assert resolve_mcp_workspace_client(mode, "search", None, Mock(return_value=client)) is client


def test_deployed_user_binding_without_a_resolver_fails_closed(deployed):
    default_client = Mock()

    with pytest.raises(AuthError) as raised:
        resolve_mcp_workspace_client("user", "search", None, default_client)

    assert (raised.value.code, raised.value.status_code, raised.value.integration_id) == (
        "MCP_USER_AUTHORIZATION_MISSING",
        401,
        "search",
    )
    default_client.assert_not_called()


@pytest.mark.parametrize("failing", ["resolver", "default_client"])
def test_a_non_auth_client_failure_becomes_a_generic_configuration_error(local, failing):
    boom = Mock(side_effect=RuntimeError("upstream body with secret"))
    resolver = boom if failing == "resolver" else None
    default_client = boom if failing == "default_client" else Mock()

    with pytest.raises(AuthError) as raised:
        resolve_mcp_workspace_client("app", "search", resolver, default_client)

    error = raised.value
    assert (error.code, error.status_code, error.integration_id, str(error)) == (
        "MCP_CLIENT_CONFIGURATION_FAILED",
        500,
        "search",
        "Could not configure the MCP client.",
    )
    # Raised `from None`, so the upstream exception is not shown in tracebacks.
    assert error.__suppress_context__
    # `from error` also suppresses the context, so only this catches the upstream error as cause.
    assert error.__cause__ is None


def test_an_auth_client_failure_is_classified(local):
    resolver = Mock(side_effect=PermissionDenied("secret"))

    with pytest.raises(AuthError) as raised:
        resolve_mcp_workspace_client("user", "search", resolver, Mock())

    assert summary(raised.value) == DENIED
    assert raised.value.integration_id == "search"
    assert raised.value.__suppress_context__
