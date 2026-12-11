"""Construct Databricks SDK clients with workspace routing when required."""

from __future__ import annotations

import inspect
import os
import random
from typing import Any

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors.platform import TooManyRequests
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError


def workspace_headers() -> dict[str, str]:
    """Return headers required to route an account-host request to its workspace."""
    workspace_id = os.getenv("DATABRICKS_WORKSPACE_ID", "").strip()
    return {"X-Databricks-Org-Id": workspace_id} if workspace_id else {}


def workspace_client() -> WorkspaceClient:
    """Return the environment-authenticated client for the active workspace.

    ``databricks apps run-local`` can authenticate through an account-level vanity host while
    exposing the target workspace through ``DATABRICKS_WORKSPACE_ID``. The SDK needs the same
    routing header as the Databricks CLI for those profiles. Ordinary workspace hosts and deployed
    Apps continue to use the SDK's default authentication chain.
    """
    headers = workspace_headers()
    if not headers:
        return WorkspaceClient()
    return WorkspaceClient(custom_headers=headers)


class PostMayHaveAppliedError(TimeoutError):
    """A POST that failed after it was sent and was not resent, since it may have been applied."""


def post_once(api_client: Any, path: str, *, body: dict[str, Any]) -> dict[str, Any]:
    """POST a non-idempotent call once, outside the SDK's retry loop.

    ``ApiClient.do`` replays a POST whose connection drops (every SDK version) or times out (SDK
    before 0.172). A call that committed before its response was lost would then run twice, so this
    sends the request through the transport beneath that loop. Only failures where the server did no
    work are retried, within the client's configured retry budget as the SDK would: a 429 after its
    Retry-After delay, and a request that was never sent (connection refused, DNS, connect timeout,
    credentials timing out). Errors still surface as the SDK's own exceptions, except that an error
    the SDK would have retried raises the built-in ``TimeoutError`` (chaining it), as the SDK does
    once its retries run out, so callers catching that still do. When that request was sent, it is
    ``PostMayHaveAppliedError``, a ``TimeoutError`` subclass.
    """
    transport = api_client._api_client
    headers = {**api_client._cfg._custom_headers, "User-Agent": transport._user_agent_base}
    url = f"{api_client._cfg.host}{path}"
    clock = transport._clock
    budget_s = transport._retry_timeout_seconds
    deadline = clock.time() + budget_s
    attempt = 1
    while True:
        try:
            response = transport._perform("POST", url, headers=headers, body=body)
        except Exception as err:  # noqa: BLE001 - retried only when the server did no work
            retry_after = getattr(err, "retry_after_secs", None)
            if isinstance(err, TooManyRequests) and retry_after is not None:
                wait = retry_after
            elif _never_sent(err):
                wait = min(10, attempt)
            elif retry_after is not None or _sdk_retries(transport, err):
                raise PostMayHaveAppliedError(
                    f"POST {path} not resent, since it may have been applied"
                ) from err
            else:
                raise
            wait += random.random()
            if clock.time() + wait >= deadline:
                raise TimeoutError(f"Timed out after {budget_s}s retrying POST {path}") from err
            clock.sleep(wait)
            attempt += 1
            continue
        return (response.json() if response.content else None) or {}


def _never_sent(err: BaseException) -> bool:
    """Whether the request failed before reaching the server, so resending it cannot apply it twice."""
    # The SDK marks a credentials request that timed out while this request was being prepared.
    if getattr(err, "_databricks_request_not_sent", False) or isinstance(
        err, requests.ConnectTimeout
    ):
        return True
    if not isinstance(err, requests.ConnectionError) or not err.args:
        return False
    # requests wraps a failed connect as MaxRetryError(reason=ConnectTimeoutError, which
    # NewConnectionError and NameResolutionError subclass); a reset after sending is a ProtocolError.
    cause = err.args[0]
    return isinstance(cause, MaxRetryError) and isinstance(cause.reason, ConnectTimeoutError)


def _sdk_retries(transport: Any, err: Exception) -> bool:
    is_retryable = transport._is_retryable
    # SDK 0.172 added the method, so it can decline to retry a POST that timed out.
    if "method" in inspect.signature(is_retryable).parameters:
        return bool(is_retryable(err, method="POST"))
    return bool(is_retryable(err))
