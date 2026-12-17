"""Construct Databricks SDK clients with workspace routing when required."""

from __future__ import annotations

import inspect
import logging
import os
import random
from dataclasses import dataclass
from typing import Any, Callable

import requests
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors.platform import TooManyRequests
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError, ProxyError

logger = logging.getLogger(__name__)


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


def post_once(api_client: Any, path: str, *, body: dict[str, Any]) -> dict[str, Any]:
    """POST a non-idempotent call once, outside the SDK's retry loop.

    ``ApiClient.do`` replays a POST whose connection drops (every SDK version) or times out (SDK
    before 0.172). A call that committed before its response was lost would then run twice, so this
    sends the request through the transport beneath that loop. Only failures where the server did no
    work are retried, within the client's configured retry budget as the SDK would: a 429 after its
    Retry-After delay, and a request that was never sent (connection refused, DNS or connect
    timeout, to the host or its proxy, credentials timing out). Errors still surface as the SDK's
    own exceptions, except that an error the SDK would have retried raises the built-in
    ``TimeoutError`` (chaining it), as the SDK does once its retries run out, so callers catching
    that still do.

    The transport is private SDK API. An SDK version without it sends through ``ApiClient.do``
    instead, with its retries, and logs a warning once.
    """
    transport = _resolve_transport(api_client, path)
    if transport is None:
        return api_client.do("POST", path, body=body) or {}
    clock = transport.clock
    deadline = clock.time() + transport.budget_s
    attempt = 1
    while True:
        try:
            response = transport.perform(
                "POST", transport.url, headers=transport.headers, body=body
            )
        except Exception as err:  # noqa: BLE001 - retried only when the server did no work
            retry_after = getattr(err, "retry_after_secs", None)
            if isinstance(err, TooManyRequests) and retry_after is not None:
                wait = retry_after
            elif _never_sent(err):
                wait = min(10, attempt)
            elif retry_after is not None or transport.sdk_retries(err):
                raise TimeoutError(
                    f"POST {path} not resent, since it may have been applied"
                ) from err
            else:
                raise
            wait += random.random()
            if clock.time() + wait >= deadline:
                raise TimeoutError(
                    f"Timed out after {transport.budget_s}s retrying POST {path}"
                ) from err
            clock.sleep(wait)
            attempt += 1
            continue
        return (response.json() if response.content else None) or {}


@dataclass(frozen=True)
class _Transport:
    perform: Callable[..., Any]
    url: str
    headers: dict[str, str]
    clock: Any
    budget_s: float
    sdk_retries: Callable[[Exception], bool]


_fallback_warned = False


def _resolve_transport(api_client: Any, path: str) -> _Transport | None:
    """Look up the SDK internals ``post_once`` needs, or None when this SDK version lacks them.

    Everything is resolved before the first send: a lookup failing after an attempt went out would
    leave no safe way to finish the call.
    """
    global _fallback_warned
    try:
        cfg = api_client._cfg
        base = api_client._api_client
        headers = {**cfg._custom_headers, "User-Agent": base._user_agent_base}
        url = f"{cfg.host}{path}"
        perform = base._perform
        inspect.signature(perform).bind("POST", url, headers=headers, body={})
        clock = base._clock
        if not (callable(clock.time) and callable(clock.sleep)):
            raise TypeError("the SDK clock has no time() or sleep()")
        budget_s = float(base._retry_timeout_seconds)
        is_retryable = base._is_retryable
        signature = inspect.signature(is_retryable)
        # SDK 0.172 added the method, so it can decline to retry a POST that timed out.
        if "method" in signature.parameters:
            signature.bind(Exception(), method="POST")

            def sdk_retries(err: Exception) -> bool:
                return bool(is_retryable(err, method="POST"))
        else:
            signature.bind(Exception())

            def sdk_retries(err: Exception) -> bool:
                return bool(is_retryable(err))
    except (AttributeError, TypeError, ValueError) as err:
        if not _fallback_warned:
            _fallback_warned = True
            logger.warning(
                "This databricks-sdk version lacks the internals needed to send session-item "
                "POSTs once (%s); sending them through ApiClient.do, whose retries may resend "
                "a call that was already applied",
                err,
            )
        return None
    return _Transport(perform, url, headers, clock, budget_s, sdk_retries)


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
    if not isinstance(cause, MaxRetryError):
        return False
    reason = cause.reason
    # Through a proxy the reason is a ProxyError. urllib3 1.26 also gives one for a reset after
    # sending, so only a failed connect inside it counts.
    if isinstance(reason, ProxyError):
        reason = reason.original_error
    return isinstance(reason, ConnectTimeoutError)
