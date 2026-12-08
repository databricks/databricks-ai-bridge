"""Construct Databricks SDK clients with workspace routing when required."""

from __future__ import annotations

import inspect
import os
import time
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors.platform import TooManyRequests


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


# Only a 429 is known not to have run. The SDK also sets retry_after_secs on 503s, and a 503 can follow a
# call the server already applied, so those are not retried.
_MAX_THROTTLE_ATTEMPTS = 3
_MAX_THROTTLE_SLEEP_S = 10


def post_once(api_client: Any, path: str, *, body: dict[str, Any]) -> dict[str, Any]:
    """POST a non-idempotent call once, outside the SDK's retry loop.

    ``ApiClient.do`` replays a POST whose connection drops (every SDK version) or times out (SDK
    before 0.172). A call that committed before its response was lost would then run twice, so this
    sends the request through the transport beneath that loop. Errors still surface as the SDK's own
    exceptions, except that an error the SDK would have retried raises the built-in ``TimeoutError``
    (chaining it) as the SDK does once its retries run out, so callers catching that still do. A 429
    is retried after its Retry-After delay, since the server did not run it.
    """
    transport = api_client._api_client
    headers = {**api_client._cfg._custom_headers, "User-Agent": transport._user_agent_base}
    url = f"{api_client._cfg.host}{path}"
    for attempt in range(1, _MAX_THROTTLE_ATTEMPTS + 1):
        try:
            response = transport._perform("POST", url, headers=headers, body=body)
        except Exception as err:  # noqa: BLE001 - only throttling is retried; everything else re-raises
            retry_after = getattr(err, "retry_after_secs", None)
            if isinstance(err, TooManyRequests) and retry_after is not None:
                if attempt < _MAX_THROTTLE_ATTEMPTS:
                    time.sleep(min(retry_after, _MAX_THROTTLE_SLEEP_S))
                    continue
            if retry_after is not None or _sdk_retries(transport, err):
                raise TimeoutError(
                    f"POST {path} not resent, since it may have been applied"
                ) from err
            raise
        return (response.json() if response.content else None) or {}
    raise AssertionError("unreachable")


def _sdk_retries(transport: Any, err: Exception) -> bool:
    is_retryable = transport._is_retryable
    # SDK 0.172 added the method, so it can decline to retry a POST that timed out.
    if "method" in inspect.signature(is_retryable).parameters:
        return bool(is_retryable(err, method="POST"))
    return bool(is_retryable(err))
