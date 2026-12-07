"""Send a non-idempotent POST through the Databricks SDK without the SDK replaying it.

The SDK's ``ApiClient.do`` retries a request after a read timeout (before databricks-sdk 0.172), a
dropped connection, an HTTP 503 or an "Unexpected error" response. Each of those can arrive after the
server committed the request, so replaying a session-item pop or append removes or duplicates items.
The SDK sends a request whose ``data`` is a non-seekable stream exactly once (it cannot rewind the
stream to resend it), in every supported version, so the body is passed that way.
"""

from __future__ import annotations

import json
import random
import time
from typing import Any, Iterator

import requests
from databricks.sdk import _base_client
from databricks.sdk.errors import TooManyRequests
from urllib3.exceptions import ConnectTimeoutError, MaxRetryError

# The SDK's own body serializer (datetimes, Enums, SDK and protobuf values), so items it accepted
# before still serialize; plain JSON where an SDK version doesn't have it.
_json_default = getattr(_base_client, "_json_default", None)

# The SDK's own default retry budget, used when the client doesn't expose its configured one.
_DEFAULT_RETRY_TIMEOUT_S = 300


class _SingleUseBody:
    """A JSON body the SDK treats as a non-seekable stream; the length keeps it un-chunked."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload

    def __iter__(self) -> Iterator[bytes]:
        yield self._payload

    def __len__(self) -> int:
        return len(self._payload)


def _never_sent(exc: BaseException) -> bool:
    """Whether the request failed before reaching the server (refused, DNS, connect timeout)."""
    if isinstance(exc, requests.ConnectTimeout):
        return True
    if not isinstance(exc, requests.ConnectionError) or not exc.args:
        return False
    # requests wraps a failed connect as MaxRetryError(reason=NewConnectionError, a
    # ConnectTimeoutError); a reset after the request was sent is a ProtocolError instead.
    cause = exc.args[0]
    return isinstance(cause, MaxRetryError) and isinstance(cause.reason, ConnectTimeoutError)


def post_without_replay(api_client: Any, path: str, body: dict[str, Any]) -> Any:
    """POST ``body`` to ``path`` once; a lost response raises instead of being resent.

    Only failures where the server did no work are retried: a 429 (it rejected the request) and a
    connection that never opened. They are retried within the SDK's configured retry budget, as
    the SDK would.
    """
    payload = json.dumps(body, allow_nan=False, default=_json_default).encode("utf-8")
    budget = getattr(getattr(api_client, "_api_client", None), "_retry_timeout_seconds", None)
    deadline = time.monotonic() + (budget or _DEFAULT_RETRY_TIMEOUT_S)
    attempt = 1
    while True:
        try:
            return api_client.do(
                "POST",
                path,
                headers={"Content-Type": "application/json"},
                data=_SingleUseBody(payload),
            )
        except Exception as exc:
            # The SDK sets retry_after_secs only from a 429 or 503 response; a TooManyRequests
            # mapped from an error code on another status is not a throttle.
            if isinstance(exc, TooManyRequests) and exc.retry_after_secs is not None:
                wait = exc.retry_after_secs
            elif _never_sent(exc):
                wait = min(10, attempt)
            else:
                raise
            if time.monotonic() + wait >= deadline:
                raise
            time.sleep(wait + random.random())
            attempt += 1
