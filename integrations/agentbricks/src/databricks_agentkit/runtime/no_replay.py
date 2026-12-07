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

from databricks.sdk.errors import TooManyRequests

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


def post_without_replay(api_client: Any, path: str, body: dict[str, Any]) -> Any:
    """POST ``body`` to ``path`` once; a lost response raises instead of being resent.

    Only a 429 is retried: the server rejected it before doing any work, so resending can't apply
    the request twice. It is retried within the SDK's configured retry budget, as the SDK would.
    """
    payload = json.dumps(body, allow_nan=False).encode("utf-8")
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
        except TooManyRequests as exc:
            wait = exc.retry_after_secs if exc.retry_after_secs is not None else min(10, attempt)
            if time.monotonic() + wait >= deadline:
                raise
            time.sleep(wait + random.random())
            attempt += 1
