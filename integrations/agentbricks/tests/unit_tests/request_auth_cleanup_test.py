"""DurableAgentServer's release of request-user credentials held for queued invocations.

The server keeps each admitted request's credentials until its own worker runs the invocation. The
cleanup loop drops them once that can no longer happen, and lifespan exit drops whatever is left.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from databricks_agentkit import DurableAgentServer
from databricks_agentkit.runtime.auth import InvocationAuthPolicy, RequestAuthContext
from databricks_agentkit.runtime.store import InMemoryRuntimeStore
from databricks_agentkit.runtime.types import Invocation, InvocationStatus

WORKER = "worker-a"


class StopLoop(BaseException):
    """Ends the cleanup loop at its sleep; BaseException so no handler in the loop can catch it."""


class ScriptedStore(InMemoryRuntimeStore):
    """An in-memory store whose reads can fail or run a side effect before answering."""

    def __init__(self) -> None:
        super().__init__()
        self.worker_id = WORKER
        self.reads: list[str | None] = []
        self.before_read = None

    async def get(self, invocation_id=None, session_id=None):
        self.reads.append(invocation_id)
        if self.before_read is not None:
            self.before_read(invocation_id)
        return await super().get(invocation_id, session_id)


@pytest.fixture
def deployed(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_NAME", "auth-test")
    monkeypatch.setenv("DATABRICKS_HOST", "https://workspace.example")


@pytest.fixture
def passes(monkeypatch):
    """Run the cleanup loop for a set number of passes, recording each wait instead of sleeping."""
    delays: list[float] = []
    budget = {"passes": 1}

    async def fake_sleep(delay, *args, **kwargs):
        delays.append(delay)
        if len(delays) >= budget["passes"]:
            raise StopLoop

    monkeypatch.setattr(asyncio, "sleep", fake_sleep)

    async def run(app: DurableAgentServer, count: int = 1) -> list[float]:
        delays.clear()
        budget["passes"] = count
        with pytest.raises(StopLoop):
            await app._cleanup_request_auth_loop()
        return list(delays)

    return run


def make_app(store: InMemoryRuntimeStore) -> DurableAgentServer:
    app = DurableAgentServer(
        runtime_store=store, auth_policy=InvocationAuthPolicy(user_required=True)
    )

    async def handler(value, context):
        return value

    app.invoke(handler)
    return app


def hold(
    app: DurableAgentServer, invocation_id: str, *, pending: bool = True
) -> RequestAuthContext:
    request_auth = RequestAuthContext.from_headers(
        {"x-forwarded-user": "user-a", "x-forwarded-access-token": f"token-{invocation_id}"}
    )
    app._request_auth[invocation_id] = request_auth
    if pending:
        app._pending_auth_invocations.add(invocation_id)
    return request_auth


def row(invocation_id: str, status=InvocationStatus.QUEUED, attempt=1, worker_id=WORKER):
    return Invocation(
        invocation_id=invocation_id,
        status=status,
        attempt=attempt,
        request={"input": "hello"},
        response=None,
        worker_id=worker_id,
    )


def is_closed(request_auth: RequestAuthContext) -> bool:
    # close() drops the token, so the context has nothing left to redact.
    return request_auth.secrets() == ()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "released"),
    [
        (None, True),
        (row("inv", status=InvocationStatus.COMPLETED), True),
        (row("inv", status=InvocationStatus.FAILED), True),
        (row("inv", attempt=2), True),
        (row("inv", worker_id="worker-b"), True),
        (row("inv"), False),
        (row("inv", worker_id=None), False),
        (row("inv", status=InvocationStatus.ACTIVE), False),
    ],
    ids=[
        "no-row",
        "completed",
        "failed",
        "recovery-attempt",
        "other-worker",
        "queued-on-this-worker",
        "queued-unassigned-legacy-row",
        "active-on-this-worker",
    ],
)
async def test_cleanup_releases_credentials_only_when_this_worker_can_no_longer_run_it(
    deployed, passes, state, released
):
    store = ScriptedStore()
    if state is not None:
        store.states["inv"] = state
    app = make_app(store)
    request_auth = hold(app, "inv")

    await passes(app)

    assert store.reads == ["inv"]
    assert is_closed(request_auth) is released
    assert ("inv" in app._request_auth) is not released
    assert ("inv" in app._pending_auth_invocations) is not released


@pytest.mark.asyncio
async def test_cleanup_only_reads_admitted_invocations(deployed, passes):
    store = ScriptedStore()
    app = make_app(store)
    registering = hold(app, "registering", pending=False)
    app._pending_auth_invocations.add("taken")

    await passes(app)

    assert store.reads == []
    assert not is_closed(registering)
    assert app._request_auth == {"registering": registering}


@pytest.mark.asyncio
async def test_cleanup_store_error_is_logged_and_retried_on_the_next_pass(deployed, passes, caplog):
    store = ScriptedStore()
    app = make_app(store)
    held = {invocation_id: hold(app, invocation_id) for invocation_id in ("inv-1", "inv-2")}

    def fail_first_read(invocation_id):
        if len(store.reads) == 1:
            raise RuntimeError("store unavailable")

    store.before_read = fail_first_read
    with caplog.at_level(logging.WARNING, logger="databricks_agentkit.runtime.app"):
        delays = await passes(app, count=2)
    failed, other, retried = store.reads

    assert "Pending request authentication cleanup failed" in caplog.text
    # The failed read does not end the pass: the other invocation, which has no row, is released
    # on the first pass and never read again; the failed one is read again on the next pass.
    assert retried == failed and other != failed
    assert all(is_closed(request_auth) for request_auth in held.values())
    assert app._request_auth == {} and app._pending_auth_invocations == set()
    assert delays == [app._runtime.poll_seconds, app._runtime.poll_seconds]


@pytest.mark.asyncio
async def test_cleanup_cancelled_during_a_read_stops_and_keeps_the_credentials(deployed, passes):
    store = ScriptedStore()
    app = make_app(store)
    request_auth = hold(app, "inv")

    def cancel(invocation_id):
        raise asyncio.CancelledError

    store.before_read = cancel
    with pytest.raises(asyncio.CancelledError):
        await app._cleanup_request_auth_loop()

    assert not is_closed(request_auth)
    assert app._request_auth == {"inv": request_auth}


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["replaced", "taken"])
async def test_cleanup_leaves_a_context_that_changed_while_its_row_was_read(
    deployed, passes, change
):
    store = ScriptedStore()
    store.states["inv"] = row("inv", status=InvocationStatus.COMPLETED)
    app = make_app(store)
    original = hold(app, "inv")
    replacement = RequestAuthContext.from_headers(
        {"x-forwarded-user": "user-a", "x-forwarded-access-token": "token-new"}
    )

    def change_context(invocation_id):
        if change == "replaced":
            app._request_auth[invocation_id] = replacement
        else:
            del app._request_auth[invocation_id]
            app._pending_auth_invocations.discard(invocation_id)

    store.before_read = change_context

    await passes(app)

    # Whoever changed the context owns it now, so the loop closes neither.
    assert not is_closed(original)
    assert not is_closed(replacement)
    assert app._request_auth == ({"inv": replacement} if change == "replaced" else {})
    assert app._pending_auth_invocations == ({"inv"} if change == "replaced" else set())


@pytest.mark.asyncio
@pytest.mark.parametrize("user_required", [True, False])
async def test_lifespan_runs_the_cleanup_loop_only_for_request_user_auth(
    deployed, monkeypatch, user_required
):
    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(),
        auth_policy=InvocationAuthPolicy(user_required=user_required),
    )

    async def handler(value, context):
        return value

    app.invoke(handler)
    created = []
    started = asyncio.Event()
    cancelled = []

    async def wait_until_cancelled():
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    def recording_loop():
        # Lifespan builds the loop coroutine before scheduling it, so this records the decision
        # even if the task would be cancelled before its first step.
        created.append(True)
        return wait_until_cancelled()

    monkeypatch.setattr(app, "_cleanup_request_auth_loop", recording_loop)

    async def serve():
        async with app.router.lifespan_context(app):
            if user_required:
                await started.wait()

    # Bounded so a lifespan that never cancels the loop fails instead of hanging.
    await asyncio.wait_for(serve(), timeout=5)

    assert created == ([True] if user_required else [])
    assert cancelled == ([True] if user_required else [])


@pytest.mark.asyncio
async def test_lifespan_exit_closes_every_held_context(deployed, monkeypatch):
    app = make_app(InMemoryRuntimeStore())
    # Park the cleanup loop so only lifespan exit can close the contexts.
    monkeypatch.setattr(app, "_cleanup_request_auth_loop", lambda: asyncio.Event().wait())
    held = []

    async def serve():
        async with app.router.lifespan_context(app):
            held.extend([hold(app, "pending"), hold(app, "registering", pending=False)])

    await asyncio.wait_for(serve(), timeout=5)

    assert len(held) == 2
    assert all(is_closed(request_auth) for request_auth in held)
    assert app._request_auth == {} and app._pending_auth_invocations == set()
