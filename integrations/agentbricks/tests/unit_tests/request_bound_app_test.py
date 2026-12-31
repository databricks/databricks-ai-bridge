import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest

from databricks_agentkit import DurableAgentServer
from databricks_agentkit.runtime.auth import AuthError, InvocationAuthPolicy, RequestAuthContext
from databricks_agentkit.runtime.store import RUNTIME_STORE_LOCAL_ENV, InMemoryRuntimeStore
from databricks_agentkit.runtime.types import InvocationAttemptContext


@pytest.fixture
def deployed(monkeypatch):
    monkeypatch.setenv("DATABRICKS_APP_NAME", "auth-test")
    monkeypatch.setenv("DATABRICKS_HOST", "https://workspace.example")


def headers(subject="user-a", token="token-sentinel"):
    return {"x-forwarded-user": subject, "x-forwarded-access-token": token}


def make_app(handler, *, bind_caller_id=False):
    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(),
        auth_policy=InvocationAuthPolicy(user_tools=("sandbox",)),
        bind_caller_id=bind_caller_id,
    )
    app.invoke(handler)
    return app


def assert_auth_not_persisted(store: InMemoryRuntimeStore, token="token-sentinel"):
    persisted = {
        "states": store.states,
        "events": store.persisted_events,
    }
    assert token not in repr(persisted)


@asynccontextmanager
async def running_client(app: DurableAgentServer) -> AsyncIterator[httpx.AsyncClient]:
    await app._runtime.start()
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app), base_url="https://test"
        ) as client:
            yield client
    finally:
        await app._runtime.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("bind_caller_id", [False, True])
async def test_request_user_sync_uses_runtime_without_persisting_auth(deployed, bind_caller_id):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        sequences = [
            await context.emit({"type": "delta", "content": "one"}),
            await context.emit({"type": "delta", "content": "two"}),
        ]
        return {"value": value, "sequences": sequences}

    app = make_app(handler, bind_caller_id=bind_caller_id)
    invocation_id = str(uuid4())
    body = {"id": invocation_id, "input": "hello"}
    async with running_client(app) as client:
        first = await client.post("/api/invocations", json=body, headers=headers())
        status = await client.get(f"/api/invocations/{invocation_id}", headers=headers())
        events = await client.get(f"/api/invocations/{invocation_id}/events", headers=headers())
        second = await client.post(
            "/api/invocations", json=body, headers=headers(token="refreshed")
        )

    assert first.status_code == second.status_code == 200
    assert (
        first.json()
        == second.json()
        == {
            "id": invocation_id,
            "status": "completed",
            "output": {"value": "hello", "sequences": [2, 3]},
        }
    )
    assert status.status_code == events.status_code == 200
    assert status.json() == first.json()
    assert 'event: delta\ndata: {"type": "delta", "content": "one"}' in events.text
    assert 'event: delta\ndata: {"type": "delta", "content": "two"}' in events.text
    assert len(contexts) == 1
    store = app._runtime.runtime_store
    assert isinstance(store, InMemoryRuntimeStore)
    assert contexts[0].session_id is None
    state = next(iter(store.states.values()))
    assert state.session_id == contexts[0].session_id
    assert state.request == {"input": "hello", "invocation_id": invocation_id}
    assert_auth_not_persisted(store)
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_missing_request_user_auth_never_executes(deployed):
    seen = []

    async def handler(value, context):
        seen.append(value)

    app = make_app(handler)
    async with running_client(app) as client:
        response = await client.post("/api/invocations", json={"id": str(uuid4())})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "MCP_USER_AUTH_REQUIRED"
    assert not seen


@pytest.mark.asyncio
async def test_declarative_request_user_auth_never_executes_without_credentials(deployed):
    seen = []

    async def handler(value, context):
        seen.append(value)

    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(),
        auth_policy=InvocationAuthPolicy(user_required=True),
    )
    app.invoke(handler)

    async with running_client(app) as client:
        response = await client.post("/api/invocations", json={"id": str(uuid4())})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "MCP_USER_AUTH_REQUIRED"
    assert not seen


@pytest.mark.asyncio
async def test_request_user_auth_composes_with_existing_runtime_background_mode(deployed):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        await context.emit({"type": "delta", "content": value})
        return {"value": value}

    store = InMemoryRuntimeStore()
    app = DurableAgentServer(
        runtime_store=store,
        auth_policy=InvocationAuthPolicy(user_tools=("sandbox",)),
    )
    app.invoke(handler)
    invocation_id = str(uuid4())
    async with running_client(app) as client:
        submitted = await client.post(
            "/api/invocations",
            json={"id": invocation_id, "input": "hello", "background": True},
            headers=headers(),
        )
        for _ in range(100):
            completed = await client.get(f"/api/invocations/{invocation_id}", headers=headers())
            if completed.json().get("status") == "completed":
                break
            await asyncio.sleep(0.005)
        else:
            raise AssertionError("request-user invocation did not finish")

    assert submitted.status_code == 202
    assert submitted.json() == {
        "id": invocation_id,
        "status": "queued",
        "status_url": f"/api/invocations/{invocation_id}",
    }
    assert completed.status_code == 200
    assert completed.json() == {
        "id": invocation_id,
        "status": "completed",
        "output": {"value": "hello"},
    }
    assert_auth_not_persisted(store)
    assert len(contexts) == 1
    assert contexts[0].session_id is None
    assert next(iter(store.states.values())).session_id == contexts[0].session_id
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_request_user_streams_ordered_persisted_events(deployed):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        assert await context.emit({"type": "delta", "content": value["text"]}) == 2
        return {"ignored": "stream output"}

    app = make_app(handler)
    invocation_id = str(uuid4())
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations",
            json={
                "id": invocation_id,
                "session_id": "public-session",
                "input": {"text": "hello"},
                "stream": True,
            },
            headers={**headers(), "x-routing-key": "routing-session"},
        )
        status = await client.get(f"/api/invocations/{invocation_id}", headers=headers())
        events = await client.get(f"/api/invocations/{invocation_id}/events", headers=headers())

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'id: 1\nevent: run.started\ndata: {"type": "run.started"}\n\n'
        'id: 2\nevent: delta\ndata: {"type": "delta", "content": "hello"}\n\n'
        'id: 3\nevent: run.completed\ndata: {"type": "run.completed"}\n\n'
    )
    assert status.status_code == events.status_code == 200
    assert status.json() == {
        "id": invocation_id,
        "status": "completed",
        "output": {"ignored": "stream output"},
    }
    assert events.text == response.text
    # The public session is namespaced once; the routing header remains routing-only.
    assert contexts[0].session_id == contexts[0].request_auth.namespace("session", "public-session")
    assert contexts[0].session_id != contexts[0].request_auth.namespace(
        "session", "routing-session"
    )
    state = next(iter(app._runtime.runtime_store.states.values()))
    assert state.session_id == contexts[0].session_id
    assert state.request == {"input": {"text": "hello"}, "invocation_id": invocation_id}
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_request_user_stream_does_not_treat_handler_event_as_terminal(deployed):
    async def handler(value, context):
        assert await context.emit({"type": "run.completed", "source": "handler"}) == 2
        assert await context.emit({"type": "delta", "content": "after-terminal-looking-event"}) == 3

    app = make_app(handler)
    async with running_client(app) as client:
        response = await asyncio.wait_for(
            client.post(
                "/api/invocations",
                json={"id": str(uuid4()), "stream": True},
                headers=headers(),
            ),
            timeout=2,
        )

    assert response.text == (
        'id: 1\nevent: run.started\ndata: {"type": "run.started"}\n\n'
        'id: 2\nevent: run.completed\ndata: {"type": "run.completed", "source": "handler"}\n\n'
        'id: 3\nevent: delta\ndata: {"type": "delta", '
        '"content": "after-terminal-looking-event"}\n\n'
        'id: 4\nevent: run.completed\ndata: {"type": "run.completed"}\n\n'
    )


@pytest.mark.asyncio
async def test_missing_request_user_auth_fails_before_stream_starts(deployed):
    app = make_app(lambda value, context: value)
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations",
            json={"id": str(uuid4()), "stream": True},
        )

    assert response.status_code == 401
    assert response.headers["content-type"].startswith("application/json")
    assert response.json()["error"]["code"] == "MCP_USER_AUTH_REQUIRED"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (
            AuthError("MCP_PERMISSION_DENIED", "Permission denied", 403, "sandbox"),
            "MCP_PERMISSION_DENIED",
        ),
        (RuntimeError("token-sentinel"), "AGENT_ERROR"),
    ],
)
async def test_request_user_stream_failure_is_credential_free(deployed, failure, expected_code):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        raise failure

    app = make_app(handler)
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations",
            json={"id": str(uuid4()), "stream": True},
            headers=headers(),
        )

    frames = [frame for frame in response.text.split("\n\n") if frame]
    assert response.status_code == 200
    assert len(frames) == 2
    assert frames[0].endswith('data: {"type": "run.started"}')
    assert "event: run.failed" in frames[1]
    assert json.loads(frames[1].split("data: ", 1)[1])["error"]["code"] == expected_code
    assert "token-sentinel" not in response.text
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_request_user_sync_failure_redacts_request_token(deployed):
    async def handler(value, context):
        raise RuntimeError("upstream rejected token-sentinel")

    app = make_app(handler)
    invocation_id = str(uuid4())
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations", json={"id": invocation_id}, headers=headers()
        )
        state = await client.get(f"/api/invocations/{invocation_id}", headers=headers())

    error = {
        "code": "AGENT_ERROR",
        "type": "RuntimeError",
        "message": "upstream rejected [REDACTED]",
    }
    assert response.status_code == 500
    assert response.json() == {"id": invocation_id, "status": "failed", "error": error}
    assert state.json()["error"] == error
    assert_auth_not_persisted(app._runtime.runtime_store)


@pytest.mark.asyncio
async def test_request_user_auth_failure_keeps_status_and_body(deployed):
    async def handler(value, context):
        raise AuthError("MCP_PERMISSION_DENIED", "Permission denied", 403, "sandbox")

    app = make_app(handler)
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations", json={"id": str(uuid4())}, headers=headers()
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {
            "code": "MCP_PERMISSION_DENIED",
            "message": "Permission denied",
            "integration_id": "sandbox",
        }
    }


@pytest.mark.asyncio
async def test_runtime_stop_cancels_request_user_attempt_before_auth_closes(deployed):
    entered = asyncio.Event()
    cleaned = asyncio.Event()
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            assert repr(context.request_auth) == "RequestAuthContext(closed=False)"
            cleaned.set()

    app = make_app(handler)
    await app._runtime.start()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app), base_url="https://test"
    ) as client:
        submitted = await client.post(
            "/api/invocations",
            json={"id": str(uuid4()), "background": True},
            headers=headers(),
        )
        assert submitted.status_code == 202
        await asyncio.wait_for(entered.wait(), 2)
        assert repr(contexts[0].request_auth) == "RequestAuthContext(closed=False)"
    await app._runtime.stop()

    assert cleaned.is_set()
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_request_user_auth_error_is_safe_and_closes_credentials(deployed):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        raise AuthError("MCP_PERMISSION_DENIED", "Permission denied", 403, "sandbox")

    app = make_app(handler)
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations", json={"id": str(uuid4())}, headers=headers()
        )

    assert response.status_code == 403
    assert response.json() == {
        "error": {
            "code": "MCP_PERMISSION_DENIED",
            "message": "Permission denied",
            "integration_id": "sandbox",
        }
    }
    assert "token-sentinel" not in response.text
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_cancelled_request_closes_auth_and_handler(deployed):
    entered = asyncio.Event()
    cleaned = asyncio.Event()
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaned.set()

    app = make_app(handler)
    async with running_client(app) as client:
        task = asyncio.create_task(
            client.post("/api/invocations", json={"id": str(uuid4())}, headers=headers())
        )
        await asyncio.wait_for(entered.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert cleaned.is_set()
    with pytest.raises(AuthError):
        contexts[0].request_auth.client_for("user")


@pytest.mark.asyncio
async def test_concurrent_request_users_have_isolated_auth_and_sessions(deployed):
    contexts = []
    both_entered = asyncio.Event()

    async def handler(value, context):
        contexts.append(context)
        if len(contexts) == 2:
            both_entered.set()
        await both_entered.wait()
        return context.session_id

    app = make_app(handler)
    body = {"id": str(uuid4()), "session_id": "public-session"}
    async with running_client(app) as client:
        first, second = await asyncio.wait_for(
            asyncio.gather(
                client.post("/api/invocations", json=body, headers=headers("user-a")),
                client.post("/api/invocations", json=body, headers=headers("user-b")),
            ),
            2,
        )

    assert first.status_code == second.status_code == 200
    assert first.json()["output"] != second.json()["output"]
    assert contexts[0].request_auth is not contexts[1].request_auth


@pytest.mark.asyncio
async def test_request_user_recovery_fails_before_handlers(deployed):
    calls = []

    async def invoke(value, context):
        calls.append("invoke")

    async def recover(value, context):
        calls.append("recover")

    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(),
        auth_policy=InvocationAuthPolicy(("sandbox",)),
    )
    app.invoke(invoke)
    app.recover(recover)
    invocation_id = str(uuid4())
    request_auth = RequestAuthContext.from_headers(headers())
    runtime_invocation_id = request_auth.namespace("invocation", invocation_id)
    app._request_auth[runtime_invocation_id] = request_auth

    with pytest.raises(AuthError) as caught:
        await app._execute(
            {"input": "hello", "invocation_id": invocation_id},
            InvocationAttemptContext(
                runtime_invocation_id,
                2,
                session_id=request_auth.namespace("session", "session-1"),
            ),
        )

    assert caught.value.code == "MCP_USER_AUTH_RECOVERY_UNSUPPORTED"
    assert str(caught.value) == "Request-user execution does not survive failure recovery yet"
    assert not calls
    assert not app._request_auth
    with pytest.raises(AuthError, match="no longer active"):
        request_auth.client_for("user")


@pytest.mark.asyncio
async def test_default_app_auth_replays_legacy_signed_in_request(deployed):
    store = InMemoryRuntimeStore()
    invocation_id = str(uuid4())
    body = {"id": invocation_id, "session_id": "shared", "input": "hello"}
    # Earlier app-auth servers persisted only the input, even for signed-in requests.
    await store.accept(invocation_id, {"input": "hello"}, session_id="shared")
    claimed = await store.claim(invocation_id)
    assert claimed is not None
    assert await store.complete(invocation_id, claimed.attempt, "original")
    seen = []

    async def handler(value, context):
        seen.append(context.caller_id)
        return "new"

    app = DurableAgentServer(runtime_store=store, auth_policy=InvocationAuthPolicy())
    app.invoke(handler)
    async with running_client(app) as client:
        retry = await client.post("/api/invocations", json=body, headers=headers())
        assert retry.status_code == 200
        assert retry.json()["output"] == "original"
        assert not seen
        for change in ({"input": "different"}, {"session_id": "other"}):
            conflict = await client.post(
                "/api/invocations", json={**body, **change}, headers=headers()
            )
            assert conflict.status_code == 409
        fresh_id = str(uuid4())
        fresh = await client.post(
            "/api/invocations", json={**body, "id": fresh_id}, headers=headers()
        )
        assert fresh.status_code == 200
        assert seen == [None]
        assert store.states[fresh_id].request == {"input": "hello"}


@pytest.mark.asyncio
@pytest.mark.parametrize("original_binding", [False, True])
@pytest.mark.parametrize("identity", [{}, headers()])
async def test_app_auth_does_not_replay_across_binding_modes(deployed, original_binding, identity):
    store = InMemoryRuntimeStore()
    body = {"id": str(uuid4()), "input": "hello"}

    async def handler(value, context):
        return "ok"

    for enabled in (original_binding, not original_binding):
        app = DurableAgentServer(
            runtime_store=store, auth_policy=InvocationAuthPolicy(), bind_caller_id=enabled
        )
        app.invoke(handler)
        async with running_client(app) as client:
            response = await client.post("/api/invocations", json=body, headers=identity)
            if enabled == original_binding:
                assert response.status_code == 200
                continue
            assert response.status_code == 409
            for suffix in ("", "/events"):
                result = await client.get(
                    f"/api/invocations/{body['id']}{suffix}", headers=identity
                )
                assert result.status_code == 404


@pytest.mark.asyncio
async def test_caller_id_is_independent_of_tool_auth(deployed):
    contexts = []

    async def handler(value, context):
        contexts.append(context)
        return "ok"

    store = InMemoryRuntimeStore()
    app = DurableAgentServer(
        runtime_store=store, auth_policy=InvocationAuthPolicy(), bind_caller_id=True
    )
    app.invoke(handler)
    body = {"id": str(uuid4()), "session_id": "shared", "input": {"caller_id": "ignored"}}
    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations", json=body, headers={"X-Forwarded-User": "user-a"}
        )
        assert response.status_code == 200
        for suffix in ("", "/events"):
            url = f"/api/invocations/{body['id']}{suffix}"
            replay = await client.get(url, headers=headers())
            assert replay.status_code == 200
            if not suffix:
                assert replay.json() == response.json()
            for other in ({}, headers("user-b")):
                assert (await client.get(url, headers=other)).status_code == 404
        for change in ({"input": "different"}, {"session_id": "other"}):
            conflict = await client.post(
                "/api/invocations", json={**body, **change}, headers=headers()
            )
            assert conflict.status_code == 409
        rejected = await client.post("/api/invocations", json={**body, "caller_id": "ignored"})
        assert rejected.status_code == 422

    async with running_client(make_app(handler)) as client:
        user_response = await client.post("/api/invocations", json=body, headers=headers())
        assert user_response.status_code == 200

    app_context, user_context = contexts
    assert app_context.request_auth is None
    assert user_context.request_auth is not None
    assert (
        app_context.caller_id
        == user_context.caller_id
        == user_context.request_auth.namespace("caller", "")
    )
    assert app_context.session_id == "shared"
    assert store.states[body["id"]].request == {
        "input": body["input"],
        "caller_id": app_context.caller_id,
    }
    assert "user-a" not in repr(store.states)
    assert response.json() == {"id": body["id"], "status": "completed", "output": "ok"}
    assert app_context.caller_id not in repr(app_context)


@pytest.mark.asyncio
async def test_queued_caller_id_survives_retry_and_recovery(deployed):
    seen = []
    started = asyncio.Event()
    release = asyncio.Event()

    async def handler(value, context):
        seen.append(context.caller_id)
        if value == "first":
            started.set()
            await release.wait()
        return "ok"

    store = InMemoryRuntimeStore()
    app = DurableAgentServer(
        runtime_store=store, auth_policy=InvocationAuthPolicy(), bind_caller_id=True
    )
    app.invoke(handler)
    app.recover(handler)
    body = {"id": str(uuid4()), "session_id": "shared", "input": "second", "background": True}
    async with running_client(app) as client:
        first = {**body, "id": str(uuid4()), "input": "first"}
        await client.post("/api/invocations", json=first, headers=headers("user-a"))
        await asyncio.wait_for(started.wait(), 2)
        submitted = await client.post("/api/invocations", json=body, headers=headers("user-b"))
        assert submitted.status_code == 202
        retry = await client.post("/api/invocations", json=body, headers=headers("user-b", "new"))
        assert retry.status_code == 202
        for other in (headers("user-a"), {}):
            conflict = await client.post("/api/invocations", json=body, headers=other)
            assert conflict.status_code == 409
        assert len(seen) == 1
        release.set()
        await app._runtime.wait(body["id"], timeout=3)

    assert_auth_not_persisted(store)
    assert not app._request_auth
    assert len(seen) == 2
    assert seen[0] and seen[1] and seen[0] != seen[1]
    saved = store.states[body["id"]].request
    await app._execute(saved, InvocationAttemptContext(body["id"], 2, session_id="shared"))
    assert seen[2] == seen[1]


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["local", "outside-apps", "missing", "blank"])
async def test_unavailable_caller_stays_anonymous_on_retry_and_recovery(
    deployed, monkeypatch, mode
):
    if mode == "local":
        monkeypatch.setenv(RUNTIME_STORE_LOCAL_ENV, "true")
    elif mode == "outside-apps":
        monkeypatch.delenv("DATABRICKS_APP_NAME")

    seen = []

    async def handler(value, context):
        seen.append(context.caller_id)

    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(),
        auth_policy=InvocationAuthPolicy(),
        bind_caller_id=True,
    )
    app.invoke(handler)
    app.recover(handler)
    body = {"id": str(uuid4()), "input": {"caller_id": "ignored"}}
    forwarded = {"X-Forwarded-Email": "ignored@example.com"}
    if mode != "missing":
        forwarded["X-Forwarded-User"] = " " if mode == "blank" else "ignored"
    async with running_client(app) as client:
        for _ in range(2):
            response = await client.post("/api/invocations", json=body, headers=forwarded)
            assert response.status_code == 200
        if mode == "missing":
            retry = await client.post("/api/invocations", json=body, headers=headers())
            assert retry.status_code == 409

    await app._execute({"input": body["input"]}, InvocationAttemptContext(body["id"], 2))
    assert seen == [None, None]


@pytest.mark.asyncio
async def test_app_caller_scope_keys_submission_retrieval_and_recovery(deployed):
    seen = []

    async def handler(value, context):
        assert context.request_auth is None
        assert context.caller_scoped
        seen.append((context.invocation_id, context.session_id, context.caller_id))
        return value

    store = InMemoryRuntimeStore()
    app = DurableAgentServer(runtime_store=store, auth_policy=InvocationAuthPolicy())
    app.enable_caller_scope()
    app.invoke(handler)
    invocation_id = str(uuid4())
    body = {"id": invocation_id, "session_id": "shared", "input": "first"}
    path = f"/api/invocations/{invocation_id}"
    alice = {"x-forwarded-user": "alice"}
    bob = {"x-forwarded-user": "bob"}
    async with running_client(app) as client:
        for absent in ({}, {"x-forwarded-user": " "}):
            missing = await client.post("/api/invocations", json=body, headers=absent)
            assert missing.status_code == 401
            for url in (path, f"{path}/events"):
                assert (await client.get(url, headers=absent)).status_code == 401
        assert not store.states

        first = await client.post("/api/invocations", json=body, headers=alice)
        assert first.json() == {"id": invocation_id, "status": "completed", "output": "first"}
        retry = await client.post("/api/invocations", json=body, headers=headers("alice"))
        assert retry.json() == first.json()
        for url in (path, f"{path}/events"):
            assert (await client.get(url, headers=alice)).status_code == 200
            assert (await client.get(url, headers=bob)).status_code == 404
        second = await client.post(
            "/api/invocations", json={**body, "input": "second"}, headers=bob
        )
        assert second.json()["output"] == "second"
        assert (await client.get(path, headers=alice)).json() == first.json()

    assert len(seen) == 2
    assert seen[0][0] == seen[1][0] == invocation_id
    assert seen[0][1] != seen[1][1] and seen[0][2] != seen[1][2]
    assert_auth_not_persisted(store)
    assert "alice" not in repr(store.states)
    assert not app._request_auth

    replacement = DurableAgentServer(runtime_store=store, auth_policy=InvocationAuthPolicy())
    replacement.recover(handler)
    saved = next(iter(store.states.values()))
    attempt = InvocationAttemptContext(saved.invocation_id, 2, session_id=saved.session_id)
    assert isinstance(saved.request, dict)
    await replacement._execute(saved.request, attempt)
    assert seen[2] == seen[0]
    for key in ("caller_id", "invocation_id"):
        incomplete = dict(saved.request)
        del incomplete[key]
        with pytest.raises(AuthError, match="saved caller scope"):
            await replacement._execute(incomplete, attempt)
    assert len(seen) == 3


@pytest.mark.asyncio
async def test_app_caller_scope_never_replays_a_legacy_invocation(deployed):
    store = InMemoryRuntimeStore()
    invocation_id = str(uuid4())
    body = {"id": invocation_id, "session_id": "shared", "input": "same"}
    await store.accept(invocation_id, {"input": body["input"]}, session_id=body["session_id"])
    claimed = await store.claim(invocation_id)
    assert claimed is not None
    assert await store.complete(invocation_id, claimed.attempt, "legacy")

    app = DurableAgentServer(runtime_store=store, auth_policy=InvocationAuthPolicy())
    app.enable_caller_scope()

    @app.invoke
    async def handler(value, context):
        assert context.caller_scoped and context.caller_id
        assert context.session_id and context.session_id != body["session_id"]
        return "scoped"

    path = f"/api/invocations/{invocation_id}"
    async with running_client(app) as client:
        client.headers["x-forwarded-user"] = "alice"
        for url in (path, f"{path}/events"):
            assert (await client.get(url)).status_code == 404
        response = await client.post("/api/invocations", json=body)
        assert response.status_code == 200, response.text
        assert response.json()["output"] == "scoped"
        assert (await client.get(path)).json() == response.json()

    assert store.states[invocation_id].response == "legacy"
    assert len(store.states) == 2


@pytest.mark.asyncio
async def test_app_caller_scope_leaves_local_ids_unchanged(deployed, monkeypatch):
    monkeypatch.setenv(RUNTIME_STORE_LOCAL_ENV, "true")
    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(), auth_policy=InvocationAuthPolicy()
    )
    app.enable_caller_scope()

    @app.invoke
    async def handler(value, context):
        assert not context.caller_scoped and context.caller_id is None
        return context.session_id

    async with running_client(app) as client:
        response = await client.post(
            "/api/invocations", json={"id": str(uuid4()), "session_id": "local"}, headers=headers()
        )
        assert response.json()["output"] == "local"


def test_app_caller_scope_refuses_mixed_user_auth():
    app = DurableAgentServer(
        runtime_store=InMemoryRuntimeStore(), auth_policy=InvocationAuthPolicy(user_required=True)
    )
    with pytest.raises(ValueError, match="request-user"):
        app.enable_caller_scope()
