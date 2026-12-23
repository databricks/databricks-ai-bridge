"""Exercise both production connectors against AGENTKIT_TEST_POSTGRES_URL."""

import asyncio
import os
import uuid
from unittest.mock import MagicMock

import pytest
from sqlalchemy import make_url, text

from databricks_agentkit.runtime.durability.lakebase_runtime_store import (
    LakebaseDurableRuntimeStore,
)
from databricks_agentkit.runtime.types import InvocationConflictError, InvocationStatus

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(
        not os.getenv("AGENTKIT_TEST_POSTGRES_URL"), reason="local PostgreSQL not configured"
    ),
]


@pytest.mark.parametrize("backend", ["apps", "managed"])
async def test_postgres_durability(backend, monkeypatch):
    from databricks_ai_bridge import lakebase as module

    url = make_url(os.environ["AGENTKIT_TEST_POSTGRES_URL"])
    database = url.database
    username = url.username
    assert database is not None
    assert username is not None
    port = url.port or 5432
    password = url.password if url.password is not None else os.environ.get("PGPASSWORD")
    sslmode = os.getenv("AGENTBRICKS_TEST_POSTGRES_SSLMODE", "disable")
    schema = "MixedCase_" + uuid.uuid4().hex
    workspace = MagicMock()
    workspace.postgres.generate_database_credential.return_value.token = password
    endpoint = MagicMock()
    endpoint.status.hosts.host = url.host
    workspace.postgres.get_endpoint.return_value = endpoint
    endpoint.status.endpoint_type = "READ_WRITE"
    endpoint.name = "projects/test/branches/test/endpoints/test"
    workspace.postgres.list_endpoints.return_value = [endpoint]
    monkeypatch.setattr(module, "DEFAULT_PORT", port)
    monkeypatch.setattr(module, "DEFAULT_SSLMODE", sslmode)

    def make_store():
        if backend == "apps":
            return LakebaseDurableRuntimeStore.from_app_resource(
                endpoint="projects/test/branches/test/endpoints/test",
                host=url.host,
                port=port,
                database=database,
                username=username,
                sslmode=sslmode,
                workspace_client=workspace,
                schema=schema,
            )
        return LakebaseDurableRuntimeStore.from_managed_runtime_store(
            branch="projects/test/branches/test",
            database=database,
            username=username,
            workspace_client=workspace,
            schema=schema,
        )

    store = make_store()
    try:
        async with store._engine.begin() as connection:
            await connection.execute(text(f"CREATE SCHEMA {schema}"))
            await connection.execute(
                text(
                    f"CREATE TABLE {schema}.invocations ("
                    "invocation_id TEXT PRIMARY KEY, status TEXT NOT NULL, "
                    "attempt INTEGER NOT NULL DEFAULT 0, heartbeat_at TIMESTAMPTZ, "
                    "request JSONB NOT NULL, response JSONB)"
                )
            )
            await connection.execute(
                text(
                    f"INSERT INTO {schema}.invocations (invocation_id, status, request) "
                    "VALUES ('legacy', 'QUEUED', '{}')"
                )
            )
        await store.initialize()
        assert (await store.get("legacy")).request == {}
        legacy = await store.claim("legacy")
        assert legacy is not None
        assert await store.complete("legacy", legacy.attempt, {"upgraded": True})
        assert (await store.get("legacy")).response == {"upgraded": True}
        async with store._engine.connect() as connection:
            encrypted = await connection.scalar(
                text("SELECT ssl FROM pg_stat_ssl WHERE pid = pg_backend_pid()")
            )
            assert encrypted == (sslmode not in ("disable", "allow"))
        accepted = await store.accept("invocation", {"message": "hello"})
        assert accepted.status == InvocationStatus.QUEUED
        assert await store.accept("invocation", accepted.request) == accepted
        with pytest.raises(InvocationConflictError):
            await store.accept("invocation", {"message": "different"})
        assert await store.queued_invocation_ids() == ["invocation"]
        claims = await asyncio.gather(store.claim("invocation"), store.claim("invocation"))
        assert sum(claim is not None for claim in claims) == 1
        assert await store.heartbeat("invocation", 1)
        cursor = await store.append_event("invocation", 1, {"type": "delta", "text": "hello"})
        assert cursor is not None
        assert len(await store.events("invocation")) == 2
        assert len(await store.events("invocation", cursor)) == 0
        assert await store.stale_invocation_ids(-1) == ["invocation"]
        recovered = await store.claim_recoverable("invocation", -1)
        assert recovered.attempt == 2
        assert not await store.complete("invocation", 1, {})
        assert not await store.fail("invocation", 1)
        assert not await store.heartbeat("invocation", 1)
        assert await store.append_event("invocation", 1, {"type": "stale"}) is None
        assert await store.complete("invocation", 2, {"answer": "saved"})
        await store.close()
        store = make_store()
        assert (await store.get("invocation")).response == {"answer": "saved"}
        assert [event.event["type"] for event in await store.events("invocation")] == [
            "run.started",
            "delta",
            "run.started",
            "run.completed",
        ]
        await store.accept("failed", None)
        await store.claim("failed")
        assert await store.fail("failed", 1)
        assert (await store.get("failed")).status == InvocationStatus.FAILED
        assert (await store.events("failed"))[-1].event == {"type": "run.failed"}
        if backend == "managed":
            async with store._engine.connect() as connection:
                assert await connection.scalar(text("SELECT current_schema()")) == schema.lower()
    finally:
        async with store._engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema.lower()}" CASCADE'))
        await store.close()
