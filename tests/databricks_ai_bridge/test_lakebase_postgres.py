from __future__ import annotations

import os
import uuid
from unittest.mock import MagicMock

import pytest

pytest.importorskip("asyncpg")
pytest.importorskip("greenlet")
pytest.importorskip("sqlalchemy.ext.asyncio")

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import TimeoutError as PoolTimeoutError

from databricks_ai_bridge.lakebase import (
    AsyncLakebasePool,
    AsyncLakebaseSQLAlchemy,
    LakebaseClient,
    LakebasePool,
    SchemaPrivilege,
    TablePrivilege,
)

DATABASE_URL = os.environ.get("DATABRICKS_BRIDGE_TEST_POSTGRES_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="DATABRICKS_BRIDGE_TEST_POSTGRES_URL is not set"
)


@pytest.fixture
def workspace(monkeypatch):
    address = make_url(DATABASE_URL)
    workspace = MagicMock()
    workspace.database.get_database_instance.return_value.read_write_dns = address.host
    workspace.current_user.me.return_value.user_name = address.username
    monkeypatch.setattr(
        AsyncLakebaseSQLAlchemy,
        "_create_url",
        lambda self: address.set(drivername="postgresql+asyncpg", password=None),
    )
    monkeypatch.setattr(AsyncLakebaseSQLAlchemy, "get_token", lambda self: address.password)
    return workspace


def test_client_sql_placeholders_and_schema_grants(workspace):
    suffix = uuid.uuid4().hex
    schema = f"Mixed-{suffix}"
    role = f"reader-{suffix}"
    with LakebaseClient(
        instance_name="test", workspace_client=workspace, connect_args={"ssl": False}
    ) as client:
        try:
            client.execute(f'CREATE SCHEMA "{schema}"')
            client.execute(f'CREATE ROLE "{role}"')
            client.execute(f'CREATE TABLE "{schema}".records (value text)')
            client.execute(f'INSERT INTO "{schema}".records VALUES (%s)', ("before",))
            assert client.execute(
                f'SELECT value FROM "{schema}".records WHERE value=%(name)s', {"name": "before"}
            ) == [{"value": "before"}]
            assert client.execute("SELECT '%s' AS literal, %s::text AS value", ("bound",)) == [
                {"literal": "%s", "value": "bound"}
            ]
            assert client.execute("SELECT $$%s$$ AS literal, %s::text AS value", ("bound",)) == [
                {"literal": "%s", "value": "bound"}
            ]
            assert client.execute(
                "SELECT '\\' AS literal, %s::text AS value /* outer /* %s */ end */", ("bound",)
            ) == [{"literal": "\\", "value": "bound"}]
            assert client.execute("SELECT E'\\\\' AS literal, %s::text AS value", ("bound",)) == [
                {"literal": "\\", "value": "bound"}
            ]
            client.grant_schema(role, [SchemaPrivilege.USAGE], [schema])
            client.grant_table(role, [TablePrivilege.SELECT], [f"{schema}.records"])
            assert client.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT') AS allowed",
                (role, f'"{schema}".records'),
            ) == [{"allowed": True}]
            with pytest.raises(ValueError, match="table does not exist"):
                client.grant_table(role, [TablePrivilege.SELECT], [f"{schema}.missing"])
        finally:
            client.execute(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE')
            client.execute(f'DROP ROLE IF EXISTS "{role}"')


@pytest.mark.asyncio
async def test_async_pool_and_engine_use_postgres(workspace):
    async with AsyncLakebasePool(
        instance_name="test", workspace_client=workspace, connect_args={"ssl": False}
    ) as pool:
        async with pool.connection() as connection:
            result = await connection.execute(text("SELECT :value"), {"value": "async"})
            assert result.scalar() == "async"
    engine = AsyncLakebaseSQLAlchemy(
        instance_name="test", workspace_client=workspace, connect_args={"ssl": False}
    )
    try:
        assert engine.engine.dialect.driver == "asyncpg"
        async with engine.engine.connect() as connection:
            assert (await connection.execute(text("SELECT 1"))).scalar() == 1
    finally:
        await engine.engine.dispose()


@pytest.mark.asyncio
async def test_async_pool_zero_minimum_and_connection_limit(workspace):
    async with AsyncLakebasePool(
        instance_name="test",
        workspace_client=workspace,
        connect_args={"ssl": False},
        min_size=0,
        max_size=1,
        timeout=0.1,
    ) as pool:
        async with pool.connection() as first:
            first_pid = (await first.execute(text("SELECT pg_backend_pid()"))).scalar()
            with pytest.raises(PoolTimeoutError):
                async with pool.connection():
                    pass
        async with pool.connection() as second:
            second_pid = (await second.execute(text("SELECT pg_backend_pid()"))).scalar()
        assert first_pid != second_pid


def test_sync_pool_connection_and_close(workspace):
    pool = LakebasePool(
        instance_name="test", workspace_client=workspace, connect_args={"ssl": False}
    )
    with pool.connection() as connection:
        assert connection.execute(text("SELECT 1")).scalar() == 1
    pool.close()
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        with pool.connection():
            pass


def test_sync_pool_close_waits_for_borrowed_connection(workspace):
    pool = LakebasePool(
        instance_name="test", workspace_client=workspace, connect_args={"ssl": False}
    )
    with pool.connection() as connection:
        pool.close()
        assert connection.execute(text("SELECT 1")).scalar() == 1
        with pytest.raises(RuntimeError, match="closed"):
            with pool.connection():
                pass
    assert pool._loop.closed


def test_schema_and_quoted_identifiers(workspace):
    suffix = uuid.uuid4().hex
    schema = f'Mixed"Schema-{suffix}'
    role = f'Role"Name-{suffix}'
    quoted_schema = '"' + schema.replace('"', '""') + '"'
    quoted_role = '"' + role.replace('"', '""') + '"'
    with LakebaseClient(
        instance_name="test", workspace_client=workspace, schema=schema, connect_args={"ssl": False}
    ) as client:
        try:
            LakebaseClient.create_schema(client.pool)
            assert client.execute("SELECT current_schema() AS schema") == [{"schema": schema}]
            client.execute(f"CREATE ROLE {quoted_role}")
            client.execute(f"CREATE TABLE {quoted_schema}.records (value text)")
            client.grant_schema(role, [SchemaPrivilege.USAGE], [schema])
            client.grant_table(role, [TablePrivilege.SELECT], [f"{schema}.records"])
            assert client.execute(
                "SELECT has_table_privilege(%s, %s, 'SELECT') AS allowed",
                (role, f"{quoted_schema}.records"),
            ) == [{"allowed": True}]
        finally:
            client.execute(f"DROP SCHEMA IF EXISTS {quoted_schema} CASCADE")
            client.execute(f"DROP ROLE IF EXISTS {quoted_role}")


@pytest.mark.asyncio
async def test_long_running_db_uses_asyncpg_and_persists(workspace, monkeypatch):
    pytest.importorskip("fastapi")
    from databricks_ai_bridge.long_running import db
    from databricks_ai_bridge.long_running.repository import create_response, get_response

    original = AsyncLakebaseSQLAlchemy

    def create_factory(**options):
        return original(workspace_client=workspace, connect_args={"ssl": False}, **options)

    monkeypatch.setattr(db, "AsyncLakebaseSQLAlchemy", create_factory)
    await db.init_db(instance_name="test")
    response_id = "resp_" + uuid.uuid4().hex
    engine = db._engine
    assert engine is not None
    try:
        assert engine.dialect.driver == "asyncpg"
        await create_response(response_id, "in_progress")
        response = await get_response(response_id)
        assert response is not None
        assert response.response_id == response_id
    finally:
        async with engine.begin() as connection:
            await connection.execute(
                text("DELETE FROM agent_server.responses WHERE response_id=:response_id"),
                {"response_id": response_id},
            )
        await db.dispose_db()
