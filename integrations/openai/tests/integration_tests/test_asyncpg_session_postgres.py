from __future__ import annotations

import asyncio
import gc
import os
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import MagicMock

import pytest

pytest.importorskip("asyncpg")
pytest.importorskip("greenlet")
pytest.importorskip("sqlalchemy.ext.asyncio")

from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy
from sqlalchemy.engine import make_url

from databricks_openai.agents import AsyncDatabricksSession

DATABASE_URL = os.environ.get("DATABRICKS_BRIDGE_TEST_POSTGRES_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="DATABRICKS_BRIDGE_TEST_POSTGRES_URL is not set"
)


def test_default_cached_engine_across_sequential_event_loops(monkeypatch):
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

    async def read():
        session = AsyncDatabricksSession(
            "independent-review-missing-session",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        return await session.get_items()

    assert asyncio.run(read()) == []
    assert asyncio.run(read()) == []


def test_cached_engines_are_shared_only_within_their_owning_loop(monkeypatch):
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
    barrier = Barrier(2)

    async def read_in_loop():
        first = AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        second = AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        assert first.engine is second.engine
        other_workspace = MagicMock()
        other_workspace.database.get_database_instance.return_value.read_write_dns = address.host
        other_workspace.current_user.me.return_value.user_name = address.username
        other_identity = AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=other_workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        assert other_identity.engine is not first.engine
        await asyncio.to_thread(barrier.wait)
        assert await asyncio.gather(
            first.get_items(), second.get_items(), other_identity.get_items()
        ) == [[], [], []]
        engine = first.engine
        await AsyncDatabricksSession.dispose_cached_engines()
        replacement = AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        assert replacement.engine is not engine
        await AsyncDatabricksSession.dispose_cached_engines()
        return engine

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(asyncio.run, read_in_loop()) for _ in range(2)]
        engines = [future.result() for future in futures]
    assert engines[0] is not engines[1]


def test_sessions_constructed_without_a_running_loop(monkeypatch):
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
    sessions = [
        AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )
        for _ in range(2)
    ]
    assert sessions[0].engine is not sessions[1].engine

    async def read(session):
        try:
            return await session.get_items()
        finally:
            await session.engine.dispose()

    assert [asyncio.run(read(session)) for session in sessions] == [[], []]


@pytest.mark.asyncio
async def test_cache_retains_engine_until_shutdown_after_session_collection(monkeypatch):
    import asyncpg
    from sqlalchemy import text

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
    session = AsyncDatabricksSession(
        "cache-test",
        instance_name="review",
        workspace_client=workspace,
        create_tables=False,
        connect_args={"ssl": False},
    )
    assert await session.get_items() == []
    async with session.engine.connect() as connection:
        backend_pid = (await connection.execute(text("SELECT pg_backend_pid()"))).scalar_one()
    del connection
    connector_ref = weakref.ref(session._lakebase)
    del session
    gc.collect()
    assert connector_ref() is not None
    await AsyncDatabricksSession.dispose_cached_engines()
    observer = await asyncpg.connect(DATABASE_URL, ssl=False)
    try:
        assert not await observer.fetchval(
            "SELECT EXISTS (SELECT 1 FROM pg_stat_activity WHERE pid=$1)", backend_pid
        )
    finally:
        await observer.close()
    gc.collect()
    assert connector_ref() is None


def test_closed_loop_is_not_retained_by_the_cache(monkeypatch):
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

    async def construct():
        AsyncDatabricksSession(
            "cache-test",
            instance_name="review",
            workspace_client=workspace,
            create_tables=False,
            connect_args={"ssl": False},
        )

    loop = asyncio.new_event_loop()
    loop_ref = weakref.ref(loop)
    try:
        loop.run_until_complete(construct())
    finally:
        loop.close()
    del loop
    gc.collect()
    assert loop_ref() is None


@pytest.mark.asyncio
async def test_session_persists_across_engine_restart(monkeypatch):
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
    session_id = "openai_" + uuid.uuid4().hex
    first = AsyncDatabricksSession(
        session_id,
        instance_name="test",
        workspace_client=workspace,
        use_cached_engine=False,
        connect_args={"ssl": False},
    )
    await first.add_items([{"role": "user", "content": "persisted"}])
    await first._lakebase.engine.dispose()
    second = AsyncDatabricksSession(
        session_id,
        instance_name="test",
        workspace_client=workspace,
        use_cached_engine=False,
        connect_args={"ssl": False},
    )
    try:
        assert await second.get_items() == [{"role": "user", "content": "persisted"}]
        await second.clear_session()
    finally:
        await second._lakebase.engine.dispose()
