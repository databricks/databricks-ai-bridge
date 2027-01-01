"""Asyncpg engine and pool configuration."""

import asyncio
import subprocess
import sys
import textwrap
from unittest.mock import MagicMock

import pytest

from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy


def test_asyncpg_connect_settings_and_rotating_credentials(monkeypatch):
    pytest.importorskip("asyncpg", exc_type=ImportError)
    pytest.importorskip("sqlalchemy.ext.asyncio", exc_type=ImportError)
    from sqlalchemy.util.concurrency import greenlet_spawn

    workspace = MagicMock()
    workspace.database.get_database_instance.return_value.read_write_dns = "db.example.com"
    workspace.database.generate_database_credential.side_effect = [
        MagicMock(token="first-token"),
        MagicMock(token="second-token"),
    ]
    create_engine = MagicMock()
    handlers = {}

    def register(engine, event_name):
        def capture(handler):
            handlers[event_name] = handler
            return handler

        return capture

    monkeypatch.setattr("sqlalchemy.ext.asyncio.create_async_engine", create_engine)
    monkeypatch.setattr("sqlalchemy.event.listens_for", register)
    connector = AsyncLakebaseSQLAlchemy(
        instance_name="instance",
        username="app",
        workspace_client=workspace,
        driver="asyncpg",
        schema='Mixed"Case,Schema',
        token_cache_duration_seconds=0,
        connect_args={"ssl": "verify-full", "server_settings": {"application_name": "test"}},
    )
    assert create_engine.call_args.args[0].drivername == "postgresql+asyncpg"
    assert create_engine.call_args.kwargs["connect_args"] == {
        "ssl": "verify-full",
        "server_settings": {
            "application_name": "test",
            "search_path": '"Mixed""Case,Schema", public',
        },
    }
    assert "checkout" not in handlers
    parameters = {}
    asyncio.run(greenlet_spawn(handlers["do_connect"], None, None, [], parameters))
    assert parameters["password"] == "first-token"
    asyncio.run(greenlet_spawn(handlers["do_connect"], None, None, [], parameters))
    assert parameters["password"] == "second-token"
    assert connector.engine is create_engine.return_value


@pytest.mark.parametrize("driver", ["invalid"])
def test_invalid_driver_is_rejected_before_workspace_access(driver):
    with pytest.raises(ValueError, match="driver must be"):
        AsyncLakebaseSQLAlchemy(driver=driver)


@pytest.mark.parametrize("pool_name", ["LakebasePool", "AsyncLakebasePool"])
def test_raw_pools_explain_the_optional_dependency(monkeypatch, pool_name):
    from databricks_ai_bridge import lakebase

    def reject_optional(name):
        raise ImportError(name)

    monkeypatch.setattr(lakebase.importlib, "import_module", reject_optional)
    with pytest.raises(ImportError, match=r"databricks-ai-bridge\[memory\]"):
        getattr(lakebase, pool_name)(instance_name="instance")


def test_asyncpg_engine_imports_and_initializes_without_psycopg():
    pytest.importorskip("sqlalchemy.ext.asyncio", exc_type=ImportError)
    pytest.importorskip("asyncpg")
    subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import asyncio
                import importlib.abc
                import sys
                from unittest.mock import MagicMock

                class BlockPsycopg(importlib.abc.MetaPathFinder):
                    def find_spec(self, fullname, path=None, target=None):
                        if fullname.split('.')[0] in ('psycopg', 'psycopg_pool'):
                            raise ModuleNotFoundError(fullname)

                sys.meta_path.insert(0, BlockPsycopg())
                from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy

                workspace = MagicMock()
                workspace.database.get_database_instance.return_value.read_write_dns = 'localhost'
                connector = AsyncLakebaseSQLAlchemy(
                    instance_name='test', username='test', workspace_client=workspace,
                    driver='asyncpg',
                )
                assert connector.engine.dialect.driver == 'asyncpg'
                assert 'psycopg' not in sys.modules
                asyncio.run(connector.engine.dispose())
                """
            ),
        ],
        check=True,
    )
