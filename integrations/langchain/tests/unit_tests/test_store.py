from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from langgraph.store.base import GetOp

from databricks_langchain import AsyncDatabricksStore, DatabricksStore
from databricks_langchain._lakebase_async import make_lakebase


@pytest.fixture
def lakebase(monkeypatch):
    factory = MagicMock()
    factory.return_value.engine.dispose = AsyncMock()
    factory.return_value.create_schema = AsyncMock()
    monkeypatch.setattr("databricks_langchain.store.make_lakebase", factory)
    return factory


@pytest.mark.parametrize(
    "options",
    [
        {"instance_name": "instance"},
        {"autoscaling_endpoint": "projects/project/branches/main/endpoints/endpoint"},
        {"project": "project", "branch": "main"},
    ],
)
def test_store_constructor_forwards_lakebase_options(lakebase, options):
    workspace = MagicMock()
    store = DatabricksStore(workspace_client=workspace, schema="Schema", max_size=4, **options)
    try:
        passed = lakebase.call_args.kwargs
        assert passed["workspace_client"] is workspace
        assert passed["schema"] == "Schema"
        assert passed["max_size"] == 4
        for name, value in options.items():
            assert passed[name] == value
    finally:
        store.close()


def test_store_embedding_configuration(lakebase):
    embeddings = MagicMock()
    store = DatabricksStore(
        instance_name="instance",
        embeddings=embeddings,
        embedding_dims=2,
        embedding_fields=["content"],
    )
    try:
        assert store.index_config == {"dims": 2, "embed": embeddings, "fields": ["content"]}
    finally:
        store.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("store_type", [DatabricksStore, AsyncDatabricksStore])
async def test_endpoint_embeddings_and_override_warning(lakebase, monkeypatch, store_type):
    factory = MagicMock()
    monkeypatch.setattr("databricks_langchain.store.DatabricksEmbeddings", factory)
    store = store_type(instance_name="instance", embedding_endpoint="endpoint", embedding_dims=3)
    try:
        factory.assert_called_once_with(endpoint="endpoint")
        assert store.embeddings is factory.return_value
        assert store.index_config["dims"] == 3
    finally:
        if isinstance(store, AsyncDatabricksStore):
            await store.__aexit__(None, None, None)
        else:
            store.close()
    supplied = MagicMock()
    with pytest.warns(UserWarning, match="Both 'embeddings' and 'embedding_endpoint'"):
        store = store_type(
            instance_name="instance",
            embedding_endpoint="endpoint",
            embeddings=supplied,
            embedding_dims=3,
        )
    try:
        assert store.embeddings is supplied
        factory.assert_called_once()
    finally:
        if isinstance(store, AsyncDatabricksStore):
            await store.__aexit__(None, None, None)
        else:
            store.close()


@pytest.mark.parametrize("store_type", [DatabricksStore, AsyncDatabricksStore])
def test_store_requires_embedding_dimensions(lakebase, store_type):
    with pytest.raises(ValueError, match="embedding_dims"):
        store_type(instance_name="instance", embeddings=MagicMock())


def test_store_batch_and_close(lakebase):
    store = DatabricksStore(instance_name="instance")
    try:
        with (
            patch.object(store, "_setup", new_callable=AsyncMock) as setup,
            patch.object(store, "_batch", new_callable=AsyncMock, return_value=["value"]),
        ):
            store.setup()
            assert store.batch([GetOp(("users",), "key")]) == ["value"]
            setup.assert_awaited_once()
    finally:
        store.close()
    lakebase.return_value.engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_async_store_batch_and_close(lakebase):
    async with AsyncDatabricksStore(instance_name="instance") as store:
        with (
            patch.object(store, "_setup", new_callable=AsyncMock) as setup,
            patch.object(store, "_batch", new_callable=AsyncMock, return_value=["value"]),
        ):
            await store.setup()
            assert await store.abatch([GetOp(("users",), "key")]) == ["value"]
            setup.assert_awaited_once()
    lakebase.return_value.engine.dispose.assert_awaited_once()


def test_pool_options_are_mapped_and_unknown_options_fail(monkeypatch):
    pytest.importorskip("asyncpg")
    pytest.importorskip("greenlet")
    pytest.importorskip("sqlalchemy.ext.asyncio")
    factory = MagicMock()
    monkeypatch.setattr("databricks_langchain._lakebase_async.AsyncLakebaseSQLAlchemy", factory)
    configure_idle = MagicMock()
    monkeypatch.setattr(
        "databricks_langchain._lakebase_async._configure_idle_timeout", configure_idle
    )
    make_lakebase(instance_name="instance", min_size=2, max_size=5, timeout=7)
    assert factory.call_args.kwargs == {
        "driver": "asyncpg",
        "instance_name": "instance",
        "pool_size": 2,
        "max_overflow": 3,
        "pool_timeout": 7,
    }
    with pytest.raises(TypeError, match="Unsupported Lakebase pool options: configure"):
        make_lakebase(instance_name="instance", configure=object())
    make_lakebase(instance_name="instance", max_idle=12, max_lifetime=600)
    assert factory.call_args.kwargs["pool_size"] == 1
    assert factory.call_args.kwargs["max_overflow"] == 9
    assert factory.call_args.kwargs["pool_recycle"] == 600
    configure_idle.assert_called_with(factory.return_value, 12, close_on_checkin=False)
    with pytest.raises(ValueError, match="max_size"):
        make_lakebase(instance_name="instance", min_size=0, max_size=None)
