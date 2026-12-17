from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from databricks_langchain import AsyncCheckpointSaver, CheckpointSaver


@pytest.fixture
def lakebase(monkeypatch):
    factory = MagicMock()
    factory.return_value.engine.dispose = AsyncMock()
    factory.return_value.create_schema = AsyncMock()
    monkeypatch.setattr("databricks_langchain.checkpoint.make_lakebase", factory)
    return factory


@pytest.mark.parametrize(
    "options",
    [
        {"instance_name": "instance"},
        {"autoscaling_endpoint": "projects/project/branches/main/endpoints/endpoint"},
        {"project": "project", "branch": "main"},
    ],
)
def test_checkpoint_constructor_forwards_lakebase_options(lakebase, options):
    workspace = MagicMock()
    with CheckpointSaver(workspace_client=workspace, schema="Schema", max_size=4, **options):
        lakebase.assert_called_once()
        passed = lakebase.call_args.kwargs
        assert passed["workspace_client"] is workspace
        assert passed["schema"] == "Schema"
        assert passed["max_size"] == 4
        for name, value in options.items():
            assert passed[name] == value


def test_checkpoint_sync_calls_and_close(lakebase):
    with CheckpointSaver(instance_name="instance") as saver:
        with (
            patch.object(saver, "_setup", new_callable=AsyncMock) as setup,
            patch.object(saver, "_get_tuple", new_callable=AsyncMock, return_value="saved"),
        ):
            saver.setup()
            assert saver.get_tuple({"configurable": {"thread_id": "thread"}}) == "saved"
            setup.assert_awaited_once()
    lakebase.return_value.engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_checkpoint_async_calls_and_close(lakebase):
    async with AsyncCheckpointSaver(instance_name="instance") as saver:
        with (
            patch.object(saver, "_setup", new_callable=AsyncMock) as setup,
            patch.object(saver, "_get_tuple", new_callable=AsyncMock, return_value="saved"),
        ):
            await saver.setup()
            assert await saver.aget_tuple({"configurable": {"thread_id": "thread"}}) == "saved"
            setup.assert_awaited_once()
    lakebase.return_value.engine.dispose.assert_awaited_once()


@pytest.mark.asyncio
async def test_sync_saver_async_operations_use_its_loop(lakebase):
    with CheckpointSaver(instance_name="instance") as saver:
        with patch.object(saver, "_get_tuple", new_callable=AsyncMock, return_value="saved"):
            assert await saver.aget_tuple({"configurable": {"thread_id": "thread"}}) == "saved"
