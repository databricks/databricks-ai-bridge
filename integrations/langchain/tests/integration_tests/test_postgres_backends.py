from __future__ import annotations

import asyncio
import json
import os
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Annotated, TypedDict, cast

import pytest
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import RunnableConfig
from langgraph._internal._typing import TypedDictLikeV1
from langgraph.channels.delta import DeltaChannel
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.serde.types import TASKS, _DeltaSnapshot
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

try:
    from sqlalchemy import event, text
    from sqlalchemy.ext.asyncio import create_async_engine
except ImportError:
    if os.environ.get("DATABRICKS_LANGCHAIN_TEST_POSTGRES_URL"):
        raise

from databricks_langchain import (
    AsyncCheckpointSaver,
    AsyncDatabricksStore,
    CheckpointSaver,
    DatabricksStore,
)
from databricks_langchain._lakebase_async import _configure_idle_timeout, make_lakebase

DATABASE_URL = os.environ.get("DATABRICKS_LANGCHAIN_TEST_POSTGRES_URL", "")
pytestmark = pytest.mark.skipif(
    not DATABASE_URL, reason="DATABRICKS_LANGCHAIN_TEST_POSTGRES_URL is not set"
)


class LocalLakebase:
    def __init__(self, url: str, schema: str) -> None:
        self.schema = schema
        self.engine = create_async_engine(
            url.replace("postgresql://", "postgresql+asyncpg://", 1),
            connect_args={"server_settings": {"search_path": f'"{schema}",public'}},
        )

    async def create_schema(self) -> None:
        async with self.engine.begin() as connection:
            await connection.execute(text(f'CREATE SCHEMA IF NOT EXISTS "{self.schema}"'))


@pytest.fixture
def database(monkeypatch):
    schema = "langgraph_test_" + uuid.uuid4().hex
    monkeypatch.setattr(
        "databricks_langchain.checkpoint.make_lakebase",
        lambda **kwargs: LocalLakebase(DATABASE_URL, schema),
    )
    monkeypatch.setattr(
        "databricks_langchain.store.make_lakebase",
        lambda **kwargs: LocalLakebase(DATABASE_URL, schema),
    )
    yield schema

    async def drop() -> None:
        engine = create_async_engine(
            DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
        )
        async with engine.begin() as connection:
            await connection.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        await engine.dispose()

    asyncio.run(drop())


class State(TypedDict):
    count: int


def reduce_delta(state, updates):
    result = list(state)
    for update in updates:
        result.extend(update)
    return result


class DeltaState(TypedDict):
    values: Annotated[list[int], DeltaChannel(reduce_delta, snapshot_frequency=3)]


def increment(state: State) -> dict:
    return {"count": state["count"] + 1}


def graph(saver):
    builder = StateGraph(cast(type[TypedDictLikeV1], State))
    builder.add_node("increment", increment)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)
    return builder.compile(checkpointer=saver)


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0] if "apple" in value else [0.0, 1.0] for value in texts]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def test_sync_checkpoint_resume_and_memory(database):
    config: RunnableConfig = {"configurable": {"thread_id": "thread"}}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert graph(saver).invoke({"count": 1}, config) == {"count": 2}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert graph(saver).get_state(config).values == {"count": 2}
        assert graph(saver).invoke({"count": 4}, config) == {"count": 5}
        assert len(list(saver.list(config))) >= 4
    store = DatabricksStore(
        instance_name="test",
        embeddings=TestEmbeddings(),
        embedding_dims=2,
        embedding_fields=["text"],
    )
    try:
        store.setup()
        store.put(("users", "alice"), "one", {"text": "apple", "kind": "fruit"})
        store.put(("users", "alice"), "two", {"text": "banana", "kind": "fruit"})
        item = store.get(("users", "alice"), "one")
        assert item is not None
        assert item.value["text"] == "apple"
        assert store.search(("users",), query="apple", filter={"kind": "fruit"})[0].key == "one"
        assert store.list_namespaces(prefix=("users",)) == [("users", "alice")]
        store.put(("users", "alice"), "one", {"text": "banana", "kind": "fruit"})
        store.put(("users", "alice"), "two", {"text": "apple", "kind": "fruit"})
        assert store.search(("users",), query="apple")[0].key == "two"
        store.delete(("users", "alice"), "two")
        assert [item.key for item in store.search(("users",), query="apple")] == ["one"]
    finally:
        store.close()


@pytest.mark.asyncio
async def test_async_checkpoint_and_memory(database):
    config: RunnableConfig = {"configurable": {"thread_id": "async-thread"}}
    async with AsyncCheckpointSaver(instance_name="test") as saver:
        await saver.setup()
        assert await graph(saver).ainvoke({"count": 5}, config) == {"count": 6}
    async with AsyncCheckpointSaver(instance_name="test") as saver:
        await saver.setup()
        assert (await graph(saver).aget_state(config)).values == {"count": 6}
    async with AsyncDatabricksStore(instance_name="test") as store:
        await store.setup()
        await store.aput(("async",), "key", {"value": 1})
        item = await store.aget(("async",), "key")
        assert item is not None
        assert item.value == {"value": 1}
        assert (await store.asearch(("async",), filter={"value": 1}))[0].key == "key"


def test_resume_after_interrupt(database):
    def wait_for_answer(state: State) -> dict:
        return {"count": state["count"] + interrupt("continue?")}

    def make_graph(saver):
        builder = StateGraph(cast(type[TypedDictLikeV1], State))
        builder.add_node("wait", wait_for_answer)
        builder.add_edge(START, "wait")
        builder.add_edge("wait", END)
        return builder.compile(checkpointer=saver)

    config: RunnableConfig = {"configurable": {"thread_id": "interrupted"}}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert (
            make_graph(saver).invoke({"count": 5}, config)["__interrupt__"][0].value == "continue?"
        )
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert make_graph(saver).invoke(Command(resume=3), config) == {"count": 8}


def test_checkpoint_list_filter_before_limit_and_write_retries(database):
    config: RunnableConfig = {"configurable": {"thread_id": "history", "checkpoint_ns": ""}}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        saved_configs = []
        current = config
        for index in range(4):
            checkpoint = empty_checkpoint()
            current = saver.put(
                current,
                checkpoint,
                {"source": "input" if index % 2 == 0 else "loop", "step": index},
                {},
            )
            saved_configs.append(current)
        matches = list(
            saver.list(config, filter={"source": "input"}, before=saved_configs[3], limit=1)
        )
        assert [item.config["configurable"]["checkpoint_id"] for item in matches] == [
            saved_configs[2]["configurable"]["checkpoint_id"]
        ]
        target = saved_configs[-1]
        saver.put_writes(target, [("__error__", "old")], "task-b", "second")
        saver.put_writes(target, [("__error__", "new")], "task-b", "second")
        saver.put_writes(target, [("regular", "first")], "task-a", "first")
        saver.put_writes(target, [("regular", "ignored")], "task-a", "first")
        saved = saver.get_tuple(target)
        assert saved is not None
        assert saved.pending_writes == [
            ("task-a", "regular", "first"),
            ("task-b", "__error__", "new"),
        ]


def test_delta_channel_reconstructs_across_reopen_and_snapshot(database):
    def make_delta_graph(saver):
        builder = StateGraph(cast(type[TypedDictLikeV1], DeltaState))
        builder.add_node("append", lambda state: {"values": [2]})
        builder.add_edge(START, "append")
        builder.add_edge("append", END)
        return builder.compile(checkpointer=saver)

    config: RunnableConfig = {"configurable": {"thread_id": "delta-replay"}}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert make_delta_graph(saver).invoke({"values": [1]}, config) == {"values": [1, 2]}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert make_delta_graph(saver).get_state(config).values == {"values": [1, 2]}
        assert make_delta_graph(saver).invoke({"values": [3]}, config) == {"values": [1, 2, 3, 2]}

        async def has_snapshot() -> bool:
            async with saver._lakebase.engine.connect() as connection:
                result = await connection.execute(
                    text("""SELECT EXISTS (
                        SELECT 1 FROM checkpoints
                        WHERE thread_id='delta-replay' AND checkpoint -> 'channel_values' -> 'values' = 'true'::jsonb
                    )""")
                )
                return bool(result.scalar())

        assert saver._loop.run(has_snapshot())
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        assert make_delta_graph(saver).get_state(config).values == {"values": [1, 2, 3, 2]}


@pytest.mark.asyncio
async def test_concurrent_memory_and_ttl(database):
    async with AsyncDatabricksStore(instance_name="test", ttl={"omit_expired": True}) as store:
        await store.setup()
        await asyncio.gather(
            *(store.aput(("users",), str(index), {"number": index}) for index in range(12))
        )
        assert len(await store.asearch(("users",), limit=20)) == 12
        await store.aput(("users",), "expired", {"number": 15}, ttl=-1)
        assert await store.aget(("users",), "expired", refresh_ttl=False) is None
        assert not await store.asearch(("users",), filter={"number": 15}, refresh_ttl=False)
        assert await store.sweep_ttl() == 1


@pytest.mark.asyncio
async def test_memory_update_delete_namespace_wildcards_and_pagination(database):
    async with AsyncDatabricksStore(instance_name="test") as store:
        await store.setup()
        await store.aput(("users", "alice", "notes"), "one", {"status": "old"})
        await store.aput(("users", "alice", "notes"), "one", {"status": "new"})
        await store.aput(("users", "bob", "notes"), "two", {"status": "new"})
        await store.aput(("users", "carol", "tasks"), "three", {"status": "new"})
        item = await store.aget(("users", "alice", "notes"), "one")
        assert item is not None
        assert item.value == {"status": "new"}
        assert len(await store.asearch(("users",), filter={"status": "new"})) == 3
        assert await store.alist_namespaces(
            prefix=("users", "*"), suffix=("notes",), limit=1, offset=1
        ) == [("users", "bob", "notes")]
        await store.adelete(("users", "alice", "notes"), "one")
        assert await store.aget(("users", "alice", "notes"), "one") is None
        assert len(await store.asearch(("users",), filter={"status": "new"})) == 2


@pytest.mark.asyncio
async def test_default_ttl_and_refresh_on_get_and_search(database):
    async with AsyncDatabricksStore(
        instance_name="test", ttl={"default_ttl": 5, "omit_expired": True}
    ) as store:
        await store.setup()
        await store.aput(("ttl",), "item", {"status": "active"})
        async with store._lakebase.engine.begin() as connection:
            original = (
                (
                    await connection.execute(
                        text(
                            "SELECT ttl_minutes, expires_at > now() + interval '4 minutes' AS valid FROM store WHERE prefix='ttl' AND key='item'"
                        )
                    )
                )
                .mappings()
                .one()
            )
            assert original["ttl_minutes"] == 5
            assert original["valid"]
            await connection.execute(
                text(
                    "UPDATE store SET expires_at=now()+interval '10 seconds' WHERE prefix='ttl' AND key='item'"
                )
            )
        await store.aget(("ttl",), "item", refresh_ttl=False)
        async with store._lakebase.engine.connect() as connection:
            assert (
                await connection.execute(
                    text(
                        "SELECT expires_at < now()+interval '20 seconds' FROM store WHERE prefix='ttl' AND key='item'"
                    )
                )
            ).scalar()
        await store.aget(("ttl",), "item", refresh_ttl=True)
        async with store._lakebase.engine.begin() as connection:
            assert (
                await connection.execute(
                    text(
                        "SELECT expires_at > now()+interval '4 minutes' FROM store WHERE prefix='ttl' AND key='item'"
                    )
                )
            ).scalar()
            await connection.execute(
                text(
                    "UPDATE store SET expires_at=now()+interval '10 seconds' WHERE prefix='ttl' AND key='item'"
                )
            )
        await store.asearch(("ttl",), refresh_ttl=True)
        async with store._lakebase.engine.connect() as connection:
            assert (
                await connection.execute(
                    text(
                        "SELECT expires_at > now()+interval '4 minutes' FROM store WHERE prefix='ttl' AND key='item'"
                    )
                )
            ).scalar()


def test_reads_upstream_checkpoint_layout(database):
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        checkpoint = empty_checkpoint()
        checkpoint["channel_versions"] = {"payload": "1"}
        checkpoint["channel_values"] = {"inline": 42}
        kind, blob = saver.serde.dumps_typed({"source": ["upstream"]})

        async def seed() -> None:
            lakebase = LocalLakebase(DATABASE_URL, database)
            async with lakebase.engine.begin() as connection:
                await connection.execute(
                    text("""INSERT INTO checkpoints
                        (thread_id, checkpoint_ns, checkpoint_id, checkpoint, metadata)
                        VALUES ('legacy', '', :checkpoint_id, CAST(:checkpoint AS jsonb), CAST(:metadata AS jsonb))"""),
                    {
                        "checkpoint_id": checkpoint["id"],
                        "checkpoint": json.dumps(checkpoint),
                        "metadata": json.dumps({"source": "legacy"}),
                    },
                )
                await connection.execute(
                    text("""INSERT INTO checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                        VALUES ('legacy', '', 'payload', '1', :kind, :blob)"""),
                    {"kind": kind, "blob": blob},
                )
                await connection.execute(
                    text("""INSERT INTO store (prefix,key,value)
                        VALUES ('legacy.users','profile',CAST(:value AS jsonb))"""),
                    {"value": json.dumps({"source": "legacy"})},
                )
            await lakebase.engine.dispose()

        store = DatabricksStore(instance_name="test")
        try:
            store.setup()
            asyncio.run(seed())
            loaded = saver.get_tuple({"configurable": {"thread_id": "legacy"}})
            assert loaded is not None
            assert loaded.checkpoint["channel_values"] == {
                "inline": 42,
                "payload": {"source": ["upstream"]},
            }
            assert loaded.metadata["source"] == "legacy"
            item = store.get(("legacy", "users"), "profile")
            assert item is not None
            assert item.value == {"source": "legacy"}
        finally:
            store.close()


def test_checkpoint_load_is_consistent_during_delete(database):
    class SnapshotState(TypedDict):
        values: list[int]

    config: RunnableConfig = {"configurable": {"thread_id": "snapshot"}}
    selected = threading.Event()
    proceed = threading.Event()
    with CheckpointSaver(instance_name="test") as reader:
        reader.setup()
        builder = StateGraph(cast(type[TypedDictLikeV1], SnapshotState))
        builder.add_node("add", lambda state: {"values": state["values"] + [2]})
        builder.add_edge(START, "add")
        builder.add_edge("add", END)
        builder.compile(checkpointer=reader).invoke(cast(TypedDictLikeV1, {"values": [1]}), config)

        def pause_blob_query(connection, cursor, statement, parameters, context, executemany):
            if "SELECT channel, type, blob FROM checkpoint_blobs" in statement:
                selected.set()
                if not proceed.wait(timeout=10):
                    raise TimeoutError("checkpoint reader was not released")

        event.listen(reader._lakebase.engine.sync_engine, "before_cursor_execute", pause_blob_query)
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(reader.get_tuple, config)
            try:
                assert selected.wait(timeout=10)
                with CheckpointSaver(instance_name="test") as writer:
                    writer.delete_thread("snapshot")
            finally:
                proceed.set()
            saved = pending.result(timeout=10)
        assert saved is not None
        assert saved.checkpoint["channel_values"]["values"] == [1, 2]
        assert reader.get_tuple(config) is None


def test_prune_keeps_latest_and_rejects_delta(database):
    config: RunnableConfig = {"configurable": {"thread_id": "prune"}}
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        graph(saver).invoke({"count": 1}, config)
        graph(saver).invoke({"count": 5}, config)
        assert len(list(saver.list(config))) > 1
        saver.prune(["prune"])
        saved = list(saver.list(config))
        assert len(saved) == 1
        assert saved[0].checkpoint["channel_values"]["count"] == 6
        assert saved[0].parent_config is None
        delta = empty_checkpoint()
        saver.put(
            {"configurable": {"thread_id": "delta", "checkpoint_ns": ""}},
            delta,
            {"counters_since_delta_snapshot": {}},
            {},
        )
        with pytest.raises(NotImplementedError, match="DeltaChannel"):
            saver.prune(["delta"])
        assert saver.get_tuple({"configurable": {"thread_id": "delta"}}) is not None
        graph(saver).invoke({"count": 10}, config)
        history_before = len(list(saver.list(config)))
        with pytest.raises(NotImplementedError, match="DeltaChannel"):
            saver.prune(["prune", "delta"])
        assert len(list(saver.list(config))) == history_before
        saver.prune(["prune", "delta"], strategy="delete")
        assert saver.get_tuple(config) is None
        assert saver.get_tuple({"configurable": {"thread_id": "delta"}}) is None


@pytest.mark.asyncio
async def test_concurrent_prune_preserves_latest(database):
    config: RunnableConfig = {"configurable": {"thread_id": "concurrent-prune"}}
    async with AsyncCheckpointSaver(instance_name="test") as saver:
        await saver.setup()
        await graph(saver).ainvoke({"count": 1}, config)
        await graph(saver).ainvoke({"count": 2}, config)
        outcomes = await asyncio.gather(
            saver.aprune(["concurrent-prune"]),
            saver.aprune(["concurrent-prune"]),
            return_exceptions=True,
        )
        assert any(outcome is None for outcome in outcomes)
        saved = await saver.aget_tuple(config)
        assert saved is not None
        assert saved.checkpoint["channel_values"]["count"] == 3


def test_prune_preserves_legacy_pending_sends_and_removes_old_subgraph(database):
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        root: RunnableConfig = {"configurable": {"thread_id": "legacy-prune", "checkpoint_ns": ""}}
        obsolete = empty_checkpoint()
        obsolete_config = saver.put(root, obsolete, {}, {})
        parent = empty_checkpoint()
        parent["v"] = 3
        parent_config = saver.put(obsolete_config, parent, {}, {})
        saver.put_writes(parent_config, [(TASKS, "pending")], "task")
        subgraph = empty_checkpoint()
        subgraph_config: RunnableConfig = {
            "configurable": {"thread_id": "legacy-prune", "checkpoint_ns": "child:task"}
        }
        saver.put(subgraph_config, subgraph, {"parents": {"": obsolete["id"]}}, {})
        child = empty_checkpoint()
        child["v"] = 3
        saver.put(parent_config, child, {}, {})
        saver.prune(["legacy-prune"])
        retained = list(saver.list(root))
        assert len(retained) == 2
        assert retained[0].checkpoint["channel_values"][TASKS] == ["pending"]
        assert saver.get_tuple(subgraph_config) is None


def test_prune_rejects_delta_snapshot_without_metadata(database):
    with CheckpointSaver(instance_name="test") as saver:
        saver.setup()
        checkpoint = empty_checkpoint()
        checkpoint["channel_values"] = {"delta": _DeltaSnapshot([1])}
        checkpoint["channel_versions"] = {"delta": "1"}
        saver.put(
            {"configurable": {"thread_id": "delta-blob", "checkpoint_ns": ""}},
            checkpoint,
            {},
            {"delta": "1"},
        )
        with pytest.raises(NotImplementedError, match="DeltaChannel"):
            saver.prune(["delta-blob"])
        primitive = empty_checkpoint()
        primitive["channel_values"] = {"flag": True}
        primitive["channel_versions"] = {"flag": "1"}
        saver.put(
            {"configurable": {"thread_id": "boolean", "checkpoint_ns": ""}},
            primitive,
            {},
            {"flag": "1"},
        )
        saver.prune(["boolean"])
        saved = saver.get_tuple({"configurable": {"thread_id": "boolean"}})
        assert saved is not None
        assert saved.checkpoint["channel_values"]["flag"] is True


@pytest.mark.asyncio
async def test_idle_connections_are_replaced(database):
    lakebase = LocalLakebase(DATABASE_URL, database)
    _configure_idle_timeout(lakebase, 0.01)
    try:
        async with lakebase.engine.connect() as connection:
            first_pid = (await connection.execute(text("SELECT pg_backend_pid()"))).scalar()
        await asyncio.sleep(0.05)
        async with lakebase.engine.connect() as connection:
            next_pid = (await connection.execute(text("SELECT pg_backend_pid()"))).scalar()
        assert first_pid != next_pid
    finally:
        await lakebase.engine.dispose()


@pytest.mark.asyncio
async def test_zero_minimum_closes_idle_connections_and_bounds_concurrency(database, monkeypatch):
    from sqlalchemy.exc import TimeoutError as PoolTimeout

    def local_factory(**options):
        engine = create_async_engine(
            DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1),
            pool_size=options["pool_size"],
            max_overflow=options["max_overflow"],
            pool_timeout=options["pool_timeout"],
        )
        return SimpleNamespace(engine=engine)

    monkeypatch.setattr(
        "databricks_langchain._lakebase_async.AsyncLakebaseSQLAlchemy", local_factory
    )
    lakebase = make_lakebase(instance_name="test", min_size=0, max_size=2, timeout=0.1)
    observer = create_async_engine(
        DATABASE_URL.replace("postgresql://", "postgresql+asyncpg://", 1)
    )
    try:
        async with lakebase.engine.connect() as connection:
            first_pid = (await connection.execute(text("SELECT pg_backend_pid()"))).scalar()
        async with observer.connect() as connection:
            active = (
                await connection.execute(
                    text("SELECT count(*) FROM pg_stat_activity WHERE pid=:pid"), {"pid": first_pid}
                )
            ).scalar()
        assert active == 0
        async with lakebase.engine.connect() as first, lakebase.engine.connect() as second:
            await first.execute(text("SELECT 1"))
            await second.execute(text("SELECT 1"))
            with pytest.raises(PoolTimeout):
                async with lakebase.engine.connect():
                    pass
    finally:
        await lakebase.engine.dispose()
        await observer.dispose()
