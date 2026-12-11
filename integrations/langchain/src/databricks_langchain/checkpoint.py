from __future__ import annotations

import asyncio
import json
import random
from typing import Any, AsyncIterator, Iterator, Sequence, cast

from databricks.sdk import WorkspaceClient
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    WRITES_IDX_MAP,
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
    get_serializable_checkpoint_metadata,
    writes_sort_key,
)
from langgraph.checkpoint.serde.types import TASKS, _DeltaSnapshot

try:
    from sqlalchemy import text
except ImportError:

    def text(query: str) -> Any:
        raise ImportError("Lakebase checkpoint and memory require databricks-langchain[memory]")


from databricks_langchain._lakebase_async import SyncLoop, make_lakebase

_MIGRATIONS = (
    "CREATE TABLE IF NOT EXISTS checkpoint_migrations (v INTEGER PRIMARY KEY)",
    """CREATE TABLE IF NOT EXISTS checkpoints (
        thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
        checkpoint_id TEXT NOT NULL, parent_checkpoint_id TEXT, type TEXT,
        checkpoint JSONB NOT NULL, metadata JSONB NOT NULL DEFAULT '{}',
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id))""",
    """CREATE TABLE IF NOT EXISTS checkpoint_blobs (
        thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
        channel TEXT NOT NULL, version TEXT NOT NULL, type TEXT NOT NULL, blob BYTEA,
        PRIMARY KEY (thread_id, checkpoint_ns, channel, version))""",
    """CREATE TABLE IF NOT EXISTS checkpoint_writes (
        thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '',
        checkpoint_id TEXT NOT NULL, task_id TEXT NOT NULL, idx INTEGER NOT NULL,
        channel TEXT NOT NULL, type TEXT, blob BYTEA NOT NULL,
        PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx))""",
    "ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP NOT NULL",
    "SELECT 1",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id)",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id)",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id)",
    "ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT ''",
)


class _CheckpointSaver(BaseCheckpointSaver[str]):
    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        schema: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        super().__init__()
        self._lakebase = make_lakebase(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            schema=schema,
            **pool_kwargs,
        )

    async def _setup(self) -> None:
        await self._lakebase.create_schema()
        async with self._lakebase.engine.connect() as connection:
            connection = await connection.execution_options(isolation_level="AUTOCOMMIT")
            await connection.execute(
                text(
                    "SELECT pg_advisory_lock(hashtext(current_schema()), hashtext('langgraph-checkpoint-migrations'))"
                )
            )
            try:
                await connection.execute(text(_MIGRATIONS[0]))
                version = (
                    await connection.execute(text("SELECT max(v) FROM checkpoint_migrations"))
                ).scalar()
                for index in range((version if version is not None else -1) + 1, len(_MIGRATIONS)):
                    await connection.execute(text(_MIGRATIONS[index]))
                    await connection.execute(
                        text(
                            "INSERT INTO checkpoint_migrations (v) VALUES (:version) ON CONFLICT DO NOTHING"
                        ),
                        {"version": index},
                    )
            finally:
                await connection.execute(
                    text(
                        "SELECT pg_advisory_unlock(hashtext(current_schema()), hashtext('langgraph-checkpoint-migrations'))"
                    )
                )

    async def _put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        identity = config["configurable"]
        thread_id = str(identity["thread_id"])
        namespace = identity.get("checkpoint_ns", "")
        values = checkpoint["channel_values"]
        stored = dict(checkpoint)
        stored["channel_values"] = {
            channel: value
            for channel, value in values.items()
            if value is None or isinstance(value, (str, int, float, bool))
        }
        stored["channel_values"].update(
            {
                channel: True
                for channel, value in values.items()
                if isinstance(value, _DeltaSnapshot)
            }
        )
        async with self._lakebase.engine.begin() as connection:
            for channel, version in new_versions.items():
                if channel not in values or (
                    not isinstance(values[channel], _DeltaSnapshot)
                    and (
                        values[channel] is None
                        or isinstance(values[channel], (str, int, float, bool))
                    )
                ):
                    continue
                kind, blob = self.serde.dumps_typed(values[channel])
                await connection.execute(
                    text("""INSERT INTO checkpoint_blobs
                    (thread_id, checkpoint_ns, channel, version, type, blob)
                    VALUES (:thread_id, :namespace, :channel, :version, :kind, :blob)
                    ON CONFLICT DO NOTHING"""),
                    {
                        "thread_id": thread_id,
                        "namespace": namespace,
                        "channel": channel,
                        "version": str(version),
                        "kind": kind,
                        "blob": blob,
                    },
                )
            await connection.execute(
                text("""INSERT INTO checkpoints
                (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id, checkpoint, metadata)
                VALUES (:thread_id, :namespace, :checkpoint_id, :parent, CAST(:checkpoint AS jsonb), CAST(:metadata AS jsonb))
                ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id) DO UPDATE
                SET checkpoint=EXCLUDED.checkpoint, metadata=EXCLUDED.metadata"""),
                {
                    "thread_id": thread_id,
                    "namespace": namespace,
                    "checkpoint_id": checkpoint["id"],
                    "parent": get_checkpoint_id(config),
                    "checkpoint": json.dumps(stored),
                    "metadata": json.dumps(get_serializable_checkpoint_metadata(config, metadata)),
                },
            )
        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": namespace,
                "checkpoint_id": checkpoint["id"],
            }
        }

    async def _put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str,
    ) -> None:
        identity = config["configurable"]
        conflict = (
            "DO UPDATE SET channel=EXCLUDED.channel, type=EXCLUDED.type, blob=EXCLUDED.blob"
            if all(channel in WRITES_IDX_MAP for channel, _ in writes)
            else "DO NOTHING"
        )
        async with self._lakebase.engine.begin() as connection:
            for index, (channel, value) in enumerate(writes):
                kind, blob = self.serde.dumps_typed(value)
                await connection.execute(
                    text(f"""INSERT INTO checkpoint_writes
                    (thread_id, checkpoint_ns, checkpoint_id, task_id, task_path, idx, channel, type, blob)
                    VALUES (:thread_id, :namespace, :checkpoint_id, :task_id, :task_path, :idx, :channel, :kind, :blob)
                    ON CONFLICT (thread_id, checkpoint_ns, checkpoint_id, task_id, idx) {conflict}"""),
                    {
                        "thread_id": str(identity["thread_id"]),
                        "namespace": identity.get("checkpoint_ns", ""),
                        "checkpoint_id": identity["checkpoint_id"],
                        "task_id": task_id,
                        "task_path": task_path,
                        "idx": WRITES_IDX_MAP.get(channel, index),
                        "channel": channel,
                        "kind": kind,
                        "blob": blob,
                    },
                )

    async def _list(
        self,
        config: RunnableConfig | None,
        metadata_filter: dict[str, Any] | None,
        before: RunnableConfig | None,
        limit: int | None,
    ) -> list[CheckpointTuple]:
        clauses = []
        params: dict[str, Any] = {}
        if config:
            identity = config["configurable"]
            clauses.append("thread_id = :thread_id")
            params["thread_id"] = str(identity["thread_id"])
            if identity.get("checkpoint_ns") is not None:
                clauses.append("checkpoint_ns = :namespace")
                params["namespace"] = identity["checkpoint_ns"]
            if get_checkpoint_id(config):
                clauses.append("checkpoint_id = :checkpoint_id")
                params["checkpoint_id"] = get_checkpoint_id(config)
        if metadata_filter:
            clauses.append("metadata @> CAST(:metadata AS jsonb)")
            params["metadata"] = json.dumps(metadata_filter)
        if before:
            clauses.append("checkpoint_id < :before")
            params["before"] = get_checkpoint_id(before)
        query = "SELECT * FROM checkpoints"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY checkpoint_id DESC"
        if limit is not None:
            query += " LIMIT :limit"
            params["limit"] = limit
        async with self._lakebase.engine.connect() as connection:
            await connection.execute(
                text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            )
            rows = (await connection.execute(text(query), params)).mappings().all()
            results = []
            for row in rows:
                identity = {
                    "thread_id": row["thread_id"],
                    "namespace": row["checkpoint_ns"],
                    "checkpoint_id": row["checkpoint_id"],
                }
                checkpoint = dict(row["checkpoint"])
                channel_values = dict(checkpoint.get("channel_values") or {})
                blobs = (
                    await connection.execute(
                        text("""SELECT channel, type, blob FROM checkpoint_blobs
                    WHERE thread_id=:thread_id AND checkpoint_ns=:namespace
                    AND version = CAST(:versions AS jsonb)->>channel"""),
                        {
                            **identity,
                            "versions": json.dumps(checkpoint.get("channel_versions", {})),
                        },
                    )
                ).mappings()
                for blob in blobs:
                    if blob["type"] != "empty":
                        channel_values[blob["channel"]] = self.serde.loads_typed(
                            (blob["type"], blob["blob"])
                        )
                if checkpoint.get("v", 0) < 4 and row["parent_checkpoint_id"]:
                    sends = (
                        (
                            await connection.execute(
                                text("""SELECT type, blob FROM checkpoint_writes
                        WHERE thread_id=:thread_id AND checkpoint_id=:parent AND channel=:channel
                        ORDER BY task_path, task_id, idx"""),
                                {
                                    "thread_id": row["thread_id"],
                                    "parent": row["parent_checkpoint_id"],
                                    "channel": TASKS,
                                },
                            )
                        )
                        .mappings()
                        .all()
                    )
                    if sends:
                        channel_values[TASKS] = [
                            self.serde.loads_typed((send["type"], send["blob"])) for send in sends
                        ]
                        checkpoint["channel_versions"][TASKS] = max(
                            checkpoint["channel_versions"].values(),
                            default=self.get_next_version(None, None),
                        )
                checkpoint["channel_values"] = channel_values
                writes = (
                    (
                        await connection.execute(
                            text("""SELECT task_id, task_path, idx, channel, type, blob FROM checkpoint_writes
                    WHERE thread_id=:thread_id AND checkpoint_ns=:namespace AND checkpoint_id=:checkpoint_id"""),
                            identity,
                        )
                    )
                    .mappings()
                    .all()
                )
                ordered = sorted(
                    writes,
                    key=lambda item: writes_sort_key(
                        item["task_path"], item["task_id"], item["idx"]
                    ),
                )
                current = {
                    "configurable": {
                        "thread_id": row["thread_id"],
                        "checkpoint_ns": row["checkpoint_ns"],
                        "checkpoint_id": row["checkpoint_id"],
                    }
                }
                parent = (
                    {
                        "configurable": {
                            **current["configurable"],
                            "checkpoint_id": row["parent_checkpoint_id"],
                        }
                    }
                    if row["parent_checkpoint_id"]
                    else None
                )
                results.append(
                    CheckpointTuple(
                        cast(RunnableConfig, current),
                        cast(Checkpoint, checkpoint),
                        row["metadata"],
                        cast(RunnableConfig | None, parent),
                        [
                            (
                                item["task_id"],
                                item["channel"],
                                self.serde.loads_typed((item["type"], item["blob"])),
                            )
                            for item in ordered
                        ],
                    )
                )
            return results

    async def _get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        identity = dict(config["configurable"])
        identity.setdefault("checkpoint_ns", "")
        rows = await self._list({"configurable": identity}, None, None, 1)
        return rows[0] if rows else None

    async def _delete_thread(self, thread_id: str) -> None:
        async with self._lakebase.engine.begin() as connection:
            for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                await connection.execute(
                    text(f"DELETE FROM {table} WHERE thread_id=:thread_id"),
                    {"thread_id": str(thread_id)},
                )

    async def _prune(self, thread_ids: Sequence[str], strategy: str) -> None:
        if isinstance(thread_ids, str):
            raise TypeError("thread_ids must be a sequence, not a string")
        if strategy not in ("delete", "keep_latest"):
            raise ValueError(f"Unknown prune strategy: {strategy!r}")
        if not thread_ids:
            return
        if strategy == "delete":
            async with self._lakebase.engine.begin() as connection:
                for thread_id in thread_ids:
                    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes"):
                        await connection.execute(
                            text(f"DELETE FROM {table} WHERE thread_id=:thread_id"),
                            {"thread_id": str(thread_id)},
                        )
            return
        async with self._lakebase.engine.connect() as connection:
            for thread_id in thread_ids:
                await self._check_delta(connection, str(thread_id))
        for thread_id in thread_ids:
            await self._prune_thread(str(thread_id))

    async def _check_delta(self, connection: Any, thread_id: str) -> None:
        delta = (
            await connection.execute(
                text("""SELECT EXISTS (
                    SELECT 1 FROM checkpoints c WHERE c.thread_id=:thread_id AND (
                      c.metadata ? 'counters_since_delta_snapshot'
                      OR c.metadata ? 'delta_writes_versioned'
                      OR EXISTS (
                        SELECT 1 FROM jsonb_each(c.checkpoint -> 'channel_values') AS value
                        JOIN checkpoint_blobs b
                          ON b.thread_id=c.thread_id AND b.checkpoint_ns=c.checkpoint_ns
                          AND b.channel=value.key
                          AND b.version=c.checkpoint -> 'channel_versions' ->> value.key
                        WHERE value.value='true'::jsonb
                      )
                    )
                )"""),
                {"thread_id": thread_id},
            )
        ).scalar()
        if delta:
            raise NotImplementedError(
                f"keep_latest can't prune threads that use a DeltaChannel: {thread_id}"
            )

    async def _prune_thread(self, thread_id: str) -> None:
        async with self._lakebase.engine.begin() as connection:
            await connection.execute(text("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ"))
            params = {"thread_id": thread_id}
            await self._check_delta(connection, thread_id)
            heads = (
                (
                    await connection.execute(
                        text("""SELECT DISTINCT ON (checkpoint_ns) checkpoint_ns, checkpoint_id,
                        parent_checkpoint_id, checkpoint, metadata
                        FROM checkpoints WHERE thread_id=:thread_id
                        ORDER BY checkpoint_ns, checkpoint_id DESC"""),
                        params,
                    )
                )
                .mappings()
                .all()
            )
            kept: dict[str, list[str]] = {}
            for head in heads:
                namespace = head["checkpoint_ns"]
                retained = [head["checkpoint_id"]]
                if head["checkpoint"].get("v", 0) < 4 and head["parent_checkpoint_id"]:
                    has_sends = (
                        await connection.execute(
                            text("""SELECT EXISTS(SELECT 1 FROM checkpoint_writes
                                WHERE thread_id=:thread_id AND checkpoint_ns=:namespace
                                AND checkpoint_id=:parent AND channel=:channel)"""),
                            {
                                **params,
                                "namespace": namespace,
                                "parent": head["parent_checkpoint_id"],
                                "channel": TASKS,
                            },
                        )
                    ).scalar()
                    if has_sends:
                        retained.append(head["parent_checkpoint_id"])
                kept[namespace] = retained
            root_ids = set(
                (
                    await connection.execute(
                        text(
                            "SELECT checkpoint_id FROM checkpoints WHERE thread_id=:thread_id AND checkpoint_ns=''"
                        ),
                        params,
                    )
                ).scalars()
            )
            for head in heads:
                namespace = head["checkpoint_ns"]
                namespace_params = {**params, "namespace": namespace}
                root = (head["metadata"].get("parents") or {}).get("")
                if ":" in namespace and root in root_ids and root not in kept.get("", ()):
                    for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
                        await connection.execute(
                            text(
                                f"DELETE FROM {table} WHERE thread_id=:thread_id AND checkpoint_ns=:namespace"
                            ),
                            namespace_params,
                        )
                    continue
                versions = (
                    (
                        await connection.execute(
                            text("""SELECT checkpoint_id, checkpoint -> 'channel_versions' AS versions
                            FROM checkpoints WHERE thread_id=:thread_id AND checkpoint_ns=:namespace"""),
                            namespace_params,
                        )
                    )
                    .mappings()
                    .all()
                )
                deleted = [row for row in versions if row["checkpoint_id"] not in kept[namespace]]
                referenced = {
                    (channel, str(version))
                    for row in versions
                    if row["checkpoint_id"] in kept[namespace]
                    for channel, version in (row["versions"] or {}).items()
                }
                freed = {
                    (channel, str(version))
                    for row in deleted
                    for channel, version in (row["versions"] or {}).items()
                } - referenced
                for row in deleted:
                    target = {**namespace_params, "checkpoint_id": row["checkpoint_id"]}
                    for table in ("checkpoints", "checkpoint_writes"):
                        await connection.execute(
                            text(
                                f"DELETE FROM {table} WHERE thread_id=:thread_id AND checkpoint_ns=:namespace AND checkpoint_id=:checkpoint_id"
                            ),
                            target,
                        )
                for channel, version in freed:
                    await connection.execute(
                        text("""DELETE FROM checkpoint_blobs
                            WHERE thread_id=:thread_id AND checkpoint_ns=:namespace
                            AND channel=:channel AND version=:version"""),
                        {**namespace_params, "channel": channel, "version": version},
                    )
                await connection.execute(
                    text("""UPDATE checkpoints SET parent_checkpoint_id=NULL
                        WHERE thread_id=:thread_id AND checkpoint_ns=:namespace
                        AND NOT (parent_checkpoint_id = ANY(CAST(:retained AS text[])))"""),
                    {**namespace_params, "retained": kept[namespace]},
                )

    def get_next_version(self, current: str | None, channel: None) -> str:
        version = int(str(current).split(".")[0]) if current is not None else 0
        return f"{version + 1:032}.{random.random():016}"


class CheckpointSaver(_CheckpointSaver):
    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        schema: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        super().__init__(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            schema=schema,
            **pool_kwargs,
        )
        self._loop = SyncLoop()

    def setup(self) -> None:
        self._loop.run(self._setup())

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._loop.run(self._get_tuple(config))

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return iter(self._loop.run(self._list(config, filter, before, limit)))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._loop.run(self._put(config, checkpoint, metadata, new_versions))

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._loop.run(self._put_writes(config, writes, task_id, task_path))

    def delete_thread(self, thread_id: str) -> None:
        self._loop.run(self._delete_thread(thread_id))

    def prune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        self._loop.run(self._prune(thread_ids, strategy))

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await asyncio.wrap_future(self._loop.submit(self._get_tuple(config)))

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in await asyncio.wrap_future(
            self._loop.submit(self._list(config, filter, before, limit))
        ):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await asyncio.wrap_future(
            self._loop.submit(self._put(config, checkpoint, metadata, new_versions))
        )

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await asyncio.wrap_future(
            self._loop.submit(self._put_writes(config, writes, task_id, task_path))
        )

    async def adelete_thread(self, thread_id: str) -> None:
        await asyncio.wrap_future(self._loop.submit(self._delete_thread(thread_id)))

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        await asyncio.wrap_future(self._loop.submit(self._prune(thread_ids, strategy)))

    def __enter__(self) -> CheckpointSaver:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        try:
            self._loop.run(self._lakebase.engine.dispose())
        finally:
            self._loop.close()
        return False


class AsyncCheckpointSaver(_CheckpointSaver):
    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        schema: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        super().__init__(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            schema=schema,
            **pool_kwargs,
        )
        self._event_loop = asyncio.get_running_loop()

    def _run_sync(self, coroutine: Any) -> Any:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._event_loop:
            coroutine.close()
            raise RuntimeError("Use the async checkpoint methods from the event loop")
        return asyncio.run_coroutine_threadsafe(coroutine, self._event_loop).result()

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self._run_sync(self._get_tuple(config))

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        return iter(self._run_sync(self._list(config, filter, before, limit)))

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self._run_sync(self._put(config, checkpoint, metadata, new_versions))

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self._run_sync(self._put_writes(config, writes, task_id, task_path))

    def delete_thread(self, thread_id: str) -> None:
        self._run_sync(self._delete_thread(thread_id))

    def prune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        self._run_sync(self._prune(thread_ids, strategy))

    async def setup(self) -> None:
        await self._setup()

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return await self._get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in await self._list(config, filter, before, limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return await self._put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        await self._put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        await self._delete_thread(thread_id)

    async def aprune(self, thread_ids: Sequence[str], *, strategy: str = "keep_latest") -> None:
        await self._prune(thread_ids, strategy)

    async def __aenter__(self) -> AsyncCheckpointSaver:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        await self._lakebase.engine.dispose()
        return False
