from __future__ import annotations

import asyncio
import json
import warnings
from collections.abc import Iterable
from typing import Any, cast

from databricks.sdk import WorkspaceClient
from langchain_core.embeddings import Embeddings
from langgraph.store.base import (
    BaseStore,
    GetOp,
    Item,
    ListNamespacesOp,
    Op,
    PutOp,
    Result,
    SearchItem,
    SearchOp,
    TTLConfig,
    get_text_at_path,
    validate_op_namespace,
)

try:
    from sqlalchemy import text
except ImportError:

    def text(query: str) -> Any:
        raise ImportError("Lakebase checkpoint and memory require databricks-langchain[memory]")


from databricks_langchain._lakebase_async import SyncLoop, make_lakebase
from databricks_langchain.embeddings import DatabricksEmbeddings

_MIGRATIONS = (
    """CREATE TABLE IF NOT EXISTS store (
        prefix text NOT NULL, key text NOT NULL, value jsonb NOT NULL,
        created_at timestamptz DEFAULT CURRENT_TIMESTAMP,
        updated_at timestamptz DEFAULT CURRENT_TIMESTAMP, PRIMARY KEY (prefix, key))""",
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS store_prefix_idx ON store USING btree (prefix text_pattern_ops)",
    "ALTER TABLE store ADD COLUMN IF NOT EXISTS expires_at timestamptz, ADD COLUMN IF NOT EXISTS ttl_minutes INT",
    "CREATE INDEX IF NOT EXISTS idx_store_expires_at ON store (expires_at) WHERE expires_at IS NOT NULL",
)


def _item(row: Any, search: bool = False) -> Item:
    if search:
        return SearchItem(
            namespace=tuple(row["prefix"].split(".")),
            key=row["key"],
            value=row["value"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            score=row["score"],
        )
    return Item(
        namespace=tuple(row["prefix"].split(".")),
        key=row["key"],
        value=row["value"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _vector(vector: list[float]) -> str:
    return "[" + ",".join(str(float(value)) for value in vector) + "]"


class _Store(BaseStore):
    supports_ttl = True

    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        embedding_endpoint: str | None = None,
        embedding_dims: int | None = None,
        embedding_fields: list[str] | None = None,
        embeddings: Embeddings | None = None,
        schema: str | None = None,
        ttl: TTLConfig | None = None,
        **pool_kwargs: Any,
    ) -> None:
        if embeddings is not None and embedding_endpoint is not None:
            warnings.warn(
                "Both 'embeddings' and 'embedding_endpoint' were specified. Using the provided 'embeddings' instance.",
                UserWarning,
                stacklevel=2,
            )
        if (embeddings is not None or embedding_endpoint is not None) and not embedding_dims:
            raise ValueError("embedding_dims is required when embeddings are configured")
        if embedding_dims is not None and embedding_dims <= 0:
            raise ValueError("embedding_dims must be positive")
        self.embeddings = (
            embeddings
            if embeddings is not None
            else DatabricksEmbeddings(endpoint=embedding_endpoint)
            if embedding_endpoint
            else None
        )
        self.index_config: dict[str, Any] | None = (
            {"dims": embedding_dims, "embed": self.embeddings, "fields": embedding_fields or ["$"]}
            if self.embeddings
            else None
        )
        self.ttl_config = ttl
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
                    "SELECT pg_advisory_lock(hashtext(current_schema()), hashtext('langgraph-store-migrations'))"
                )
            )
            try:
                await connection.execute(
                    text("CREATE TABLE IF NOT EXISTS store_migrations (v INTEGER PRIMARY KEY)")
                )
                version = (
                    await connection.execute(text("SELECT max(v) FROM store_migrations"))
                ).scalar()
                for index in range((version if version is not None else -1) + 1, len(_MIGRATIONS)):
                    await connection.execute(text(_MIGRATIONS[index]))
                    await connection.execute(
                        text(
                            "INSERT INTO store_migrations (v) VALUES (:version) ON CONFLICT DO NOTHING"
                        ),
                        {"version": index},
                    )
                if self.index_config:
                    await connection.execute(
                        text("CREATE TABLE IF NOT EXISTS vector_migrations (v INTEGER PRIMARY KEY)")
                    )
                    vector_version = (
                        await connection.execute(text("SELECT max(v) FROM vector_migrations"))
                    ).scalar()
                    vector_migrations = (
                        "CREATE EXTENSION IF NOT EXISTS vector",
                        f"""CREATE TABLE IF NOT EXISTS store_vectors (
                            prefix text NOT NULL, key text NOT NULL, field_name text NOT NULL,
                            embedding vector({int(self.index_config["dims"])}),
                            created_at timestamptz DEFAULT CURRENT_TIMESTAMP,
                            updated_at timestamptz DEFAULT CURRENT_TIMESTAMP,
                            PRIMARY KEY (prefix, key, field_name),
                            FOREIGN KEY (prefix, key) REFERENCES store(prefix, key) ON DELETE CASCADE)""",
                        "CREATE INDEX CONCURRENTLY IF NOT EXISTS store_vectors_embedding_idx ON store_vectors USING hnsw (embedding vector_cosine_ops)",
                    )
                    for index in range(
                        (vector_version if vector_version is not None else -1) + 1,
                        len(vector_migrations),
                    ):
                        await connection.execute(text(vector_migrations[index]))
                        await connection.execute(
                            text(
                                "INSERT INTO vector_migrations (v) VALUES (:version) ON CONFLICT DO NOTHING"
                            ),
                            {"version": index},
                        )
            finally:
                await connection.execute(
                    text(
                        "SELECT pg_advisory_unlock(hashtext(current_schema()), hashtext('langgraph-store-migrations'))"
                    )
                )

    async def _sweep_ttl(self) -> int:
        async with self._lakebase.engine.begin() as connection:
            result = await connection.execute(
                text("DELETE FROM store WHERE expires_at IS NOT NULL AND expires_at <= now()")
            )
            return result.rowcount

    async def _batch(self, operations: Iterable[Op]) -> list[Result]:
        operations = list(operations)
        for operation in operations:
            validate_op_namespace(operation)
        results: list[Result] = []
        async with self._lakebase.engine.begin() as connection:
            for operation in operations:
                if isinstance(operation, PutOp):
                    prefix = ".".join(operation.namespace)
                    if operation.value is None:
                        await connection.execute(
                            text("DELETE FROM store WHERE prefix=:prefix AND key=:key"),
                            {"prefix": prefix, "key": operation.key},
                        )
                    else:
                        await connection.execute(
                            text("""INSERT INTO store (prefix,key,value,expires_at,ttl_minutes)
                            VALUES (:prefix,:key,CAST(:value AS jsonb),
                            CASE WHEN CAST(:ttl AS double precision) IS NULL THEN NULL ELSE now() + CAST(:ttl AS double precision) * interval '1 minute' END,CAST(:ttl AS integer))
                            ON CONFLICT (prefix,key) DO UPDATE SET value=EXCLUDED.value, updated_at=now(),
                            expires_at=EXCLUDED.expires_at, ttl_minutes=EXCLUDED.ttl_minutes"""),
                            {
                                "prefix": prefix,
                                "key": operation.key,
                                "value": json.dumps(dict(operation.value)),
                                "ttl": operation.ttl,
                            },
                        )
                        if self.index_config and operation.index is not False:
                            fields = (
                                operation.index
                                if operation.index is not None
                                else self.index_config["fields"]
                            )
                            paths = []
                            contents = []
                            for field in fields:
                                field_values = get_text_at_path(operation.value, field)
                                for index, value in enumerate(field_values):
                                    paths.append(
                                        f"{field}.{index}" if len(field_values) > 1 else field
                                    )
                                    contents.append(value)
                            if contents:
                                if self.embeddings is None:
                                    raise RuntimeError("Embedding configuration is missing")
                                vectors = await self.embeddings.aembed_documents(contents)
                                for field, vector in zip(paths, vectors, strict=True):
                                    await connection.execute(
                                        text("""INSERT INTO store_vectors (prefix,key,field_name,embedding)
                                        VALUES (:prefix,:key,:field,CAST(:vector AS vector))
                                        ON CONFLICT (prefix,key,field_name) DO UPDATE SET embedding=EXCLUDED.embedding,updated_at=now()"""),
                                        {
                                            "prefix": prefix,
                                            "key": operation.key,
                                            "field": field,
                                            "vector": _vector(vector),
                                        },
                                    )
                    results.append(None)
                elif isinstance(operation, GetOp):
                    params = {"prefix": ".".join(operation.namespace), "key": operation.key}
                    clause = (
                        " AND (expires_at IS NULL OR expires_at > now())"
                        if self.ttl_config and self.ttl_config.get("omit_expired")
                        else ""
                    )
                    row = (
                        (
                            await connection.execute(
                                text(
                                    "SELECT * FROM store WHERE prefix=:prefix AND key=:key" + clause
                                ),
                                params,
                            )
                        )
                        .mappings()
                        .first()
                    )
                    if row and operation.refresh_ttl:
                        await connection.execute(
                            text(
                                "UPDATE store SET expires_at=now()+ttl_minutes*interval '1 minute' WHERE prefix=:prefix AND key=:key AND ttl_minutes IS NOT NULL"
                            ),
                            params,
                        )
                    results.append(_item(row) if row else None)
                elif isinstance(operation, SearchOp):
                    results.append(await self._search(connection, operation))
                elif isinstance(operation, ListNamespacesOp):
                    rows = (
                        (
                            await connection.execute(
                                text(
                                    "SELECT DISTINCT prefix FROM store"
                                    + (
                                        " WHERE expires_at IS NULL OR expires_at > now()"
                                        if self.ttl_config and self.ttl_config.get("omit_expired")
                                        else ""
                                    )
                                )
                            )
                        )
                        .scalars()
                        .all()
                    )
                    namespaces = set()
                    for prefix in rows:
                        namespace = tuple(prefix.split("."))
                        matches = True
                        for condition in operation.match_conditions or ():
                            path = condition.path
                            segment = (
                                namespace[: len(path)]
                                if condition.match_type == "prefix"
                                else namespace[-len(path) :]
                                if path
                                else ()
                            )
                            if len(segment) != len(path) or any(
                                expected != "*" and expected != actual
                                for expected, actual in zip(path, segment, strict=False)
                            ):
                                matches = False
                        if matches:
                            namespaces.add(
                                namespace[: operation.max_depth]
                                if operation.max_depth
                                else namespace
                            )
                    results.append(
                        sorted(namespaces)[operation.offset : operation.offset + operation.limit]
                    )
                else:
                    raise TypeError(f"Unsupported store operation: {type(operation).__name__}")
        return results

    async def _search(self, connection: Any, operation: SearchOp) -> list[SearchItem]:
        clauses = []
        params: dict[str, Any] = {"limit": operation.limit, "offset": operation.offset}
        if operation.namespace_prefix:
            prefix = ".".join(operation.namespace_prefix)
            clauses.append(
                "(store.prefix=:prefix OR left(store.prefix, length(:prefix) + 1)=:prefix || '.')"
            )
            params["prefix"] = prefix
        if self.ttl_config and self.ttl_config.get("omit_expired"):
            clauses.append("(store.expires_at IS NULL OR store.expires_at > now())")
        operators = {"$eq": "=", "$ne": "!=", "$gt": ">", "$gte": ">=", "$lt": "<", "$lte": "<="}
        for field, value in (operation.filter or {}).items():
            conditions = value if isinstance(value, dict) else {"$eq": value}
            for operator, expected in conditions.items():
                if operator not in operators:
                    raise ValueError(f"Unsupported operator: {operator}")
                index = len(params)
                params[f"field{index}"] = field
                if operator in ("$eq", "$ne"):
                    clauses.append(
                        f"store.value -> :field{index} {operators[operator]} CAST(:value{index} AS jsonb)"
                    )
                    params[f"value{index}"] = json.dumps(expected)
                else:
                    clauses.append(
                        f"store.value ->> :field{index} {operators[operator]} :value{index}"
                    )
                    params[f"value{index}"] = str(expected)
        where = " WHERE " + " AND ".join(clauses) if clauses else ""
        if operation.query and self.index_config:
            if self.embeddings is None:
                raise RuntimeError("Embedding configuration is missing")
            params["vector"] = _vector(await self.embeddings.aembed_query(operation.query))
            query = """SELECT store.prefix, store.key, store.value, store.created_at, store.updated_at,
                max(1 - (store_vectors.embedding <=> CAST(:vector AS vector))) AS score
                FROM store JOIN store_vectors ON store.prefix=store_vectors.prefix AND store.key=store_vectors.key"""
            query += (
                where
                + " GROUP BY store.prefix,store.key ORDER BY score DESC LIMIT :limit OFFSET :offset"
            )
        else:
            query = (
                "SELECT store.*, NULL AS score FROM store"
                + where
                + " ORDER BY store.updated_at DESC LIMIT :limit OFFSET :offset"
            )
        rows = (await connection.execute(text(query), params)).mappings().all()
        if operation.refresh_ttl:
            for row in rows:
                await connection.execute(
                    text(
                        "UPDATE store SET expires_at=now()+ttl_minutes*interval '1 minute' WHERE prefix=:prefix AND key=:key AND ttl_minutes IS NOT NULL"
                    ),
                    {"prefix": row["prefix"], "key": row["key"]},
                )
        return [cast(SearchItem, _item(row, search=True)) for row in rows]


class DatabricksStore(_Store):
    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        embedding_endpoint: str | None = None,
        embedding_dims: int | None = None,
        embedding_fields: list[str] | None = None,
        embeddings: Embeddings | None = None,
        schema: str | None = None,
        ttl: TTLConfig | None = None,
        **pool_kwargs: Any,
    ) -> None:
        super().__init__(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            embedding_endpoint=embedding_endpoint,
            embedding_dims=embedding_dims,
            embedding_fields=embedding_fields,
            embeddings=embeddings,
            schema=schema,
            ttl=ttl,
            **pool_kwargs,
        )
        self._loop = SyncLoop()

    def setup(self) -> None:
        self._loop.run(self._setup())

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        return self._loop.run(self._batch(ops))

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await asyncio.wrap_future(self._loop.submit(self._batch(ops)))

    def sweep_ttl(self) -> int:
        return self._loop.run(self._sweep_ttl())

    def close(self) -> None:
        try:
            self._loop.run(self._lakebase.engine.dispose())
        finally:
            self._loop.close()


class AsyncDatabricksStore(_Store):
    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        embedding_endpoint: str | None = None,
        embedding_dims: int | None = None,
        embedding_fields: list[str] | None = None,
        embeddings: Embeddings | None = None,
        schema: str | None = None,
        ttl: TTLConfig | None = None,
        **pool_kwargs: Any,
    ) -> None:
        super().__init__(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            embedding_endpoint=embedding_endpoint,
            embedding_dims=embedding_dims,
            embedding_fields=embedding_fields,
            embeddings=embeddings,
            schema=schema,
            ttl=ttl,
            **pool_kwargs,
        )
        self._event_loop = asyncio.get_running_loop()

    async def setup(self) -> None:
        await self._setup()

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        try:
            running_loop = asyncio.get_running_loop()
        except RuntimeError:
            running_loop = None
        if running_loop is self._event_loop:
            raise RuntimeError("Use the async store methods from the event loop")
        return asyncio.run_coroutine_threadsafe(self._batch(ops), self._event_loop).result()

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        return await self._batch(ops)

    async def sweep_ttl(self) -> int:
        return await self._sweep_ttl()

    async def __aenter__(self) -> AsyncDatabricksStore:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        await self._lakebase.engine.dispose()
        return False
