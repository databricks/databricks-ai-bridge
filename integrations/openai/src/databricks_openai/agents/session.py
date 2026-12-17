"""
AsyncDatabricksSession - Async SQLAlchemy-based session storage for Databricks Lakebase.

This module provides an AsyncDatabricksSession class that subclasses OpenAI's SQLAlchemySession
to provide persistent conversation history storage in Databricks Lakebase.

Note:
    This class is **async-only** as it follows the Session Protocol. Use within async context
    https://openai.github.io/openai-agents-python/ref/memory/session/#agents.memory.session.Session

Usage::

    import asyncio
    from databricks_openai.agents import AsyncDatabricksSession
    from agents import Agent, Runner


    async def main():
        session = AsyncDatabricksSession(
            session_id="user-123",
            instance_name="my-lakebase-instance",
        )

        agent = Agent(name="Assistant")
        result = await Runner.run(agent, "Hello!", session=session)


    asyncio.run(main())
"""

from __future__ import annotations

import asyncio
import json
import logging
from threading import Lock
from typing import Any, Optional

try:
    from agents.extensions.memory import SQLAlchemySession
    from databricks.sdk import WorkspaceClient
    from databricks_ai_bridge.lakebase import (
        DEFAULT_POOL_RECYCLE_SECONDS,
        DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        AsyncLakebaseSQLAlchemy,
    )

    _session_imports_available = True
except ImportError:
    SQLAlchemySession = object  # type: ignore
    DEFAULT_TOKEN_CACHE_DURATION_SECONDS = None  # type: ignore
    DEFAULT_POOL_RECYCLE_SECONDS = None  # type: ignore
    _session_imports_available = False

logger = logging.getLogger(__name__)


class AsyncDatabricksSession(SQLAlchemySession):
    """
    Async OpenAI Agents SDK Session implementation for Databricks Lakebase.
    For more information on the Session protocol, see:
    https://openai.github.io/openai-agents-python/ref/memory/session/

    Note:
        This class is **async-only**. All session methods (get_items, add_items,
        clear_session, etc.) are coroutines and must be awaited.

    The session stores conversation history in two tables:
    - agent_sessions: Tracks session metadata (session_id, created_at, updated_at)
    - agent_messages: Stores conversation items (id, session_id, message_data, created_at)

    Example:
        ```python
        import asyncio
        from databricks_openai.agents import AsyncDatabricksSession
        from agents import Agent, Runner


        async def main():
            session = AsyncDatabricksSession(
                session_id="user-123",
                instance_name="my-lakebase-instance",
            )
            agent = Agent(name="Assistant")
            result = await Runner.run(agent, "Hello!", session=session)


        asyncio.run(main())
        ```
    """

    _cache_attribute = "_databricks_openai_lakebase_engines"
    _lakebase_sql_alchemy_cache_lock = Lock()

    def __init__(
        self,
        session_id: str,
        *,
        instance_name: Optional[str] = None,
        autoscaling_endpoint: Optional[str] = None,
        project: Optional[str] = None,
        branch: Optional[str] = None,
        workspace_client: Optional[WorkspaceClient] = None,
        token_cache_duration_seconds: int = DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        create_tables: bool = True,
        sessions_table: str = "agent_sessions",
        messages_table: str = "agent_messages",
        use_cached_engine: bool = True,
        schema: Optional[str] = None,
        **engine_kwargs,
    ) -> None:
        """
        Initialize an AsyncDatabricksSession for Databricks Lakebase.

        Args:
            session_id: Unique identifier for the conversation session.
            instance_name: Name of the Lakebase provisioned instance.
            autoscaling_endpoint: Lakebase autoscaling endpoint resource path.
                See https://databricks-sdk-py.readthedocs.io/en/latest/dbdataclasses/postgres.html#databricks.sdk.service.postgres.Endpoint
            project: Lakebase autoscaling project name. Also requires ``branch``.
            branch: Lakebase autoscaling branch name. Also requires ``project``.
            workspace_client: Optional WorkspaceClient for authentication.
                If not provided, a default client will be created.
            token_cache_duration_seconds: How long to cache OAuth tokens.
                Defaults to 15 minutes.
            create_tables: Whether to auto-create tables on first use.
                Defaults to True.
            sessions_table: Name of the sessions table.
                Defaults to "agent_sessions".
            messages_table: Name of the messages table.
                Defaults to "agent_messages".
            use_cached_engine: Whether to reuse a cached engine for the same
                connection parameters and engine_kwargs on the current event loop.
                Construction outside a running loop creates an uncached engine.
                Set to False to always create a new engine. Defaults to True.
            schema: Optional PostgreSQL schema name. When provided, all tables
                are created in and queried from this schema instead of ``public``.
            **engine_kwargs: Additional keyword arguments passed to
                SQLAlchemy's create_async_engine().
        """
        if not _session_imports_available:
            raise ImportError(
                "AsyncDatabricksSession requires databricks-openai[memory]. "
                "Please install with: pip install databricks-openai[memory]"
            )

        self._schema = schema
        self._lakebase = self._get_or_create_lakebase(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            token_cache_duration_seconds=token_cache_duration_seconds,
            pool_recycle=engine_kwargs.pop("pool_recycle", DEFAULT_POOL_RECYCLE_SECONDS),
            use_cached_engine=use_cached_engine,
            schema=schema,
            **engine_kwargs,
        )

        # Initialize parent SQLAlchemySession - inherits all SQL logic
        super().__init__(
            session_id=session_id,
            engine=self._lakebase.engine,
            create_tables=create_tables,
            sessions_table=sessions_table,
            messages_table=messages_table,
        )

        logger.info(
            "AsyncDatabricksSession initialized: session_id=%s",
            session_id,
        )

    async def _ensure_tables(self) -> None:
        """Ensure schema and tables are created before any database operations."""
        if self._schema and self._create_tables:
            await self._lakebase.create_schema()
        await super()._ensure_tables()

    @classmethod
    def _build_cache_key(
        cls,
        instance_name: Optional[str] = None,
        autoscaling_endpoint: Optional[str] = None,
        project: Optional[str] = None,
        branch: Optional[str] = None,
        schema: Optional[str] = None,
        **engine_kwargs: Any,
    ) -> str:
        """Build a cache key from connection parameters and engine_kwargs."""
        # Sort kwargs for deterministic key; use JSON for serializable values
        kwargs_key = json.dumps(engine_kwargs, sort_keys=True, default=str)
        schema_suffix = f"::schema={schema}" if schema else ""
        if autoscaling_endpoint:
            return f"endpoint::{autoscaling_endpoint}::{kwargs_key}{schema_suffix}"
        if project and branch:
            return f"autoscaling::{project}::{branch}::{kwargs_key}{schema_suffix}"
        if branch:
            return f"autoscaling::{branch}::{kwargs_key}{schema_suffix}"
        return f"provisioned::{instance_name}::{kwargs_key}{schema_suffix}"

    @classmethod
    def _get_or_create_lakebase(
        cls,
        *,
        instance_name: Optional[str],
        autoscaling_endpoint: Optional[str] = None,
        project: Optional[str] = None,
        branch: Optional[str] = None,
        workspace_client: Optional[WorkspaceClient],
        token_cache_duration_seconds: int,
        pool_recycle: int,
        use_cached_engine: bool = True,
        schema: Optional[str] = None,
        **engine_kwargs,
    ) -> AsyncLakebaseSQLAlchemy:
        """Get cached AsyncLakebaseSQLAlchemy or create a new one.
        The cache key uses connection parameters and engine_kwargs.
        """
        cache_key = cls._build_cache_key(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            schema=schema,
            pool_recycle=pool_recycle,
            token_cache_duration_seconds=token_cache_duration_seconds,
            workspace_client_identity=id(workspace_client)
            if workspace_client is not None
            else None,
            **engine_kwargs,
        )

        def create_lakebase() -> AsyncLakebaseSQLAlchemy:
            return AsyncLakebaseSQLAlchemy(
                instance_name=instance_name,
                autoscaling_endpoint=autoscaling_endpoint,
                project=project,
                branch=branch,
                workspace_client=workspace_client,
                token_cache_duration_seconds=token_cache_duration_seconds,
                pool_recycle=pool_recycle,
                schema=schema,
                **engine_kwargs,
            )

        if not use_cached_engine:
            return create_lakebase()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return create_lakebase()
        with cls._lakebase_sql_alchemy_cache_lock:
            engines = getattr(loop, cls._cache_attribute, None)
            if engines is None:
                engines = {}
                setattr(loop, cls._cache_attribute, engines)
            lakebase = engines.get(cache_key)
            if lakebase is None:
                lakebase = create_lakebase()
                engines[cache_key] = lakebase
            else:
                logger.debug("Reusing cached engine for key=%s", cache_key)
            return lakebase

    @classmethod
    async def dispose_cached_engines(cls) -> None:
        """Dispose engines cached for the current event loop before it shuts down."""
        loop = asyncio.get_running_loop()
        with cls._lakebase_sql_alchemy_cache_lock:
            engines = getattr(loop, cls._cache_attribute, None)
            cached = list(engines.items()) if engines is not None else []
        for cache_key, lakebase in cached:
            await lakebase.engine.dispose()
            with cls._lakebase_sql_alchemy_cache_lock:
                if engines is not None and engines.get(cache_key) is lakebase:
                    del engines[cache_key]
        with cls._lakebase_sql_alchemy_cache_lock:
            if (
                engines is not None
                and not engines
                and getattr(loop, cls._cache_attribute, None) is engines
            ):
                delattr(loop, cls._cache_attribute)
