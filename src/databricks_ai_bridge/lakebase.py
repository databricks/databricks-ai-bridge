from __future__ import annotations

import asyncio
import importlib
import logging
import time
import uuid
from contextlib import contextmanager
from enum import Enum
from threading import Lock
from typing import TYPE_CHECKING, Any, List, Literal, Optional, Sequence

from databricks.sdk import WorkspaceClient

if TYPE_CHECKING:
    from sqlalchemy import URL
    from sqlalchemy.ext.asyncio import AsyncEngine

__all__ = [
    "AsyncLakebasePool",
    "AsyncLakebaseSQLAlchemy",
    "LakebasePool",
]

logger = logging.getLogger(__name__)


def _require_asyncpg() -> None:
    try:
        importlib.import_module("asyncpg")
        importlib.import_module("sqlalchemy.ext.asyncio")
        importlib.import_module("greenlet")
    except ImportError as error:
        raise ImportError(
            "Lakebase requires databricks-ai-bridge[memory] or databricks-ai-bridge[asyncpg]"
        ) from error


# Token cache duration based on Databricks Lakebase docs (15 minutes)
# https://docs.databricks.com/aws/en/oltp/projects/authentication?language=Python%3A+SQLAlchemy
DEFAULT_TOKEN_CACHE_DURATION_SECONDS = 15 * 60  # 15 minutes (900 seconds)
DEFAULT_POOL_RECYCLE_SECONDS = 14 * 60  # 14 minutes (before token cache expires)
DEFAULT_MIN_SIZE = 1
DEFAULT_MAX_SIZE = 10
DEFAULT_TIMEOUT = 30.0
# Default values from https://docs.databricks.com/aws/en/oltp/projects/connect-overview#connection-string-components
DEFAULT_SSLMODE = "require"
DEFAULT_PORT = 5432
DEFAULT_DATABASE = "databricks_postgres"

# Valid identity types for create_role
IdentityType = Literal["USER", "SERVICE_PRINCIPAL", "GROUP"]


class TablePrivilege(str, Enum):
    """PostgreSQL table privileges for GRANT statements.

    See: https://www.postgresql.org/docs/16/sql-grant.html
    """

    SELECT = "SELECT"
    INSERT = "INSERT"
    UPDATE = "UPDATE"
    DELETE = "DELETE"
    TRUNCATE = "TRUNCATE"
    REFERENCES = "REFERENCES"
    TRIGGER = "TRIGGER"
    ALL = "ALL"  # Renders as ALL PRIVILEGES


class SchemaPrivilege(str, Enum):
    """PostgreSQL schema privileges for GRANT statements.

    See: https://www.postgresql.org/docs/current/sql-grant.html
    """

    USAGE = "USAGE"
    CREATE = "CREATE"
    ALL = "ALL"  # Renders as ALL PRIVILEGES


class SequencePrivilege(str, Enum):
    """PostgreSQL sequence privileges for GRANT statements.

    See: https://www.postgresql.org/docs/current/sql-grant.html
    """

    USAGE = "USAGE"
    SELECT = "SELECT"
    UPDATE = "UPDATE"
    ALL = "ALL"  # Renders as ALL PRIVILEGES


def _is_branch_resource_path(branch: str) -> bool:
    """Check if branch is a full resource path like 'projects/{id}/branches/{id}'."""
    return branch.startswith("projects/") and "/branches/" in branch


def _quote_identifier(identifier: str) -> str:
    if not identifier or "\x00" in identifier:
        raise ValueError("PostgreSQL identifiers must be nonempty and cannot contain NUL")
    return '"' + identifier.replace('"', '""') + '"'


def _sqlstate(error: BaseException) -> str | None:
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        state = getattr(current, "sqlstate", None) or getattr(current, "pgcode", None)
        if state:
            return str(state)
        current = getattr(current, "orig", None) or current.__cause__
    return None


class _LakebaseBase:
    """
    Base class for Lakebase connections: resolve host, infer username,
    token cache + minting, and conninfo building.

    Supports two modes: Lakebase Provisioned VS Autoscaling
    https://docs.databricks.com/aws/en/oltp/#feature-comparison

    - **Provisioned**: Pass ``instance_name``.
    - **Autoscaling**: Pass ``autoscaling_endpoint``, or ``project`` and ``branch``.

    Provisioned and autoscaling are mutually exclusive.

    Subclasses implement specific initialization and lifecycle methods.
    """

    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        database: str = DEFAULT_DATABASE,
        username: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        token_cache_duration_seconds: int = DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        schema: str | None = None,
    ) -> None:
        self.workspace_client: WorkspaceClient = workspace_client or WorkspaceClient()
        self.token_cache_duration_seconds: int = token_cache_duration_seconds
        self.schema: str | None = schema

        # --- Parameter validation ---
        is_autoscaling = (
            autoscaling_endpoint is not None or project is not None or branch is not None
        )

        # instance_name is mutually exclusive with all autoscaling parameters
        if instance_name is not None and is_autoscaling:
            raise ValueError(
                "Cannot provide 'instance_name' (provisioned) together with "
                "autoscaling parameters ('autoscaling_endpoint', 'project', 'branch'). "
                "Choose one mode."
            )

        # autoscaling_endpoint is mutually exclusive with project/branch
        if autoscaling_endpoint is not None and (project is not None or branch is not None):
            raise ValueError(
                "Cannot provide 'autoscaling_endpoint' together with "
                "'project' or 'branch'. Use one autoscaling method."
            )

        # project without branch (and no autoscaling_endpoint) is invalid
        if project is not None and branch is None and autoscaling_endpoint is None:
            raise ValueError(
                "Both 'project' and 'branch' are required to use a Lakebase "
                "autoscaling instance. Please specify both parameters."
            )

        # branch validation: detect resource path vs plain name
        if branch is not None and autoscaling_endpoint is None:
            if _is_branch_resource_path(branch):
                if project is not None:
                    raise ValueError(
                        "'branch' is already a full resource path, do not pass 'project'."
                    )
            else:
                if project is None:
                    raise ValueError(
                        "When 'branch' is a plain name, 'project' is required. "
                        "Provide 'project' or use a full resource path for 'branch' "
                        "(e.g. 'projects/{project_id}/branches/{branch_id}')."
                    )

        if not is_autoscaling and instance_name is None:
            raise ValueError(
                "Must provide either 'instance_name' (provisioned), "
                "'autoscaling_endpoint', or 'branch' (autoscaling)."
            )

        self._is_autoscaling: bool = is_autoscaling

        if not database:
            raise ValueError("'database' must not be empty.")
        if username == "":
            raise ValueError("'username' must not be empty.")

        self.instance_name: str | None = instance_name
        self.project: str | None = project
        self.branch: str | None = branch
        self.database: str = database

        if autoscaling_endpoint is not None:
            self._endpoint_name: str | None = autoscaling_endpoint
            self.host = self._resolve_endpoint_host()
        elif is_autoscaling:
            self._endpoint_name = None
            self.host = self._resolve_autoscaling_host()
        else:
            self._endpoint_name = None
            self.host = self._resolve_provisioned_host()

        self.username = username if username is not None else self._infer_username()

        self._cached_token: str | None = None
        self._cache_ts: float | None = None

    # --- Host resolution ---

    def _resolve_provisioned_host(self) -> str:
        """Resolve host via the Lakebase provisioned database API."""
        if self.instance_name is None:
            raise RuntimeError("instance_name is required for provisioned mode")
        try:
            instance = self.workspace_client.database.get_database_instance(self.instance_name)
        except Exception as exc:
            raise ValueError(
                f"Unable to resolve Lakebase provisioned instance '{self.instance_name}'. "
                "Verify the instance name is correct.\n"
                "To list available instances, use:\n"
                "  workspace_client.database.list_database_instances()"
            ) from exc

        resolved_host = getattr(instance, "read_write_dns", None) or getattr(
            instance, "read_only_dns", None
        )

        if not resolved_host:
            raise ValueError(
                f"Lakebase host not found for instance '{self.instance_name}'. "
                "Ensure the instance is running and in AVAILABLE state."
            )

        return resolved_host

    def _resolve_endpoint_host(self) -> str:
        """Resolve host via endpoint name using the Lakebase autoscaling API.

        Calls ``get_endpoint(name=...)`` and extracts the host from
        ``endpoint.status.hosts.host``.
        """
        if self._endpoint_name is None:
            raise RuntimeError("endpoint name is required for autoscaling endpoint mode")
        try:
            ep = self.workspace_client.postgres.get_endpoint(name=self._endpoint_name)
        except Exception as exc:
            raise ValueError(
                f"Unable to resolve Lakebase autoscaling endpoint '{self._endpoint_name}'. "
                "Verify the endpoint name is correct.\n"
                "To list available endpoints, use:\n"
                '  workspace_client.postgres.list_endpoints(parent="projects/<project>/branches/<branch>")'
            ) from exc

        ep_status = getattr(ep, "status", None)
        hosts = getattr(ep_status, "hosts", None)
        resolved_host = getattr(hosts, "host", None) if hosts else None

        if not resolved_host:
            raise ValueError(
                f"Host not found on endpoint '{self._endpoint_name}'. "
                "Ensure the endpoint is in AVAILABLE state."
            )

        return resolved_host

    def _resolve_autoscaling_host(self) -> str:
        """Resolve host via the Lakebase autoscaling postgres API.

        Constructs the branch parent path from ``self.project`` and ``self.branch``,
        lists endpoints, finds the READ_WRITE endpoint, and extracts the host and endpoint name.

        See https://databricks-sdk-py.readthedocs.io/en/latest/workspace/postgres/postgres.html#databricks.sdk.service.postgres.PostgresAPI.list_endpoints
        """
        if self.branch and _is_branch_resource_path(self.branch):
            branch_parent = self.branch
        else:
            branch_parent = f"projects/{self.project}/branches/{self.branch}"

        try:
            endpoints = list(self.workspace_client.postgres.list_endpoints(parent=branch_parent))
        except Exception as exc:
            raise ValueError(
                f"Unable to list endpoints for parent='{branch_parent}'. "
                "Verify the parent path is correct.\n"
                "To find available projects and branches, use:\n"
                "  workspace_client.postgres.list_projects()\n"
                '  workspace_client.postgres.list_branches(parent="projects/<project_name>")'
            ) from exc

        # Find the READ_WRITE endpoint
        rw_endpoint = None
        for ep in endpoints:
            ep_status = getattr(ep, "status", None)
            ep_type = getattr(ep_status, "endpoint_type", None)
            if ep_type and "READ_WRITE" in str(ep_type):
                rw_endpoint = ep
                break

        if rw_endpoint is None:
            raise ValueError(
                f"No READ_WRITE endpoint found for parent='{branch_parent}'. "
                "Ensure the branch has an active endpoint with compute running.\n"
                "To check endpoints, use:\n"
                f'  workspace_client.postgres.list_endpoints(parent="{branch_parent}")'
            )

        # Extract host from endpoint status
        ep_status = rw_endpoint.status
        hosts = getattr(ep_status, "hosts", None)
        resolved_host = getattr(hosts, "host", None) if hosts else None

        if not resolved_host:
            raise ValueError(
                f"Host not found on READ_WRITE endpoint for project='{self.project}', "
                f"branch='{self.branch}'. Ensure the endpoint is in AVAILABLE state."
            )

        self._endpoint_name = rw_endpoint.name
        return resolved_host

    # --- Token caching ---

    def _get_cached_token(self) -> str | None:
        """Check if the cached token is still valid."""
        if not self._cached_token or not self._cache_ts:
            return None
        if (time.time() - self._cache_ts) < self.token_cache_duration_seconds:
            return self._cached_token
        return None

    def _mint_token(self) -> str:
        if self._is_autoscaling:
            return self._mint_token_autoscaling()
        return self._mint_token_provisioned()

    def _mint_token_provisioned(self) -> str:
        if self.instance_name is None:
            raise RuntimeError("instance_name is required for provisioned mode")
        try:
            cred = self.workspace_client.database.generate_database_credential(
                request_id=str(uuid.uuid4()),
                instance_names=[self.instance_name],
            )
        except Exception as exc:
            raise ConnectionError(
                f"Failed to obtain credential for Lakebase instance "
                f"'{self.instance_name}'. Ensure the caller has access."
            ) from exc

        if not cred.token:
            raise RuntimeError("Failed to generate database credential: no token received")

        return cred.token

    def _mint_token_autoscaling(self) -> str:
        if self._endpoint_name is None:
            raise RuntimeError("endpoint name is required for autoscaling mode")
        try:
            cred = self.workspace_client.postgres.generate_database_credential(
                endpoint=self._endpoint_name,
            )
        except Exception as exc:
            raise ConnectionError(
                f"Failed to obtain credential for Lakebase autoscaling endpoint "
                f"'{self._endpoint_name}'. Ensure the caller has access."
            ) from exc

        if not cred.token:
            raise RuntimeError("Failed to generate database credential: no token received")

        return cred.token

    def _conninfo(self) -> str:
        """Build the connection info string."""
        return (
            f"dbname={self.database} user={self.username} "
            f"host={self.host} port={DEFAULT_PORT} sslmode={DEFAULT_SSLMODE}"
        )

    def _infer_username(self) -> str:
        """Get username for database connection."""
        try:
            user = self.workspace_client.current_user.me()
            if user and user.user_name:
                return user.user_name
        except Exception:
            logger.debug("Could not get username for Lakebase credentials.")
        raise ValueError("Unable to infer username for Lakebase connection.")


class LakebasePool:
    """Synchronous Lakebase SQLAlchemy connection pool backed by asyncpg."""

    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        token_cache_duration_seconds: int = DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        schema: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        from databricks_ai_bridge._lakebase_pool import (
            SyncLoop,
            configure_idle_timeout,
            pool_options,
        )

        options, max_idle, close_on_checkin = pool_options(pool_kwargs)
        self._lakebase = AsyncLakebaseSQLAlchemy(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            token_cache_duration_seconds=token_cache_duration_seconds,
            schema=schema,
            isolation_level="AUTOCOMMIT",
            **options,
        )
        self.schema = schema
        self.host = self._lakebase.host
        self.username = self._lakebase.username
        self.database = self._lakebase.database
        self.workspace_client = self._lakebase.workspace_client
        self._loop = SyncLoop()
        self._state_lock = Lock()
        self._closed = False
        self._borrowers = 0
        configure_idle_timeout(self._lakebase.engine, max_idle, close_on_checkin)

    @property
    def pool(self) -> LakebasePool:
        """Return this pool's synchronous connection facade."""
        return self

    @contextmanager
    def connection(self):
        """Borrow a synchronous SQLAlchemy-style connection."""
        from databricks_ai_bridge._lakebase_pool import SyncConnection

        async def acquire():
            return await self._lakebase.engine.connect()

        with self._state_lock:
            if self._closed:
                raise RuntimeError("Lakebase pool is closed")
            self._borrowers += 1
        try:
            connection = self._loop.run(acquire())
            try:
                yield SyncConnection(connection, self._loop)
            finally:
                self._loop.run(connection.close())
        finally:
            with self._state_lock:
                self._borrowers -= 1
                finish = self._closed and self._borrowers == 0
            if finish:
                self._finish_close()

    def _finish_close(self) -> None:
        try:
            self._loop.run(self._lakebase.engine.dispose())
        finally:
            self._loop.close()

    def close(self) -> None:
        """Reject new borrowers and dispose after checked-out connections return."""
        with self._state_lock:
            if self._closed:
                return
            self._closed = True
            finish = self._borrowers == 0
        if finish:
            self._finish_close()


class AsyncLakebasePool:
    """Async Lakebase SQLAlchemy connection pool backed by asyncpg."""

    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        token_cache_duration_seconds: int = DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        schema: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        from databricks_ai_bridge._lakebase_pool import configure_idle_timeout, pool_options

        options, max_idle, close_on_checkin = pool_options(pool_kwargs)
        self._lakebase = AsyncLakebaseSQLAlchemy(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            workspace_client=workspace_client,
            token_cache_duration_seconds=token_cache_duration_seconds,
            schema=schema,
            isolation_level="AUTOCOMMIT",
            **options,
        )
        self.schema = schema
        self.host = self._lakebase.host
        self.username = self._lakebase.username
        self.database = self._lakebase.database
        self.workspace_client = self._lakebase.workspace_client
        self._closed = False
        configure_idle_timeout(self._lakebase.engine, max_idle, close_on_checkin)

    @property
    def pool(self) -> Any:
        """Return the underlying SQLAlchemy async engine."""
        return self._lakebase.engine

    def connection(self):
        """Borrow an async SQLAlchemy connection."""
        if self._closed:
            raise RuntimeError("Lakebase pool is closed")
        return self._lakebase.engine.connect()

    async def open(self) -> None:
        """Open the pool lazily on the first connection."""
        if self._closed:
            raise RuntimeError("Lakebase pool is closed")

    async def close(self) -> None:
        """Dispose all pooled connections."""
        if not self._closed:
            self._closed = True
            await self._lakebase.engine.dispose()

    async def __aenter__(self):
        await self.open()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()
        return False


# =============================================================================
# LakebaseClient - SQL execution and operations
# =============================================================================


class LakebaseClient:
    """Client for executing SQL queries and managing Lakebase resources.

    Example (simple):
        client = LakebaseClient(instance_name="my-lakebase")
        client.execute("SELECT * FROM users")
        client.create_role("user@example.com", "USER")
        client.close()

    Example (end-to-end permission setup for an application):
        from databricks_ai_bridge.lakebase import (
            LakebaseClient,
            SchemaPrivilege,
            SequencePrivilege,
            TablePrivilege,
        )

        # Create client and set up permissions for a service principal
        with LakebaseClient(instance_name="my-lakebase") as client:
            # 1. Create a PostgreSQL role for the service principal
            client.create_role("my-app-service-principal-uuid", "SERVICE_PRINCIPAL")

            # 2. Grant schema access
            client.grant_schema(
                grantee="my-app-service-principal-uuid",
                privileges=[SchemaPrivilege.USAGE, SchemaPrivilege.CREATE],
                schemas=["public", "app_schema"],
            )

            # 3. Grant table privileges on all tables in the schema
            client.grant_all_tables_in_schema(
                grantee="my-app-service-principal-uuid",
                privileges=[TablePrivilege.SELECT, TablePrivilege.INSERT,
                            TablePrivilege.UPDATE, TablePrivilege.DELETE],
                schemas=["public", "app_schema"],
            )

            # 4. Grant sequence privileges (needed for INSERT with SERIAL columns)
            client.grant_all_sequences_in_schema(
                grantee="my-app-service-principal-uuid",
                privileges=[SequencePrivilege.USAGE, SequencePrivilege.SELECT],
                schemas=["public", "app_schema"],
            )

    Example (bring your own pool):
        pool = LakebasePool(instance_name="my-lakebase", max_size=20)
        client = LakebaseClient(pool=pool)
        client.execute("SELECT * FROM users")
        client.close()
        pool.close()  # Pool is managed externally
    """

    def __init__(
        self,
        *,
        pool: LakebasePool | None = None,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        **pool_kwargs: Any,
    ) -> None:
        """
        Initialize LakebaseClient.

        Provide EITHER:
        - pool: An existing LakebasePool instance (advanced usage where multiple clients can connect to same pool)
        - instance_name: Name of the Lakebase provisioned instance
        - autoscaling_endpoint, or project + branch: Lakebase autoscaling

        :param pool: Existing LakebasePool to use for connections.
        :param instance_name: Name of the Lakebase provisioned instance.
        :param autoscaling_endpoint: Lakebase autoscaling endpoint resource path.
                See https://databricks-sdk-py.readthedocs.io/en/latest/dbdataclasses/postgres.html#databricks.sdk.service.postgres.Endpoint
        :param project: Lakebase autoscaling project name. Also requires ``branch``.
        :param branch: Lakebase autoscaling branch name. Also requires ``project``.
        :param pool_kwargs: Additional kwargs passed to LakebasePool (only used when creating pool internally).
        """
        has_connection_params = (
            instance_name is not None
            or autoscaling_endpoint is not None
            or project is not None
            or branch is not None
        )
        if pool is not None and has_connection_params:
            raise ValueError(
                "Provide either 'pool' or connection parameters "
                "('instance_name', 'autoscaling_endpoint', or 'project'/'branch'), not both."
            )

        if pool is None and not has_connection_params:
            raise ValueError(
                "Must provide 'pool', 'instance_name' (provisioned), "
                "'autoscaling_endpoint', or 'branch' (autoscaling)."
            )

        self._owns_pool = pool is None

        if pool is not None:
            self._pool = pool
        else:
            self._pool = LakebasePool(
                instance_name=instance_name,
                autoscaling_endpoint=autoscaling_endpoint,
                project=project,
                branch=branch,
                **pool_kwargs,
            )

    @property
    def pool(self) -> LakebasePool:
        """Access the underlying LakebasePool."""
        return self._pool

    def close(self) -> None:
        """Close the client (and pool if it was created internally)."""
        if self._owns_pool:
            self._pool.close()

    def __enter__(self):
        """Enter context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit context manager and close the client."""
        self.close()
        return False

    # ---------------------------------------------------------
    # SQL Execution
    # ---------------------------------------------------------

    def execute(self, sql: str, params: Optional[tuple | dict] = None) -> List[Any] | None:
        """
        Execute a SQL query against the Lakebase instance.

        :param sql: The SQL query string.
        :param params: Optional parameters for query interpolation (prevents SQL injection).
        :return: List of rows (as dicts) if the query returns data, else None.

        Example:
            # DDL
            client.execute("CREATE TABLE users (id SERIAL PRIMARY KEY, name TEXT)")

            # Parameterized query (safe from SQL injection)
            client.execute("SELECT * FROM users WHERE name = %s", ("Alice",))

            # Named parameters
            client.execute("SELECT * FROM users WHERE id = %(id)s", {"id": 1})
        """
        from databricks_ai_bridge._lakebase_pool import prepare_driver_sql

        statement, values = prepare_driver_sql(sql, params)
        with self._pool.connection() as conn:
            result = conn.exec_driver_sql(statement, values)
            return [dict(row) for row in result.mappings().all()] if result.returns_rows else None

    # ---------------------------------------------------------
    # Schema Management
    # ---------------------------------------------------------

    @staticmethod
    def create_schema(pool: LakebasePool) -> None:
        """Create the schema if one was specified on the pool. No-op otherwise."""
        if not pool.schema:
            return
        with pool.connection() as conn:
            conn.exec_driver_sql(f"CREATE SCHEMA IF NOT EXISTS {_quote_identifier(pool.schema)}")

    @staticmethod
    async def acreate_schema(pool: AsyncLakebasePool) -> None:
        """Async variant of create_schema for use with AsyncLakebasePool. No-op if no schema."""
        if not pool.schema:
            return
        async with pool.connection() as conn:
            await conn.exec_driver_sql(
                f"CREATE SCHEMA IF NOT EXISTS {_quote_identifier(pool.schema)}"
            )

    # ---------------------------------------------------------
    # Permission / Role Management
    # ---------------------------------------------------------

    def create_role(
        self,
        identity_name: str,
        identity_type: IdentityType,
        *,
        ensure_extension: bool = True,
    ) -> List[Any] | None:
        """
        Create a Databricks role for the given identity.
        https://docs.databricks.com/aws/en/oltp/instances/pg-roles?language=PostgreSQL#create-postgres-roles-and-grant-privileges-for-databricks-identities

        This enables role-based access control by registering a Databricks
        user, service principal, or group as a PostgreSQL role.

        If the role already exists, a warning is logged

        :param identity_name: The Databricks identity name
            (e.g., user email, service principal application ID, or group ID).
        :param identity_type: The type of identity - must be one of:
            "USER", "SERVICE_PRINCIPAL", or "GROUP".
        :param ensure_extension: If True (default), ensures the databricks_auth
            extension is created before creating the role.
        :return: Result from databricks_create_role, or None if role already exists.
        :raises ValueError: If identity_name is empty.
        :raises PermissionError: If the caller lacks required permissions.

        Example:
            # Create a role for a service principal
            client.create_role(
                "service-principal-uuid",
                "SERVICE_PRINCIPAL"
            )
        """
        if not identity_name or not identity_name.strip():
            raise ValueError(
                "identity_name cannot be empty. Provide a valid Databricks identity "
                "(user email, service principal UUID, or group ID)."
            )
        if identity_type not in ("USER", "SERVICE_PRINCIPAL", "GROUP"):
            raise ValueError("identity_type must be USER, SERVICE_PRINCIPAL, or GROUP")

        # Create the databricks_auth extension. Each Postgres database must have its own extension.
        # https://docs.databricks.com/aws/en/oltp/instances/pg-roles#create-postgres-roles-and-grant-privileges-for-databricks-identities
        try:
            if ensure_extension:
                self.execute("CREATE EXTENSION IF NOT EXISTS databricks_auth;")

            return self.execute(
                "SELECT databricks_create_role(%s, %s);", (identity_name, identity_type)
            )
        except Exception as error:
            state = _sqlstate(error)
            if state == "42710":
                logger.info("Role '%s' already exists, skipping creation.", identity_name)
                return None
            if state == "22023":
                raise ValueError(
                    f"Identity '{identity_name}' not found in the Databricks workspace. "
                    f"Ensure the {identity_type.lower().replace('_', ' ')} exists in your "
                    f"Databricks workspace before creating a role. Original error: {error}"
                ) from error
            if state == "42501":
                raise PermissionError(
                    f"Insufficient privileges to create role '{identity_name}'. Ensure you have "
                    f"'CAN MANAGE' permission on the Lakebase instance and a Postgres Role which "
                    f"can create other Postgres roles (see https://docs.databricks.com/aws/en/oltp/"
                    f"projects/postgres-roles?language=SQL#create-an-oauth-role-for-databricks-identities). "
                    f"Original error: {error}"
                ) from error
            if state == "42883":
                raise RuntimeError(
                    f"The databricks_create_role function is not available. Ensure the databricks_auth extension is installed. Original error: {error}"
                ) from error
            raise

    def _format_privileges_str(
        self,
        privileges: Sequence[TablePrivilege]
        | Sequence[SchemaPrivilege]
        | Sequence[SequencePrivilege],
    ) -> str:
        """Format privileges as a string for logging."""
        privilege_values = [p.value for p in privileges]
        if "ALL" in privilege_values:
            return "ALL PRIVILEGES"
        return ", ".join(privilege_values)

    def _format_privileges_sql(
        self,
        privileges: Sequence[TablePrivilege]
        | Sequence[SchemaPrivilege]
        | Sequence[SequencePrivilege],
    ) -> str:
        """Format privileges as a safe SQL fragment."""
        if any(
            not isinstance(privilege, (TablePrivilege, SchemaPrivilege, SequencePrivilege))
            for privilege in privileges
        ):
            raise ValueError("Privileges must be members of a privilege enum")
        return self._format_privileges_str(privileges)

    def _execute_composed(self, query: str) -> List[Any] | None:
        """Execute a composed SQL query safely."""
        return self.execute(query)

    def _validate_non_empty(self, items: Sequence[Any], param_name: str) -> None:
        """Validate that a sequence is not empty."""
        if not items:
            raise ValueError(
                f"'{param_name}' cannot be empty. Provide at least one {param_name[:-1]}."
            )

    def _execute_grant(self, query: str, operation_desc: str, grantee: str) -> None:
        """Execute a GRANT query with helpful error handling.

        :param query: The composed SQL query to execute.
        :param operation_desc: Description of the operation for error messages.
        :param grantee: The role being granted privileges (for error messages).
        :raises PermissionError: If the user lacks required permissions.
        :raises ValueError: If the target object does not exist.
        """
        try:
            self._execute_composed(query)
        except Exception as error:
            state = _sqlstate(error)
            if state in ("42501", "0L000"):
                raise PermissionError(
                    f"Insufficient privileges to {operation_desc}. Ensure you have 'CAN MANAGE' "
                    f"permission, a Postgres Role on the Lakebase instance, and appropriate ownership "
                    f"or GRANT OPTION. Original error: {error}"
                ) from error
            if state in ("42704", "3F000", "42P01"):
                missing = {"42704": "object", "3F000": "schema", "42P01": "table"}[state]
                raise ValueError(
                    f"Failed to {operation_desc}: {missing} does not exist. "
                    f"Ensure the role '{grantee}' and target exist. Original error: {error}"
                ) from error
            raise

    def _parse_table_identifier(self, table: str) -> str:
        """Parse a table name into a SQL identifier.

        :param table: Table name, optionally schema-qualified (e.g., "public.users").
        :return: A safely quoted SQL identifier.
        :raises ValueError: If the table name format is invalid.
        """
        if not table or not table.strip():
            raise ValueError(
                "Table name cannot be empty. Provide a valid table name "
                "(e.g., 'users' or 'public.users')."
            )

        # Handle schema.table format
        if "." in table:
            parts = table.split(".", 1)
            schema_name, table_name = parts[0].strip(), parts[1].strip()
            if not schema_name or not table_name:
                raise ValueError(
                    f"Invalid table format '{table}'. Expected 'schema.table' "
                    f"(e.g., 'public.users') or just 'table_name'."
                )
            return f"{_quote_identifier(schema_name)}.{_quote_identifier(table_name)}"
        return _quote_identifier(table.strip())

    def grant_schema(
        self,
        grantee: str,
        privileges: Sequence[SchemaPrivilege],
        schemas: Sequence[str],
    ) -> None:
        """
        Grant schema-level privileges to a role.

        :param grantee: The role to grant privileges to (e.g., service principal UUID).
        :param privileges: List of SchemaPrivilege to grant.
        :param schemas: List of schema names to grant privileges on.
        :raises ValueError: If schemas or privileges is empty.
        :raises PermissionError: If the caller lacks required permissions.

        Example:
            client.grant_schema(
                grantee="app-sp-uuid",
                privileges=[SchemaPrivilege.USAGE, SchemaPrivilege.CREATE],
                schemas=["drizzle", "ai_chatbot", "public"],
            )
        """
        self._validate_non_empty(schemas, "schemas")
        self._validate_non_empty(privileges, "privileges")

        privs = self._format_privileges_sql(privileges)
        privs_str = self._format_privileges_str(privileges)

        for schema in schemas:
            query = f"GRANT {privs} ON SCHEMA {_quote_identifier(schema)} TO {_quote_identifier(grantee)}"
            self._execute_grant(query, f"grant {privs_str} on schema '{schema}'", grantee)
            logger.info("Granted %s on schema '%s' to '%s'", privs_str, schema, grantee)

    def grant_all_tables_in_schema(
        self,
        grantee: str,
        privileges: Sequence[TablePrivilege],
        schemas: Sequence[str],
    ) -> None:
        """
        Grant table-level privileges on ALL tables in the specified schemas.

        :param grantee: The role to grant privileges to (e.g., service principal UUID).
        :param privileges: List of TablePrivilege to grant.
        :param schemas: List of schema names whose tables will receive the privileges.
        :raises ValueError: If schemas or privileges is empty.
        :raises PermissionError: If the caller lacks required permissions.

        Example:
            client.grant_all_tables_in_schema(
                grantee="app-sp-uuid",
                privileges=[TablePrivilege.SELECT, TablePrivilege.INSERT, TablePrivilege.UPDATE],
                schemas=["drizzle", "ai_chatbot"],
            )
        """
        self._validate_non_empty(schemas, "schemas")
        self._validate_non_empty(privileges, "privileges")

        privs = self._format_privileges_sql(privileges)
        privs_str = self._format_privileges_str(privileges)

        for schema in schemas:
            query = f"GRANT {privs} ON ALL TABLES IN SCHEMA {_quote_identifier(schema)} TO {_quote_identifier(grantee)}"
            self._execute_grant(
                query, f"grant {privs_str} on all tables in schema '{schema}'", grantee
            )
            logger.info(
                "Granted %s on all tables in schema '%s' to '%s'",
                privs_str,
                schema,
                grantee,
            )

    def grant_table(
        self,
        grantee: str,
        privileges: Sequence[TablePrivilege],
        tables: Sequence[str],
    ) -> None:
        """
        Grant table-level privileges on specific tables.

        :param grantee: The role to grant privileges to (e.g., service principal UUID).
        :param privileges: List of TablePrivilege to grant.
        :param tables: List of table names (can be schema-qualified like "public.users").
        :raises ValueError: If tables or privileges is empty, or table name format is invalid.
        :raises PermissionError: If the caller lacks required permissions.

        Example:
            client.grant_table(
                grantee="app-sp-uuid",
                privileges=[TablePrivilege.SELECT, TablePrivilege.INSERT, TablePrivilege.UPDATE],
                tables=[
                    "public.checkpoint_migrations",
                    "public.checkpoint_writes",
                    "public.checkpoints",
                    "public.checkpoint_blobs",
                ],
            )
        """
        self._validate_non_empty(tables, "tables")
        self._validate_non_empty(privileges, "privileges")

        privs = self._format_privileges_sql(privileges)
        privs_str = self._format_privileges_str(privileges)

        for table in tables:
            table_ident = self._parse_table_identifier(table)

            query = f"GRANT {privs} ON {table_ident} TO {_quote_identifier(grantee)}"
            self._execute_grant(query, f"grant {privs_str} on table '{table}'", grantee)
            logger.info("Granted %s on table '%s' to '%s'", privs_str, table, grantee)

    def grant_all_sequences_in_schema(
        self,
        grantee: str,
        privileges: Sequence[SequencePrivilege],
        schemas: Sequence[str],
    ) -> None:
        """
        Grant sequence-level privileges on ALL sequences in the specified schemas.

        :param grantee: The role to grant privileges to (e.g., service principal UUID).
        :param privileges: List of SequencePrivilege to grant (USAGE, SELECT, UPDATE, ALL).
        :param schemas: List of schema names whose sequences will receive the privileges.
        :raises ValueError: If schemas or privileges is empty.
        :raises PermissionError: If the caller lacks required permissions.

        Example:
            client.grant_all_sequences_in_schema(
                grantee="app-sp-uuid",
                privileges=[SequencePrivilege.USAGE, SequencePrivilege.SELECT, SequencePrivilege.UPDATE],
                schemas=["public", "app_schema"],
            )
        """
        self._validate_non_empty(schemas, "schemas")
        self._validate_non_empty(privileges, "privileges")

        privs = self._format_privileges_sql(privileges)
        privs_str = self._format_privileges_str(privileges)

        for schema in schemas:
            query = f"GRANT {privs} ON ALL SEQUENCES IN SCHEMA {_quote_identifier(schema)} TO {_quote_identifier(grantee)}"
            self._execute_grant(
                query,
                f"grant {privs_str} on all sequences in schema '{schema}'",
                grantee,
            )
            logger.info(
                "Granted %s on all sequences in schema '%s' to '%s'",
                privs_str,
                schema,
                grantee,
            )


# =============================================================================
# AsyncLakebaseSQLAlchemy - SQLAlchemy async engine factory
# =============================================================================


class AsyncLakebaseSQLAlchemy(_LakebaseBase):
    """Async SQLAlchemy engine factory for Databricks Lakebase.

    Provides an AsyncEngine with automatic OAuth token injection via
    SQLAlchemy's do_connect event. Tokens are cached and refreshed
    every 15 minutes.

    Note:
        This class is **async-only**. The engine uses SQLAlchemy's
        async extension with asyncpg. Install ``databricks-ai-bridge[asyncpg]``
        or ``databricks-ai-bridge[memory]``.

    Reference:
        https://docs.databricks.com/aws/en/oltp/instances/authentication

    Example:
        ```python
        from databricks_ai_bridge.lakebase import AsyncLakebaseSQLAlchemy

        # Create once and reuse the engine
        lakebase = AsyncLakebaseSQLAlchemy(instance_name="my-lakebase")

        async with lakebase.engine.connect() as conn:
            result = await conn.execute(text("SELECT 1"))
        ```
    """

    def __init__(
        self,
        *,
        instance_name: str | None = None,
        autoscaling_endpoint: str | None = None,
        project: str | None = None,
        branch: str | None = None,
        database: str = DEFAULT_DATABASE,
        username: str | None = None,
        workspace_client: WorkspaceClient | None = None,
        token_cache_duration_seconds: int = DEFAULT_TOKEN_CACHE_DURATION_SECONDS,
        pool_recycle: int = DEFAULT_POOL_RECYCLE_SECONDS,
        schema: str | None = None,
        driver: Literal["asyncpg"] = "asyncpg",
        **engine_kwargs,
    ) -> None:
        """
        Initialize AsyncLakebaseSQLAlchemy for Databricks Lakebase.

        Args:
            instance_name: Name of the Lakebase provisioned instance.
            autoscaling_endpoint: Lakebase autoscaling endpoint resource path.
                See https://databricks-sdk-py.readthedocs.io/en/latest/dbdataclasses/postgres.html#databricks.sdk.service.postgres.Endpoint
            project: Lakebase autoscaling project name. Also requires ``branch``.
            branch: Lakebase autoscaling branch name. Also requires ``project``.
            database: PostgreSQL database name. Defaults to ``databricks_postgres``.
            username: PostgreSQL username. Defaults to the authenticated workspace identity.
            workspace_client: Optional WorkspaceClient for authentication.
                If not provided, a default client will be created.
            token_cache_duration_seconds: How long to cache OAuth tokens.
                Defaults to 15 minutes.
            pool_recycle: Connection pool recycle time in seconds.
                Defaults to 14 minutes (before token cache expires).
            schema: Optional PostgreSQL schema name. When provided, all tables
                are created in and queried from this schema instead of ``public``.
            driver: SQLAlchemy PostgreSQL driver. Only asyncpg is supported.
            **engine_kwargs: Additional keyword arguments passed to
                SQLAlchemy's create_async_engine().
        """
        if driver != "asyncpg":
            raise ValueError("driver must be 'asyncpg'")
        _require_asyncpg()
        self._driver = driver
        super().__init__(
            instance_name=instance_name,
            autoscaling_endpoint=autoscaling_endpoint,
            project=project,
            branch=branch,
            database=database,
            username=username,
            workspace_client=workspace_client,
            token_cache_duration_seconds=token_cache_duration_seconds,
            schema=schema,
        )

        # Thread-safe lock for token caching (do_connect is sync context)
        self._cache_lock = Lock()
        self._pool_recycle = pool_recycle
        self._engine = self._create_engine(**engine_kwargs)

        logger.info(
            "AsyncLakebaseSQLAlchemy initialized: host=%s",
            self.host,
        )

    @property
    def engine(self) -> "AsyncEngine":
        """The SQLAlchemy AsyncEngine."""
        return self._engine

    async def create_schema(self) -> None:
        """Create the schema if one was specified at init time. No-op otherwise."""
        if not self.schema:
            return
        from sqlalchemy.schema import CreateSchema

        async with self._engine.begin() as conn:
            await conn.execute(CreateSchema(self.schema, if_not_exists=True))

    def get_token(self) -> str:
        """Get cached token or mint a new one (thread-safe)."""
        with self._cache_lock:
            if cached := self._get_cached_token():
                return cached
            token = self._mint_token()
            self._cached_token = token
            self._cache_ts = time.time()
            return token

    def _create_url(self) -> "URL":
        """Create SQLAlchemy URL for Lakebase connection."""
        from sqlalchemy import URL

        # Create engine without password - token injected via event listener
        # Note: empty password in URL, actual token provided on connect
        return URL.create(
            drivername=f"postgresql+{self._driver}",
            username=self.username,
            host=self.host,
            port=DEFAULT_PORT,
            database=self.database,
        )

    def _create_engine(self, **engine_kwargs) -> "AsyncEngine":
        """Create AsyncEngine with do_connect event for token injection."""
        from sqlalchemy import event
        from sqlalchemy.ext.asyncio import create_async_engine
        from sqlalchemy.util.concurrency import await_only

        url = self._create_url()
        connect_args: dict[str, Any] = {"ssl": DEFAULT_SSLMODE}
        connect_args.update(engine_kwargs.pop("connect_args", {}))
        if self.schema:
            server_settings = dict(connect_args.get("server_settings", {}))
            quoted_schema = '"' + self.schema.replace('"', '""') + '"'
            server_settings["search_path"] = f"{quoted_schema}, public"
            connect_args["server_settings"] = server_settings

        engine: AsyncEngine = create_async_engine(
            url,
            pool_recycle=self._pool_recycle,
            connect_args=connect_args,
            **engine_kwargs,
        )

        # AsyncEngine wraps a sync Engine internally - connection events like
        # do_connect must be registered on sync_engine, not the async wrapper.
        # https://docs.sqlalchemy.org/en/20/orm/extensions/asyncio.html#using-events-with-the-asyncio-extension
        # Lakebase docs https://docs.databricks.com/aws/en/oltp/projects/authentication?language=Python%3A+SQLAlchemy
        @event.listens_for(engine.sync_engine, "do_connect")
        def inject_token(dialect, conn_rec, cargs, cparams):
            token = await_only(asyncio.to_thread(self.get_token))
            cparams["password"] = token
            logger.debug(
                "Injected Lakebase token for connection: user=%s, host=%s, token=%s...%s (len=%d)",
                self.username,
                self.host,
                token[:10],
                token[-5:],
                len(token),
            )

        return engine
