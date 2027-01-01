"""Tests for Runtime Store implementations."""

import json
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID

import pytest

from databricks_agentkit.runtime.durability import lakebase_runtime_store as implementation_store
from databricks_agentkit.runtime.durability.lakebase_runtime_store import (
    LakebaseDurableRuntimeStore,
)
from databricks_agentkit.runtime.durability.store import DurableRuntimeStore
from databricks_agentkit.runtime.store import (
    RUNTIME_STORE_DATABASE_ENV,
    RUNTIME_STORE_LAKEBASE_BRANCH_ENV,
    RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV,
    RUNTIME_STORE_LOCAL_ENV,
    RUNTIME_STORE_SCHEMA_ENV,
    RUNTIME_STORE_USERNAME_ENV,
    InMemoryRuntimeStore,
    runtime_store_from_environment,
    runtime_store_is_persistent_environment,
)
from databricks_agentkit.runtime.types import (
    InvocationConflictError,
    InvocationStatus,
)

RECOVERY_AFFINITY = "runtime-group-a"


def mock_lakebase():
    connection = AsyncMock()
    engine = MagicMock()

    @asynccontextmanager
    async def begin():
        yield connection

    @asynccontextmanager
    async def connect():
        yield connection

    engine.begin = begin
    engine.connect = connect
    engine.dispose = AsyncMock()
    lakebase = MagicMock(engine=engine)
    lakebase.create_schema = AsyncMock()
    return lakebase, connection


def mapping_result(value):
    result = MagicMock()
    result.mappings.return_value.one.return_value = value
    result.mappings.return_value.one_or_none.return_value = value
    result.mappings.return_value.all.return_value = value if isinstance(value, list) else [value]
    return result


def scalar_result(value):
    result = MagicMock()
    result.scalar_one.return_value = value
    result.scalar_one_or_none.return_value = value
    return result


def test_environment_store_is_local_without_an_attached_resource(monkeypatch):
    monkeypatch.delenv(RUNTIME_STORE_LOCAL_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_LAKEBASE_BRANCH_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_DATABASE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_USERNAME_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_SCHEMA_ENV, raising=False)

    assert isinstance(runtime_store_from_environment(), InMemoryRuntimeStore)


def test_only_lakebase_store_has_durable_runtime_capabilities():
    lakebase, _ = mock_lakebase()

    assert not isinstance(InMemoryRuntimeStore(), DurableRuntimeStore)
    assert isinstance(LakebaseDurableRuntimeStore(lakebase=lakebase), DurableRuntimeStore)


def test_managed_connection_uses_the_shared_lakebase_connector(monkeypatch):
    from databricks_ai_bridge import lakebase as lakebase_module

    lakebase, _ = mock_lakebase()
    factory = MagicMock(return_value=lakebase)
    monkeypatch.setattr(lakebase_module, "AsyncLakebaseSQLAlchemy", factory)
    client = MagicMock()

    LakebaseDurableRuntimeStore.from_managed_runtime_store(
        branch="projects/project/branches/runtime-branch",
        database="runtime-db",
        username="app-sp",
        workspace_client=client,
    )

    factory.assert_called_once_with(
        autoscaling_endpoint=None,
        project=None,
        branch="projects/project/branches/runtime-branch",
        database="runtime-db",
        username="app-sp",
        workspace_client=client,
        schema="databricks_agentkit_runtime",
        driver="asyncpg",
        pool_pre_ping=True,
    )


def test_managed_connection_accepts_an_explicit_schema(monkeypatch):
    from databricks_ai_bridge import lakebase as lakebase_module

    lakebase, _ = mock_lakebase()
    factory = MagicMock(return_value=lakebase)
    monkeypatch.setattr(lakebase_module, "AsyncLakebaseSQLAlchemy", factory)

    LakebaseDurableRuntimeStore.from_managed_runtime_store(
        branch="projects/project/branches/runtime-branch",
        database="runtime-db",
        username="app-sp",
        schema="databricks_agentkit_runtime",
    )

    assert factory.call_args.kwargs["schema"] == "databricks_agentkit_runtime"


def test_app_resource_connection_uses_injected_coordinates(monkeypatch):
    endpoint = "projects/project/branches/production/endpoints/primary"
    client = MagicMock()
    client.postgres.generate_database_credential.return_value.token = "test-oauth-token"
    monkeypatch.setenv("PGHOST", "attached.example.com")
    monkeypatch.setenv("PGPORT", "6543")
    monkeypatch.setenv("PGDATABASE", "attached-db")
    monkeypatch.setenv("PGUSER", "attached-user")
    monkeypatch.setenv("PGSSLMODE", "verify-full")
    from databricks_agentkit.runtime.durability import lakebase_runtime_store as module

    create_engine = MagicMock()
    hooks = []
    monkeypatch.setattr(module, "create_async_engine", create_engine)
    monkeypatch.setattr(module.event, "listens_for", lambda *args: lambda fn: hooks.append(fn))

    LakebaseDurableRuntimeStore.from_app_resource(endpoint=endpoint, workspace_client=client)

    url = create_engine.call_args.args[0]
    assert (url.host, url.port, url.database, url.username) == (
        "attached.example.com",
        6543,
        "attached-db",
        "attached-user",
    )
    assert url.drivername == "postgresql+asyncpg"
    assert create_engine.call_args.kwargs["connect_args"] == {"ssl": "verify-full"}
    params = {}
    hooks[0](None, None, None, params)
    assert params["password"] == "test-oauth-token"
    client.postgres.generate_database_credential.assert_called_once_with(endpoint=endpoint)


def test_app_resource_credentials_are_cached_refreshed_and_validated(monkeypatch):
    client = MagicMock()
    client.postgres.generate_database_credential.side_effect = [
        MagicMock(token="first-token"),
        MagicMock(token="second-token"),
        MagicMock(token=None),
    ]
    clock = [100.0]
    monkeypatch.setattr(implementation_store.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(implementation_store, "create_async_engine", MagicMock())
    monkeypatch.setattr(implementation_store.event, "listens_for", lambda *args: lambda fn: fn)
    store = LakebaseDurableRuntimeStore.from_app_resource(
        endpoint="projects/test/branches/test/endpoints/test",
        host="localhost",
        port=5432,
        database="postgres",
        username="app",
        workspace_client=client,
    )
    connector = store._lakebase
    assert isinstance(connector, implementation_store._AppsPostgresLakebase)
    assert connector._get_token() == "first-token"
    assert connector._get_token() == "first-token"
    assert client.postgres.generate_database_credential.call_count == 1
    clock[0] += implementation_store._TOKEN_CACHE_SECONDS
    assert connector._get_token() == "second-token"
    clock[0] += implementation_store._TOKEN_CACHE_SECONDS
    with pytest.raises(RuntimeError, match="failed to generate a database credential"):
        connector._get_token()


@pytest.mark.parametrize(
    "missing",
    [
        RUNTIME_STORE_DATABASE_ENV,
        RUNTIME_STORE_LAKEBASE_BRANCH_ENV,
        RUNTIME_STORE_USERNAME_ENV,
    ],
)
def test_partial_managed_configuration_does_not_fall_back_to_apps_resource(monkeypatch, missing):
    monkeypatch.setenv(RUNTIME_STORE_DATABASE_ENV, "runtime-db-id")
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_BRANCH_ENV,
        "projects/project/branches/production",
    )
    monkeypatch.setenv(RUNTIME_STORE_USERNAME_ENV, "app-sp")
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV,
        "projects/other/branches/production/endpoints/primary",
    )
    monkeypatch.setenv(RUNTIME_STORE_SCHEMA_ENV, "legacy_schema")
    monkeypatch.delenv(missing)

    assert not runtime_store_is_persistent_environment()
    with pytest.raises(RuntimeError, match=missing):
        runtime_store_from_environment()


def test_environment_store_uses_managed_api_coordinates(monkeypatch):
    expected = MagicMock()
    monkeypatch.delenv(RUNTIME_STORE_LOCAL_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_SCHEMA_ENV, raising=False)
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_BRANCH_ENV,
        "projects/project/branches/runtime-branch",
    )
    monkeypatch.setenv(RUNTIME_STORE_DATABASE_ENV, "runtime-db-id")
    monkeypatch.setenv(RUNTIME_STORE_USERNAME_ENV, "app-sp")
    factory = MagicMock(return_value=expected)
    monkeypatch.setattr(
        implementation_store.LakebaseDurableRuntimeStore,
        "from_managed_runtime_store",
        factory,
    )

    assert runtime_store_from_environment() is expected
    factory.assert_called_once_with(
        branch="projects/project/branches/runtime-branch",
        database="runtime-db-id",
        username="app-sp",
        schema="databricks_agentkit_runtime",
    )
    assert runtime_store_is_persistent_environment()


def test_environment_store_uses_explicit_managed_schema(monkeypatch):
    expected = MagicMock()
    monkeypatch.delenv(RUNTIME_STORE_LOCAL_ENV, raising=False)
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_BRANCH_ENV,
        "projects/project/branches/runtime-branch",
    )
    monkeypatch.setenv(RUNTIME_STORE_DATABASE_ENV, "runtime-db-id")
    monkeypatch.setenv(RUNTIME_STORE_USERNAME_ENV, "app-sp")
    monkeypatch.setenv(RUNTIME_STORE_SCHEMA_ENV, "databricks_agentkit_runtime")
    factory = MagicMock(return_value=expected)
    monkeypatch.setattr(
        implementation_store.LakebaseDurableRuntimeStore,
        "from_managed_runtime_store",
        factory,
    )

    assert runtime_store_from_environment() is expected
    factory.assert_called_once_with(
        branch="projects/project/branches/runtime-branch",
        database="runtime-db-id",
        username="app-sp",
        schema="databricks_agentkit_runtime",
    )


def test_environment_store_uses_the_attached_lakebase_resource(monkeypatch):
    expected = MagicMock()
    monkeypatch.delenv(RUNTIME_STORE_LOCAL_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_LAKEBASE_BRANCH_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_DATABASE_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_USERNAME_ENV, raising=False)
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV,
        "projects/project/branches/production/endpoints/primary",
    )
    monkeypatch.setenv(RUNTIME_STORE_SCHEMA_ENV, "databricks_agentkit_runtime_app")
    from_app_resource = MagicMock(return_value=expected)
    monkeypatch.setattr(
        implementation_store.LakebaseDurableRuntimeStore,
        "from_app_resource",
        from_app_resource,
    )

    assert runtime_store_from_environment() is expected
    from_app_resource.assert_called_once_with(
        endpoint="projects/project/branches/production/endpoints/primary",
        schema="databricks_agentkit_runtime_app",
    )


def test_environment_store_rejects_an_incomplete_lakebase_resource(monkeypatch):
    monkeypatch.delenv(RUNTIME_STORE_LOCAL_ENV, raising=False)
    monkeypatch.delenv(RUNTIME_STORE_SCHEMA_ENV, raising=False)
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV,
        "projects/project/branches/production/endpoints/primary",
    )

    with pytest.raises(RuntimeError, match=RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV):
        runtime_store_from_environment()


def test_environment_store_local_marker_overrides_attached_resource(monkeypatch):
    monkeypatch.setenv(RUNTIME_STORE_LOCAL_ENV, "true")
    monkeypatch.setenv(
        RUNTIME_STORE_LAKEBASE_ENDPOINT_ENV,
        "projects/project/branches/production/endpoints/primary",
    )
    monkeypatch.setenv(RUNTIME_STORE_SCHEMA_ENV, "databricks_agentkit_runtime_app")

    assert isinstance(runtime_store_from_environment(), InMemoryRuntimeStore)


def invocation_row(**overrides):
    row = {
        "invocation_id": "session-1",
        "session_id": None,
        "session_sequence_number": None,
        "status": "QUEUED",
        "attempt": 0,
        "worker_id": None,
        "recovery_affinity": None,
        "request_json": '{"input": "hello"}',
        "response_json": None,
    }
    row.update(overrides)
    return row


@pytest.mark.asyncio
async def test_initialize_creates_invocation_and_event_tables():
    lakebase, connection = mock_lakebase()
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    await store.initialize()

    sql = " ".join(str(call.args[0]) for call in connection.execute.await_args_list)
    assert '"databricks_agentkit_runtime".invocations' in sql
    assert "invocation_id TEXT PRIMARY KEY" in sql
    assert "ADD COLUMN IF NOT EXISTS session_id TEXT" in sql
    assert "ADD COLUMN IF NOT EXISTS session_sequence_number BIGINT" in sql
    assert "worker_id UUID" in sql
    assert "recovery_affinity TEXT" in sql
    assert "ADD COLUMN IF NOT EXISTS worker_id UUID" in sql
    assert "ADD COLUMN IF NOT EXISTS recovery_affinity TEXT" in sql
    assert "request JSONB NOT NULL" in sql
    assert "response JSONB" in sql
    assert "jsonb_typeof(request)" not in sql
    assert "jsonb_typeof(response)" not in sql
    assert '"databricks_agentkit_runtime".invocation_events' in sql
    assert "sequence_number BIGSERIAL PRIMARY KEY" in sql
    assert "invocations_session_sequence_number_idx" in sql
    assert "invocations_active_session_idx" in sql
    assert "WHERE session_id IS NOT NULL AND status='ACTIVE'" in sql
    lakebase.create_schema.assert_awaited_once()


def test_store_generates_unique_worker_ids_and_rejects_an_empty_affinity():
    lakebase, _ = mock_lakebase()
    first = LakebaseDurableRuntimeStore(lakebase=lakebase)
    second = LakebaseDurableRuntimeStore(lakebase=lakebase)

    assert first.worker_id
    assert first.worker_id != second.worker_id
    assert str(UUID(first.worker_id)) == first.worker_id
    with pytest.raises(ValueError, match="recovery_affinity must not be empty"):
        LakebaseDurableRuntimeStore(lakebase=lakebase, recovery_affinity="")


@pytest.mark.asyncio
async def test_accept_returns_existing_request_when_it_matches():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [MagicMock(), mapping_result(invocation_row())]
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    state = await store.accept("session-1", {"input": "hello"})

    assert state.invocation_id == "session-1"
    assert state.status == InvocationStatus.QUEUED
    assert state.request == {"input": "hello"}


@pytest.mark.asyncio
async def test_accept_rejects_same_id_with_different_request():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [MagicMock(), mapping_result(invocation_row())]
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    with pytest.raises(InvocationConflictError):
        await store.accept("session-1", {"input": "different"})


@pytest.mark.asyncio
async def test_accept_assigns_session_sequence_number_while_holding_the_session_lock():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        MagicMock(),
        scalar_result(4),
        MagicMock(),
        mapping_result(
            invocation_row(
                invocation_id="invocation-2",
                session_id="session-1",
                session_sequence_number=4,
            )
        ),
    ]
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    state = await store.accept(
        "invocation-2",
        {"input": "hello"},
        session_id="session-1",
    )

    assert state.session_id == "session-1"
    assert state.session_sequence_number == 4
    lock_query = str(connection.execute.await_args_list[0].args[0])
    allocation_query = str(connection.execute.await_args_list[1].args[0])
    insert_parameters = connection.execute.await_args_list[2].args[1]
    assert "pg_advisory_xact_lock" in lock_query
    assert "MAX(session_sequence_number)" in allocation_query
    assert insert_parameters["session_id"] == "session-1"
    assert insert_parameters["session_sequence_number"] == 4
    assert insert_parameters["worker_id"] == store.worker_id
    assert insert_parameters["recovery_affinity"] == RECOVERY_AFFINITY
    assert connection.execute.await_args_list[0].args[1] == {
        "session_lock_key": "databricks_agentkit_runtime.invocations:session-1"
    }


@pytest.mark.asyncio
async def test_claim_returns_request_and_incremented_attempt():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result(None),
        mapping_result(invocation_row(status="ACTIVE", attempt=2)),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    state = await store.claim_recoverable("session-1", 10)

    assert state is not None
    assert state.attempt == 2
    assert state.request == {"input": "hello"}
    claim_parameters = connection.execute.await_args_list[1].args[1]
    assert claim_parameters == {
        "invocation_id": "session-1",
        "stale": 10,
        "worker_id": store.worker_id,
        "recovery_affinity": RECOVERY_AFFINITY,
    }
    event_parameters = connection.execute.await_args_list[2].args[1]
    assert event_parameters["event"] == '{"type": "run.started"}'


@pytest.mark.asyncio
async def test_claim_serializes_session_work_and_rechecks_fifo_eligibility():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result("session-1"),
        MagicMock(),
        mapping_result(
            invocation_row(
                invocation_id="invocation-2",
                session_id="session-1",
                session_sequence_number=2,
                status="ACTIVE",
                attempt=1,
            )
        ),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    state = await store.claim("invocation-2")

    assert state is not None
    assert state.session_id == "session-1"
    assert state.session_sequence_number == 2
    assert "pg_advisory_xact_lock" in str(connection.execute.await_args_list[1].args[0])
    claim_query = str(connection.execute.await_args_list[2].args[0])
    assert "active.status='ACTIVE'" in claim_query
    assert "earlier.status='QUEUED'" in claim_query
    assert "earlier.session_sequence_number, earlier.invocation_id" in claim_query
    assert "target.session_sequence_number, target.invocation_id" in claim_query
    assert "target.worker_id IS NULL" in claim_query
    assert "target.recovery_affinity IS NOT DISTINCT FROM" in claim_query


@pytest.mark.asyncio
async def test_recovery_preserves_session_and_session_sequence_number():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result("session-1"),
        MagicMock(),
        mapping_result(
            invocation_row(
                invocation_id="invocation-1",
                session_id="session-1",
                session_sequence_number=1,
                status="ACTIVE",
                attempt=3,
            )
        ),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    state = await store.claim_recoverable("invocation-1", 10)

    assert state is not None
    assert (state.session_id, state.session_sequence_number, state.attempt) == ("session-1", 1, 3)
    claim_query = str(connection.execute.await_args_list[2].args[0])
    assert "target.status='ACTIVE'" in claim_query
    assert "heartbeat_at <" in claim_query
    assert "GREATEST(target.attempt + 1, 2)" in claim_query
    assert "clock_timestamp()" in claim_query
    assert "target.recovery_affinity IS NOT DISTINCT FROM" in claim_query
    assert (
        "session_id=" not in claim_query.split("SET", maxsplit=1)[1].split("WHERE", maxsplit=1)[0]
    )
    assert (
        "session_sequence_number="
        not in claim_query.split("SET", maxsplit=1)[1].split("WHERE", maxsplit=1)[0]
    )


@pytest.mark.asyncio
async def test_queued_invocation_query_only_selects_queued_work():
    lakebase, connection = mock_lakebase()
    result = MagicMock()
    result.scalars.return_value.all.return_value = ["session-1"]
    connection.execute.return_value = result
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    assert await store.queued_invocation_ids() == ["session-1"]

    query = str(connection.execute.await_args.args[0])
    assert "status='QUEUED'" in query
    assert "heartbeat_at" not in query
    assert "active.status='ACTIVE'" in query
    assert "earlier.status='QUEUED'" in query
    assert "earlier.session_sequence_number, earlier.invocation_id" in query
    assert "candidate.session_sequence_number, candidate.invocation_id" in query
    assert "candidate.worker_id IS NULL" in query
    assert "candidate.recovery_affinity IS NOT DISTINCT FROM" in query
    assert connection.execute.await_args.args[1] == {
        "worker_id": store.worker_id,
        "recovery_affinity": RECOVERY_AFFINITY,
    }


@pytest.mark.asyncio
async def test_stale_invocation_query_uses_durable_lease():
    lakebase, connection = mock_lakebase()
    result = MagicMock()
    result.scalars.return_value.all.return_value = ["session-1"]
    connection.execute.return_value = result
    store = LakebaseDurableRuntimeStore(
        lakebase=lakebase,
        recovery_affinity=RECOVERY_AFFINITY,
    )

    assert await store.stale_invocation_ids(10) == ["session-1"]

    query = str(connection.execute.await_args.args[0])
    assert "SELECT invocation_id" in query
    assert "heartbeat_at" in query
    assert "candidate.status='ACTIVE'" in query
    assert "candidate.status='QUEUED'" in query
    assert "candidate.worker_id IS NOT NULL" in query
    assert "candidate.recovery_affinity IS NOT DISTINCT FROM" in query
    assert connection.execute.await_args.args[1] == {
        "stale": 10,
        "recovery_affinity": RECOVERY_AFFINITY,
    }


@pytest.mark.asyncio
async def test_heartbeat_is_fenced_by_invocation_and_attempt():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = MagicMock(rowcount=1)
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    assert await store.heartbeat("session-1", 2) is True

    query = str(connection.execute.await_args.args[0])
    assert "WHERE invocation_id=:invocation_id" in query
    assert "clock_timestamp()" in query
    assert "worker_id IS NULL OR worker_id=CAST(:worker_id AS UUID)" in query
    assert connection.execute.await_args.args[1] == {
        "invocation_id": "session-1",
        "attempt": 2,
        "worker_id": store.worker_id,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("response_json", ['["done"]', '"done"', "null"])
async def test_get_decodes_any_cached_json_response(response_json):
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result(
        invocation_row(
            status="COMPLETED",
            attempt=1,
            response_json=response_json,
        )
    )
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    state = await store.get("session-1")

    assert state is not None
    assert state.status == InvocationStatus.COMPLETED
    assert state.response == json.loads(response_json)


@pytest.mark.asyncio
async def test_get_by_session_prefers_active_then_earliest_queued_invocation():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result(
        invocation_row(
            invocation_id="invocation-2",
            session_id="session-1",
            session_sequence_number=2,
            status="ACTIVE",
            attempt=1,
        )
    )
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    state = await store.get(session_id="session-1")

    assert state is not None
    assert state.invocation_id == "invocation-2"
    query = str(connection.execute.await_args.args[0])
    assert "status IN ('ACTIVE', 'QUEUED')" in query
    assert "CASE WHEN status='ACTIVE' THEN 0 ELSE 1 END" in query
    assert "session_sequence_number" in query
    assert "LIMIT 1" in query


@pytest.mark.asyncio
async def test_reads_require_exactly_one_invocation_or_session_selector():
    lakebase, _ = mock_lakebase()
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    with pytest.raises(ValueError, match="exactly one"):
        await store.get()
    with pytest.raises(ValueError, match="exactly one"):
        await store.get("invocation-1", session_id="session-1")
    with pytest.raises(ValueError, match="exactly one"):
        await store.events()
    with pytest.raises(ValueError, match="exactly one"):
        await store.events("invocation-1", session_id="session-1")


@pytest.mark.asyncio
async def test_complete_persists_response_and_lifecycle_event_atomically():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result(None),
        MagicMock(rowcount=1),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    assert await store.complete("session-1", 2, ["done"]) is True

    lock_lookup = connection.execute.await_args_list[0].args[1]
    assert lock_lookup == {"invocation_id": "session-1"}
    parameters = connection.execute.await_args_list[1].args[1]
    assert parameters["invocation_id"] == "session-1"
    assert parameters["attempt"] == 2
    assert parameters["worker_id"] == store.worker_id
    assert parameters["response"] == '["done"]'
    assert "worker_id IS NULL OR worker_id=CAST(:worker_id AS UUID)" in str(
        connection.execute.await_args_list[1].args[0]
    )
    event_parameters = connection.execute.await_args_list[2].args[1]
    assert event_parameters["event"] == '{"type": "run.completed"}'


@pytest.mark.asyncio
async def test_fail_persists_response_and_lifecycle_event_atomically():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result(None),
        MagicMock(rowcount=1),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    response = {"error": {"code": "MCP_AUTHORIZATION_REQUIRED"}, "status_code": 401}
    assert await store.fail("session-1", 2, response) is True

    failure_parameters = connection.execute.await_args_list[1].args[1]
    assert failure_parameters["worker_id"] == store.worker_id
    assert failure_parameters["response"] == json.dumps(response)
    event_parameters = connection.execute.await_args_list[2].args[1]
    assert event_parameters["event"] == (
        '{"type": "run.failed", "error": {"code": "MCP_AUTHORIZATION_REQUIRED"}}'
    )


@pytest.mark.asyncio
async def test_fail_without_error_emits_bare_failed_event():
    lakebase, connection = mock_lakebase()
    connection.execute.side_effect = [
        scalar_result(None),
        MagicMock(rowcount=1),
        MagicMock(),
    ]
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    assert await store.fail("session-1", 2) is True

    event_parameters = connection.execute.await_args_list[2].args[1]
    assert event_parameters["event"] == '{"type": "run.failed"}'


@pytest.mark.asyncio
async def test_append_event_returns_replay_cursor_for_owned_attempt():
    lakebase, connection = mock_lakebase()
    result = MagicMock()
    result.scalar_one_or_none.return_value = 7
    connection.execute.return_value = result
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    sequence_number = await store.append_event(
        "session-1",
        2,
        {"type": "progress", "step": 1},
    )

    assert sequence_number == 7
    parameters = connection.execute.await_args.args[1]
    assert parameters == {
        "invocation_id": "session-1",
        "attempt": 2,
        "worker_id": store.worker_id,
        "event": '{"type": "progress", "step": 1}',
    }
    query = str(connection.execute.await_args.args[0])
    assert "status='ACTIVE'" in query
    assert "attempt=:attempt" in query
    assert "worker_id IS NULL OR worker_id=CAST(:worker_id AS UUID)" in query
    assert "FOR UPDATE" in query


@pytest.mark.asyncio
async def test_events_returns_ordered_replay_data():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result(
        [
            {
                "sequence_number": 8,
                "invocation_id": "session-1",
                "attempt": 2,
                "event_json": '{"type": "progress", "step": 2}',
            }
        ]
    )
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    events = await store.events("session-1", after_sequence=7)

    assert len(events) == 1
    assert events[0].sequence_number == 8
    assert events[0].attempt == 2
    assert events[0].event == {"type": "progress", "step": 2}


@pytest.mark.asyncio
async def test_events_supports_legacy_positional_cursor():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result([])
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    await store.events("invocation-1", 7)

    assert connection.execute.await_args.args[1] == {
        "invocation_id": "invocation-1",
        "after_sequence": 7,
    }


@pytest.mark.asyncio
async def test_events_casts_an_empty_cursor_for_postgres_type_inference():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result([])
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    await store.events("invocation-1")

    query = str(connection.execute.await_args.args[0])
    assert "CAST(:after_sequence AS BIGINT) IS NULL" in query
    assert connection.execute.await_args.args[1]["after_sequence"] is None


@pytest.mark.asyncio
async def test_events_by_session_span_invocations_in_replay_order():
    lakebase, connection = mock_lakebase()
    connection.execute.return_value = mapping_result([])
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)

    await store.events(session_id="session-1", after_sequence=7)

    query = str(connection.execute.await_args.args[0])
    assert "invocation.session_id=:session_id" in query
    assert "invocation.invocation_id=event.invocation_id" in query
    assert "event.sequence_number > :after_sequence" in query
    assert "ORDER BY event.sequence_number" in query
    assert connection.execute.await_args.args[1] == {
        "session_id": "session-1",
        "after_sequence": 7,
    }


def test_schema_name_is_validated():
    lakebase, _ = mock_lakebase()
    with pytest.raises(ValueError, match="invalid Runtime Store schema"):
        LakebaseDurableRuntimeStore(lakebase=lakebase, schema="bad-schema;drop")


@pytest.mark.asyncio
async def test_store_rejects_empty_invocation_id():
    lakebase, _ = mock_lakebase()
    store = LakebaseDurableRuntimeStore(lakebase=lakebase)
    with pytest.raises(ValueError, match="must not be empty"):
        await store.accept("", {})
