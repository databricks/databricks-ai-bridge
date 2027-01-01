from __future__ import annotations

import importlib
import os
import sys
import uuid
from pathlib import Path
from unittest.mock import MagicMock

import pytest

DATABASE_URL = os.environ.get("DATABRICKS_BRIDGE_TEST_POSTGRES_URL", "")
if not DATABASE_URL:
    pytest.skip("DATABRICKS_BRIDGE_TEST_POSTGRES_URL is not set", allow_module_level=True)

from sqlalchemy.engine import make_url

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "app"))
user_store = importlib.import_module("user_store")


def test_user_store_persists_and_redeems_code_once():
    address = make_url(DATABASE_URL)
    host, database, username = address.host, address.database, address.username
    assert host is not None and database is not None and username is not None
    workspace = MagicMock()
    workspace.postgres.generate_database_credential.return_value.token = address.password
    identity = uuid.uuid4().hex

    def create_store():
        return user_store.LakebaseStore(
            host=host,
            port=str(address.port or 5432),
            database=database,
            user=username,
            sslmode="disable",
            endpoint="test",
            workspace_client=workspace,
        )

    store = create_store()
    try:
        store.bind(user_store.Binding(identity, identity, "user", "agent"))
        store.add_code(identity, identity, 300)
        assert store.use_code(identity, identity) == identity
        assert store.use_code(identity, identity) is None
    finally:
        store.close()
    store = create_store()
    try:
        assert store.binding(identity).principal_id == identity
        assert store.peek_code(identity) is None
        with store._open() as connection:
            connection.exec_driver_sql(
                "DELETE FROM cma_dispatcher.connect_uses WHERE code_hash=$1", (identity,)
            )
            connection.exec_driver_sql(
                "DELETE FROM cma_dispatcher.connect_codes WHERE code_hash=$1", (identity,)
            )
            connection.exec_driver_sql(
                "DELETE FROM cma_dispatcher.bindings WHERE session_id=$1", (identity,)
            )
    finally:
        store.close()
