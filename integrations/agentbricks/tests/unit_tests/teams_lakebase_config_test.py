"""Configuration errors should fail before the first connection."""

import pytest
from sqlalchemy.ext.asyncio import create_async_engine

from databricks_agentkit.teams.lakebase import LakebaseCommunication


@pytest.mark.parametrize("schema", ["", "1schema", "a.b", "x" * 64, 'bad"name'])
def test_mailbox_schema_must_be_one_postgres_identifier(schema):
    with pytest.raises(ValueError, match="schema"):
        LakebaseCommunication(create_async_engine("postgresql+psycopg://"), schema=schema)


def test_mailbox_capacity_must_be_positive():
    with pytest.raises(ValueError, match="positive"):
        LakebaseCommunication(
            create_async_engine("postgresql+psycopg://"), schema="public", max_inbox=0
        )


@pytest.mark.parametrize("timeout", [0, -1, float("inf"), float("nan")])
def test_commit_timeout_must_be_positive_and_finite(timeout):
    with pytest.raises(ValueError, match="commit_timeout"):
        LakebaseCommunication(
            create_async_engine("postgresql+psycopg://"), schema="public", commit_timeout=timeout
        )
