"""Live integration tests: smolagents on a real Databricks workspace (Unity Gateway + Databricks Sandbox).

Opt in with ``RUN_SMOLAGENTS_INTEGRATION_TESTS=1``. Credentials come from the Databricks SDK's unified auth
environment, for example ``DATABRICKS_HOST`` with ``DATABRICKS_CLIENT_ID``/``DATABRICKS_CLIENT_SECRET`` (OAuth M2M),
or ``DATABRICKS_CONFIG_PROFILE``.

Optional:
- ``SMOLAGENTS_TEST_MODELS``: comma-separated Claude, GPT and Gemini model services
  (default ``system.ai.claude-sonnet-5,system.ai.gpt-6-sol,system.ai.gemini-3-5-flash``).
- ``DATABRICKS_WAREHOUSE_ID``: enables the Unity Catalog query test.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from databricks.sdk import WorkspaceClient

DEFAULT_MODELS = "system.ai.claude-sonnet-5,system.ai.gpt-6-sol,system.ai.gemini-3-5-flash"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if os.environ.get("RUN_SMOLAGENTS_INTEGRATION_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="set RUN_SMOLAGENTS_INTEGRATION_TESTS=1 to run live tests")
    here = Path(__file__).resolve().parent
    for item in items:
        # The hook sees every collected test; skip only the live ones, so `pytest tests` still runs unit tests.
        if here in Path(str(item.path)).resolve().parents:
            item.add_marker(skip)


@pytest.fixture(scope="session")
def w() -> WorkspaceClient:
    """A client on the SDK's unified auth; each test passes it as ``workspace_client=``."""
    return WorkspaceClient()


@pytest.fixture(scope="session")
def identity(w: WorkspaceClient) -> str:
    """The host-side identity (user name or service principal application ID)."""
    return w.current_user.me().user_name or ""


@pytest.fixture(scope="session")
def models() -> dict[str, str]:
    names = os.environ.get("SMOLAGENTS_TEST_MODELS", DEFAULT_MODELS).split(",")
    return dict(zip(["claude", "gpt", "gemini"], [n.strip() for n in names], strict=True))


@pytest.fixture(scope="session")
def warehouse_id() -> str:
    value = os.environ.get("DATABRICKS_WAREHOUSE_ID", "")
    if not value:
        pytest.skip("DATABRICKS_WAREHOUSE_ID is not set")
    return value
