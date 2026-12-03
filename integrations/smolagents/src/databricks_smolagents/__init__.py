"""Databricks integration for Hugging Face smolagents.

- `DatabricksModel`: model services on Databricks Unity Gateway.
- `DatabricksAuth`: optional browser login on a custom OAuth redirect URL, returning a `WorkspaceClient`.

`DatabricksModel` takes `workspace_client=` (a `databricks.sdk.WorkspaceClient`), so any SDK auth method works.
"""

from databricks_smolagents.auth import DatabricksAuth, DatabricksAuthError
from databricks_smolagents.models import DatabricksModel

__all__ = [
    "DatabricksAuth",
    "DatabricksAuthError",
    "DatabricksModel",
]
