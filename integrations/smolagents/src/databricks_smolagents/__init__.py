"""Databricks integration for Hugging Face smolagents.

- `DatabricksModel`: model services on Databricks Unity Gateway.
- `DatabricksSandboxExecutor`: run `CodeAgent` code in a Databricks Sandbox (`sandbox` extra).
- `GenieOneToolkit`: Databricks Genie One data questions as smolagents tools (`mcp` extra).
- `DatabricksAuth`: optional browser login on a custom OAuth redirect URL, returning a `WorkspaceClient`.

The model, executor and toolkit take `workspace_client=` (a `databricks.sdk.WorkspaceClient`), so any SDK auth method works.
"""

import importlib
import importlib.util
from typing import TYPE_CHECKING, Any

from databricks_smolagents.auth import DatabricksAuth, DatabricksAuthError
from databricks_smolagents.genie_one import GenieOneToolkit
from databricks_smolagents.models import DatabricksModel

if TYPE_CHECKING:
    from databricks_smolagents.executor import DatabricksExecutor as DatabricksExecutor
    from databricks_smolagents.executor import ExecutorUnavailableError as ExecutorUnavailableError
    from databricks_smolagents.executor import cleanup_sandboxes as cleanup_sandboxes
    from databricks_smolagents.sandbox_executor import (
        DatabricksSandboxExecutor as DatabricksSandboxExecutor,
    )

# The executor needs the `sandbox` extra; import it only when it is used.
_LAZY = {
    "DatabricksExecutor": "databricks_smolagents.executor",
    "cleanup_sandboxes": "databricks_smolagents.executor",
    "ExecutorUnavailableError": "databricks_smolagents.executor",
    "DatabricksSandboxExecutor": "databricks_smolagents.sandbox_executor",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        return getattr(importlib.import_module(_LAZY[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DatabricksAuth",
    "DatabricksAuthError",
    "DatabricksModel",
    "GenieOneToolkit",
]
# `from databricks_smolagents import *` must work without the extra, so the executor names join only when it's there.
if importlib.util.find_spec("google.protobuf") is not None:
    __all__ += sorted(_LAZY)
