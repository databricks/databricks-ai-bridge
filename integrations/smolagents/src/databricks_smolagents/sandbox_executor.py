"""``DatabricksSandboxExecutor``: the package's front door to [`DatabricksExecutor`].

[`DatabricksExecutor`] keeps the constructor shape of smolagents' own remote executors (``additional_imports``,
``logger`` as required arguments), so it can move into smolagents core unchanged. This subclass makes both optional
for direct use.

    from databricks.sdk import WorkspaceClient
    from smolagents import CodeAgent
    from databricks_smolagents import DatabricksModel, DatabricksSandboxExecutor

    w = WorkspaceClient(profile="my-profile")
    with CodeAgent(
        tools=[],
        model=DatabricksModel("system.ai.claude-sonnet-5", workspace_client=w),
        executor=DatabricksSandboxExecutor(workspace_client=w, additional_imports=["pandas"]),
        additional_authorized_imports=["pandas"],
    ) as agent:
        agent.run("...")
"""

from __future__ import annotations

from typing import Any

from smolagents.monitoring import AgentLogger, LogLevel

from databricks_smolagents.executor import DatabricksExecutor

__all__ = ["DatabricksSandboxExecutor"]


class DatabricksSandboxExecutor(DatabricksExecutor):
    """[`DatabricksExecutor`] with optional ``additional_imports``/``logger``.

    Args:
        additional_imports (`list[str]`, *optional*): Packages to install in the sandbox (import names). Pass the
            same list as the agent's ``additional_authorized_imports``.
        logger (`AgentLogger`, *optional*): Defaults to an INFO-level ``AgentLogger``.
        **kwargs: [`DatabricksExecutor`] options (``workspace_client``, ``sandbox_id``, ``image_uri``,
            ``inactivity_timeout``, ``execution_timeout``, ``startup_timeout``, ``tags``, ``keep_sandbox``,
            ``allow_pickle``, ``max_output_chars``).
    """

    def __init__(
        self,
        additional_imports: list[str] | None = None,
        logger: Any | None = None,
        **kwargs: Any,
    ):
        super().__init__(
            list(additional_imports or []),
            logger or AgentLogger(level=LogLevel.INFO),
            **kwargs,
        )
