"""Agent Bricks CLI: the ``agentbricks`` command and its subcommands.

The console entrypoint (``project.scripts``) is ``databricks_agentbricks.cli:main``, re-exported here from
``databricks_agentbricks.cli.app`` (the command tree) so that path stays stable. The entry function is named
``app`` there rather than ``main`` so it does not shadow this package's re-exported ``main``. These
modules are the command surface; the SDK and deployed-agent runtime live under
``databricks_agentkit``.
"""

import sys


def main() -> None:
    """Console entry point. Hands `eval` commands to the warm server when it is enabled.

    The command tree is imported only on the normal path, so a warm command starts in a few
    milliseconds instead of importing the CLI, MLflow and the Databricks SDK.
    """
    from databricks_agentbricks.cli import warm

    code = warm.try_run(sys.argv[1:])
    if code is not None:
        sys.exit(code)
    from databricks_agentbricks.cli.app import main as run

    run()


__all__ = ["main"]
