"""`agentbricks deploy`: every tool works on the deployed App, and `deployments delete --delete-all` removes it.

`agentbricks deploy` returns once the App is running its new source, so the test invokes it at once.
"""

from __future__ import annotations

import json

from harness.agentbricks_cli import AgentbricksCli
from harness.cleanup import Cleanup
from harness.project import Project
from harness.workspace import Workspace
from tool_definitions import Tool


# Deploy needs a live workspace, which `workspace_client` requires.
def test_deploy(
    agentbricks_cli: AgentbricksCli,
    workspace_client: Workspace,
    project: Project,
    cleanup: Cleanup,
    tools: tuple[Tool, ...],
    subtests,
) -> None:
    agentbricks_cli.run(f"init --framework langgraph {project.path}", timeout=600)
    project.pin_runtime()
    app = project.app_name
    # Before deploy: a deploy that fails partway can still leave the App behind.
    cleanup(f"deployments delete {app} --delete-source --yes")
    for tool in tools:
        if tool.add_command:
            agentbricks_cli.run(f"tools add {tool.add_command} --source {project.path}")
        project.write_files(tool.files)

    deployed = json.loads(
        agentbricks_cli.run(
            f"--output json deploy {app} --source {project.path}", timeout=2400
        ).stdout
    )
    cleanup(f"memory stores delete memory-stores/{deployed['memory_store']} --yes")
    cleanup(f"sessions stores delete {deployed['session_store']} --yes")
    for tool in tools:
        with subtests.test(tool=tool.name):
            output = agentbricks_cli.invoke(app, tool.prompt)
            tool.assert_called(output)

    deleted = json.loads(
        agentbricks_cli.run(
            f"--output json deployments delete {app} --delete-all --yes", timeout=1500
        ).stdout
    )
    experiment_id = deployed.get("trace_experiment_id")
    expected = {"memory_store": "deleted", "session_store": "deleted"}
    if experiment_id:
        expected["experiment"] = "deleted"
    assert {r["kind"]: r["status"] for r in deleted["resources"]} == expected, deleted
    if experiment_id:
        # MLflow deletes are soft: the experiment moves to the trash.
        experiment = workspace_client.client.experiments.get_experiment(experiment_id).experiment
        assert experiment is not None and experiment.lifecycle_stage == "deleted", experiment
