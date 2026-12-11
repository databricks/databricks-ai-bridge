import pathlib

import pytest
import tomli
from harness.project import Project, _pin_project_wheels
from harness.run import RunConfig


@pytest.mark.parametrize("include_langchain", [False, True])
def test_project_pins_local_dependency_wheels_without_psycopg_extra(tmp_path, include_langchain):
    project_path = tmp_path / "project"
    project_path.mkdir()
    (project_path / "pyproject.toml").write_text(
        '[project]\nname = "test-agent"\nversion = "0.0.1"\n'
        'dependencies = ["databricks-agentbricks[langgraph]", "databricks-langchain==0.24.0"]\n'
    )
    wheel = tmp_path / "databricks_agentbricks-0.13.0-py3-none-any.whl"
    bridge_wheel = tmp_path / "databricks_ai_bridge-0.23.0-py3-none-any.whl"
    langchain_wheel = tmp_path / "databricks_langchain-0.24.0-py3-none-any.whl"
    for dependency_wheel in [wheel, bridge_wheel, langchain_wheel]:
        dependency_wheel.write_bytes(b"test-wheel")

    _pin_project_wheels(
        project_path, wheel, bridge_wheel, langchain_wheel if include_langchain else None
    )

    configuration = tomli.loads((project_path / "pyproject.toml").read_text())
    assert "databricks-ai-bridge[asyncpg]" in configuration["project"]["dependencies"]
    assert "databricks-ai-bridge[memory]" not in configuration["project"]["dependencies"]
    assert "databricks-langchain==0.24.0" in configuration["project"]["dependencies"]
    sources = configuration["tool"]["uv"]["sources"]
    assert ("databricks-langchain" in sources) == include_langchain
    for source in sources.values():
        assert (project_path / source["path"]).read_bytes() == b"test-wheel"


def test_project_allocate_preserves_langchain_wheel(tmp_path):
    langchain_wheel = pathlib.Path("databricks_langchain-0.24.0-py3-none-any.whl")
    configuration = RunConfig(
        run_id="test",
        output=tmp_path,
        warehouse_id=None,
        model="test-model",
        wheel=pathlib.Path("databricks_agentbricks-0.13.0-py3-none-any.whl"),
        bridge_wheel=None,
        langchain_wheel=langchain_wheel,
    )

    project = Project.allocate(configuration)

    assert project.langchain_wheel == langchain_wheel
