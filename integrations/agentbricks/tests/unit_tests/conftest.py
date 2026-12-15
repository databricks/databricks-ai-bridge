"""Shared fixtures for the Agent Bricks CLI unit tests.

Service tests inject their collaborators directly; a directory-wide patch of the old deploy
module would mask the new boundaries and fails because that function no longer exists.
"""

import pytest

from databricks_agentbricks.agent_hint import AGENT_ENV_MARKERS, AGENT_ENV_VALUES


@pytest.fixture(autouse=True)
def human_cli_environment(monkeypatch):
    """Keep ordinary CLI assertions independent of the agent running the tests."""
    for name in (*AGENT_ENV_MARKERS, *AGENT_ENV_VALUES, "TERM_PROGRAM"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("AGENTBRICKS_DISABLE_AGENT_HINT", raising=False)


@pytest.fixture(autouse=True)
def no_telemetry(monkeypatch):
    """Every command sends telemetry through a real client built from the developer's ambient
    Databricks auth, which shells out and makes network calls; telemetry tests opt back in."""
    monkeypatch.setenv("AGENTBRICKS_DISABLE_TELEMETRY", "1")


@pytest.fixture(autouse=True)
def isolated_config_home(monkeypatch, tmp_path_factory):
    """Commands with telemetry enabled record their invocation under the config home; keep that
    (and the saved profile) out of the developer's real `~/.agentbricks`."""
    monkeypatch.setenv("AGENTBRICKS_CONFIG_HOME", str(tmp_path_factory.mktemp("agentbricks-home")))


class _AnsweringAppProbe:
    """An App probe that sees the server answer at once, without credentials or network."""

    def __init__(self, *args, **kwargs) -> None:
        self.urls: list[str] = []

    def probe(self, url: str):
        from databricks_agentbricks.clients.app_probe import ProbeResult

        self.urls.append(url)
        return ProbeResult("answered", "HTTP 200")


@pytest.fixture(autouse=True)
def answering_app_probe(monkeypatch):
    """CLI deploy tests build a real service; its readiness probe would fetch an OAuth token and
    call the App, so it answers at once here. Readiness tests replace it or inject their own."""
    monkeypatch.setattr("databricks_agentbricks.cli.deploy.AppProbe", _AnsweringAppProbe)


@pytest.fixture
def deployable_tmp_path(tmp_path):
    """A minimal app.yaml in ``tmp_path``, since deploy refuses a source without one. Deploy test
    modules opt in with ``pytestmark``; a test that writes its own app.yaml replaces it."""
    (tmp_path / "app.yaml").write_text("command: [python, app.py]\n")
    return tmp_path


@pytest.fixture
def sandbox_downscope_enabled(monkeypatch):
    """Turn on the disabled sandbox downscope gate to cover the retained scoped path."""
    # Some runtime tests re-import tool_manifest, so the CLI's module object and the one a fresh
    # import returns can differ; patch both so every reader sees the gate.
    import importlib

    from databricks_agentbricks.projects import agent_project

    current = importlib.import_module("databricks_agentkit.runtime.tool_manifest")
    for module in {id(m): m for m in (agent_project.tool_manifest, current)}.values():
        monkeypatch.setattr(module, "SANDBOX_DOWNSCOPE_ENABLED", True)
