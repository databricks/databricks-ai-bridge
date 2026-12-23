"""Static, offline onboarding checks for ``agentbricks doctor``."""

from __future__ import annotations

import json
import pathlib

import pytest
from click.testing import CliRunner

import databricks_agentbricks.cli.doctor as doctor_module
from databricks_agentbricks.cli.app import agentbricks
from databricks_agentbricks.services.deployment.names import fit_base_name

_SOURCE_WIRING = (
    "from databricks_agentkit import DurableAgentServer\n"
    "from databricks_agentkit.langgraph import checkpointer\n"
    "app = DurableAgentServer()\n"
    "app.invoke(lambda value, context: None)\n"
    "state = checkpointer()\n"
)


def _python_evidence(source: str):
    evidence, error = doctor_module._python_evidence(source.encode())
    assert error is None
    assert evidence is not None
    return evidence


def _write_source_wiring(path: pathlib.Path) -> bytes:
    content = _SOURCE_WIRING.encode()
    path.write_bytes(content)
    return content


def _write_onboarded_project(root: pathlib.Path, framework: str) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / ".agentbricks").mkdir()
    (root / "agent.toml").write_text(
        f'schema_version = 1\n\n[agent]\nframework = "{framework}"\nserver = "agentbricks"\n'
        # A fresh init records a deployment name that fits; pytest's tmp_path names often don't.
        'deployment_name = "my-agent"\n',
        encoding="utf-8",
    )
    (root / ".agentbricks" / "project.toml").write_text(
        f'schema_version = 1\nframework = "{framework}"\ntemplate = "agent-{framework}"\n',
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        "[project]\n"
        'name = "existing-agent"\n'
        f'dependencies = ["databricks-agentbricks[{framework}]>=0.3"]\n',
        encoding="utf-8",
    )
    (root / "app.yaml").write_text('command: ["uv", "run", "start-server"]\n', encoding="utf-8")
    adapter = "checkpointer" if framework == "langgraph" else "session_store"
    (root / "runtime").mkdir()
    (root / "runtime" / "main.py").write_text(
        "from databricks_agentkit import DurableAgentServer\n"
        "\n"
        "def invoke(value, context):\n"
        "    return None\n"
        "\n"
        "app = DurableAgentServer()\n"
        "app.invoke(invoke)\n",
        encoding="utf-8",
    )
    (root / "agent").mkdir()
    (root / "agent" / "agent.py").write_text(
        f"from databricks_agentkit.{framework} import {adapter}\n\nstate = {adapter}()\n",
        encoding="utf-8",
    )


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
def test_fully_onboarded_framework_reports_success(tmp_path: pathlib.Path, framework: str):
    project = tmp_path / framework
    _write_onboarded_project(project, framework)

    result = CliRunner().invoke(agentbricks, ["doctor", str(project)])

    assert result.exit_code == 0, result.output
    assert f"Framework: {framework}" in result.output
    assert "8/8 checks passed — onboarded" in result.output
    assert "[fail]" not in result.output


@pytest.mark.parametrize("framework", ["langgraph", "openai", "pi"])
def test_fresh_generated_project_reports_success(tmp_path: pathlib.Path, framework: str):
    project = tmp_path / framework
    init_result = CliRunner().invoke(
        agentbricks,
        ["init", "--framework", framework, "--disable-chat-app", str(project)],
    )

    assert init_result.exit_code == 0, init_result.output
    result = CliRunner().invoke(agentbricks, ["doctor", str(project)])
    assert result.exit_code == 0, result.output
    assert "8/8 checks passed — onboarded" in result.output


def test_plain_repository_is_a_normal_failed_report(tmp_path: pathlib.Path):
    result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])

    assert result.exit_code == 1
    assert result.exception is not None
    assert "Framework: unknown" in result.output
    assert "[fail] agent_manifest:" in result.output
    assert "not onboarded" in result.output
    assert "agentbricks init --framework <langgraph|openai> --existing <directory>" in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize(
    ("relative_path", "body", "check_id"),
    [
        ("agent.toml", "[agent\n", "agent_manifest"),
        (".agentbricks/project.toml", "schema_version = [\n", "project_metadata"),
    ],
)
def test_malformed_evidence_becomes_a_failed_check(
    tmp_path: pathlib.Path, relative_path: str, body: str, check_id: str
):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / relative_path).write_text(body, encoding="utf-8")

    result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])

    assert result.exit_code == 1
    assert f"[fail] {check_id}: Could not parse" in result.output
    assert "Traceback" not in result.output


def test_semantically_invalid_manifest_becomes_a_failed_check(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    with (tmp_path / "agent.toml").open("a", encoding="utf-8") as manifest:
        manifest.write(
            "\n[[tools]]\n"
            'id = "duplicate"\n'
            'source = { kind = "mcp", service = "system.ai.first" }\n'
            "\n[[tools]]\n"
            'id = "duplicate"\n'
            'source = { kind = "mcp", service = "system.ai.second" }\n'
        )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    checks = {check["id"]: check for check in report["checks"]}
    assert checks["agent_manifest"]["status"] == "fail"
    assert "tool ids must be unique" in checks["agent_manifest"]["detail"]
    # The independently readable server field remains useful even when another manifest section is
    # invalid.
    assert checks["agentbricks_server"]["status"] == "pass"


def test_json_report_has_stable_shape_and_failure_exit_code(tmp_path: pathlib.Path):
    project = tmp_path / "caj-langgraph-agent"
    project.mkdir()
    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(project)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    assert report == {
        "directory": str(project.resolve()),
        "framework": None,
        "onboarded": False,
        "checks": report["checks"],
        "summary": {"total": 8, "passed": 0, "failed": 8},
        "next_step": "agentbricks init --framework <langgraph|openai> --existing <directory>",
    }
    assert [check["id"] for check in report["checks"]] == [
        "agent_manifest",
        "agentbricks_server",
        "project_metadata",
        "agentbricks_dependency",
        "app_command",
        "agent_app",
        "framework_adapter",
        "deployment_name",
    ]
    assert all(set(check) == {"id", "status", "detail"} for check in report["checks"])
    assert {check["status"] for check in report["checks"]} == {"fail"}


def test_directory_defaults_to_current_directory(tmp_path: pathlib.Path, monkeypatch):
    _write_onboarded_project(tmp_path, "openai")
    monkeypatch.chdir(tmp_path)

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.output)
    assert report["directory"] == str(tmp_path.resolve())
    assert report["framework"] == "openai"
    assert report["onboarded"] is True


def test_source_wiring_aliases_are_supported(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / "runtime" / "main.py").write_text(
        "import databricks_agentkit as agentkit_runtime\n"
        "\n"
        "def handler(value, context):\n"
        "    return None\n"
        "\n"
        "application = agentkit_runtime.DurableAgentServer()\n"
        "application.invoke(handler)\n",
        encoding="utf-8",
    )
    (tmp_path / "agent" / "agent.py").write_text(
        "from databricks_agentkit.langgraph import checkpointer as agentkit_checkpointer\n"
        "\n"
        "state = agentkit_checkpointer()\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])

    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "relative_path",
    [
        "tests/wiring.py",
        "wiring_test.py",
        "example/wiring.py",
        "examples/wiring.py",
        "old/wiring.py",
        "stale/wiring.py",
    ],
)
def test_test_only_source_evidence_is_ignored(tmp_path: pathlib.Path, relative_path: str):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / "runtime" / "main.py").unlink()
    (tmp_path / "agent" / "agent.py").unlink()
    evidence_path = tmp_path / relative_path
    evidence_path.parent.mkdir(exist_ok=True)
    evidence_path.write_text(
        "from databricks_agentkit import DurableAgentServer\n"
        "from databricks_agentkit.langgraph import checkpointer\n"
        "\n"
        "app = DurableAgentServer()\n"
        "app.invoke(lambda value, context: None)\n"
        "state = checkpointer()\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agent_app"]["status"] == "fail"
    assert checks["framework_adapter"]["status"] == "fail"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = DurableAgentServer()\n"
            "app.invoke(handler)\n",
            True,
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = object()\n"
            "app.invoke(handler)\n"
            "app = DurableAgentServer()\n",
            False,
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = DurableAgentServer()\n"
            "app.invoke(handler)\n"
            "app = object()\n",
            True,
        ),
        (
            "from databricks_agentkit import DurableAgentServer\nDurableAgentServer().invoke(handler)\n",
            False,
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = DurableAgentServer()\n"
            "@app.invoke\n"
            "def handler(value, context):\n"
            "    return None\n",
            True,
        ),
        (
            "from databricks_agentkit.runtime import DurableAgentServer as RuntimeApp\n"
            "app = RuntimeApp()\n"
            "app.invoke(handler)\n",
            True,
        ),
    ],
)
def test_agent_app_registration_uses_source_order_and_bound_instances(source: str, expected: bool):
    assert _python_evidence(source).agent_app_invoked is expected


@pytest.mark.parametrize(
    "source",
    [
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "def wire(DurableAgentServer):\n"
            "    app = DurableAgentServer()\n"
            "    app.invoke(handler)\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "def wire():\n"
            "    app = DurableAgentServer()\n"
            "    app.invoke(handler)\n"
            "    from fake_runtime import DurableAgentServer\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "DurableAgentServer = lambda: object()\n"
            "app = DurableAgentServer()\n"
            "app.invoke(handler)\n"
        ),
    ],
)
def test_agent_app_import_is_not_used_after_lexical_shadowing(source: str):
    assert _python_evidence(source).agent_app_invoked is False


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "adapter()\n"
            "adapter = lambda: None\n",
            True,
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "adapter = lambda: None\n"
            "adapter()\n",
            False,
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "def adapter():\n"
            "    return None\n"
            "adapter()\n",
            False,
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "def wire(adapter):\n"
            "    adapter()\n",
            False,
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "def wire():\n"
            "    adapter()\n"
            "    from fake_adapter import adapter\n",
            False,
        ),
    ],
)
def test_adapter_alias_counts_only_while_it_resolves_to_supported_symbol(
    source: str, expected: bool
):
    evidence = _python_evidence(source)
    assert bool(evidence.adapters) is expected


@pytest.mark.parametrize(
    "source",
    [
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "for DurableAgentServer in factories:\n"
            "    app = DurableAgentServer()\n"
            "    app.invoke(handler)\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "with manager() as DurableAgentServer:\n"
            "    app = DurableAgentServer()\n"
            "    app.invoke(handler)\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = DurableAgentServer()\n"
            "registrations = [app.invoke(handler) for app in applications]\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "app = DurableAgentServer()\n"
            "match payload:\n"
            '    case {"app": app}:\n'
            "        app.invoke(handler)\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "async def wire():\n"
            "    async for DurableAgentServer in factories:\n"
            "        app = DurableAgentServer()\n"
            "        app.invoke(handler)\n"
        ),
        (
            "from databricks_agentkit import DurableAgentServer\n"
            "async def wire():\n"
            "    async with manager() as DurableAgentServer:\n"
            "        app = DurableAgentServer()\n"
            "        app.invoke(handler)\n"
        ),
    ],
)
def test_agent_app_is_shadowed_by_control_flow_bindings(source: str):
    assert _python_evidence(source).agent_app_invoked is False


@pytest.mark.parametrize(
    "source",
    [
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "for adapter in adapters:\n"
            "    adapter()\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "with manager() as adapter:\n"
            "    adapter()\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "values = [adapter() for adapter in adapters]\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "match payload:\n"
            '    case {"adapter": adapter}:\n'
            "        adapter()\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "async def wire():\n"
            "    async for adapter in adapters:\n"
            "        adapter()\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "async def wire():\n"
            "    async with manager() as adapter:\n"
            "        adapter()\n"
        ),
    ],
)
def test_adapter_is_shadowed_by_control_flow_bindings(source: str):
    assert not _python_evidence(source).adapters


@pytest.mark.parametrize(
    "source",
    [
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "for adapter in adapter():\n"
            "    pass\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "with adapter() as adapter:\n"
            "    pass\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "values = [item for item in adapter()]\n"
        ),
        (
            "from databricks_agentkit.langgraph import checkpointer as adapter\n"
            "match payload:\n"
            "    case _:\n"
            "        adapter()\n"
        ),
    ],
)
def test_adapter_calls_before_or_without_control_flow_rebinding_still_count(source: str):
    assert _python_evidence(source).adapters


def test_bound_agent_app_survives_unrelated_comprehension_target():
    evidence = _python_evidence(
        "from databricks_agentkit import DurableAgentServer\n"
        "app = DurableAgentServer()\n"
        "registrations = [app.invoke(handler) for item in items]\n"
    )

    assert evidence.agent_app_invoked is True


def test_agent_app_without_invoke_registration_fails(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "openai")
    (tmp_path / "runtime" / "main.py").write_text(
        "from databricks_agentkit import DurableAgentServer\n\napp = DurableAgentServer()\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agent_app"]["status"] == "fail"
    assert checks["framework_adapter"]["status"] == "pass"


def test_nonexistent_agentkit_symbols_do_not_count_as_source_wiring(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / "runtime" / "main.py").write_text(
        "from databricks_agentkit.not_real import DurableAgentServer\n"
        "\n"
        "app = DurableAgentServer()\n"
        "app.invoke(lambda value, context: None)\n",
        encoding="utf-8",
    )
    (tmp_path / "agent" / "agent.py").write_text(
        "from databricks_agentkit.langgraph import imaginary_adapter\n\nstate = imaginary_adapter()\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agent_app"]["status"] == "fail"
    assert checks["framework_adapter"]["status"] == "fail"


def test_source_scan_budget_makes_source_checks_incomplete(tmp_path: pathlib.Path, monkeypatch):
    _write_onboarded_project(tmp_path, "langgraph")
    monkeypatch.setattr(doctor_module, "_MAX_SCAN_ENTRIES", 1)

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agent_app"]["status"] == "fail"
    assert checks["framework_adapter"]["status"] == "fail"
    assert "exceeded its limit" in checks["agent_app"]["detail"]
    assert "exceeded its limit" in checks["framework_adapter"]["detail"]


def test_directory_budget_processes_exact_limit_and_fails_on_next(
    tmp_path: pathlib.Path, monkeypatch
):
    _write_source_wiring(tmp_path / "main.py")
    monkeypatch.setattr(doctor_module, "_MAX_SCAN_DIRECTORIES", 1)

    exact = doctor_module._scan_sources(tmp_path)
    (tmp_path / "nested").mkdir()
    overflow = doctor_module._scan_sources(tmp_path)

    assert exact.truncated is False
    assert exact.agent_app == pathlib.Path("main.py")
    assert overflow.truncated is True


def test_entry_budget_processes_exact_limit_and_fails_on_next(tmp_path: pathlib.Path, monkeypatch):
    _write_source_wiring(tmp_path / "main.py")
    monkeypatch.setattr(doctor_module, "_MAX_SCAN_ENTRIES", 1)

    exact = doctor_module._scan_sources(tmp_path)
    (tmp_path / "README.md").write_text("extra", encoding="utf-8")
    overflow = doctor_module._scan_sources(tmp_path)

    assert exact.truncated is False
    assert exact.agent_app == pathlib.Path("main.py")
    assert overflow.truncated is True


def test_source_file_budget_processes_exact_limit_and_fails_on_next(
    tmp_path: pathlib.Path, monkeypatch
):
    _write_source_wiring(tmp_path / "main.py")
    monkeypatch.setattr(doctor_module, "_MAX_SOURCE_FILES", 1)

    exact = doctor_module._scan_sources(tmp_path)
    (tmp_path / "other.py").write_text("value = 1\n", encoding="utf-8")
    overflow = doctor_module._scan_sources(tmp_path)

    assert exact.truncated is False
    assert exact.agent_app == pathlib.Path("main.py")
    assert overflow.truncated is True


def test_source_checks_let_found_evidence_stand_despite_truncation():
    evidence = doctor_module._SourceEvidence(
        agent_app=pathlib.Path("runtime/main.py"),
        adapters={"langgraph": pathlib.Path("agent/agent.py")},
        parse_failures=0,
        unreadable_files=0,
        truncated=True,
    )

    agent_app_check, adapter_check = doctor_module._source_checks(evidence, "langgraph")

    assert agent_app_check.status == "pass"
    assert adapter_check.status == "pass"
    assert "the bounded source scan exceeded its limit" in agent_app_check.detail
    assert "the bounded source scan exceeded its limit" in adapter_check.detail


def test_source_total_byte_budget_processes_exact_limit_and_fails_on_next(
    tmp_path: pathlib.Path, monkeypatch
):
    content = _write_source_wiring(tmp_path / "main.py")
    monkeypatch.setattr(doctor_module, "_MAX_SOURCE_TOTAL_BYTES", len(content))

    exact = doctor_module._scan_sources(tmp_path)
    (tmp_path / "other.py").write_text("value = 1\n", encoding="utf-8")
    overflow = doctor_module._scan_sources(tmp_path)

    assert exact.truncated is False
    assert exact.agent_app == pathlib.Path("main.py")
    assert overflow.truncated is True


def test_per_file_byte_budget_processes_exact_limit_and_fails_on_next_byte(
    tmp_path: pathlib.Path, monkeypatch
):
    source = tmp_path / "main.py"
    content = _write_source_wiring(source)
    monkeypatch.setattr(doctor_module, "_MAX_SOURCE_BYTES", len(content))

    exact = doctor_module._scan_sources(tmp_path)
    source.write_bytes(content + b"\n")
    overflow = doctor_module._scan_sources(tmp_path)

    assert exact.truncated is False
    assert exact.agent_app == pathlib.Path("main.py")
    assert overflow.truncated is True


def test_deep_expression_is_reported_as_unparseable_without_traceback(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    deep_expression = "value = " + "+".join(["1"] * 5_000) + "\n"
    (tmp_path / "agent" / "agent.py").write_text(deep_expression, encoding="utf-8")

    result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])

    assert result.exit_code == 1
    assert "Python file(s) did not parse" in result.output
    assert "Traceback" not in result.output


def test_over_limit_integer_literal_is_reported_as_unparseable_without_raising():
    source = ("x = " + "1" * 5000 + "\n").encode()

    evidence, error = doctor_module._python_evidence(source)

    assert evidence is None
    assert error


def test_symlink_loop_is_reported_without_raising(tmp_path: pathlib.Path):
    link = tmp_path / "loop"
    link.symlink_to(link)

    content, error = doctor_module._bounded_bytes(
        tmp_path, link, description="agent manifest", limit=1024
    )

    assert content is None
    assert error


def test_deploy_generated_app_command_placeholder_fails(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / "app.yaml").write_text(
        "command: [\"# TODO: set your run command, e.g. ['uvicorn', 'app:app']\"]\n",
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["app_command"]["status"] == "fail"
    assert "placeholder" in checks["app_command"]["detail"]


@pytest.mark.parametrize(
    ("framework", "requirement"),
    [
        (
            "langgraph",
            "databricks.agentbricks[LangGraph]>=0.3 ; python_version >= '3.10'",
        ),
        (
            "openai",
            "Databricks_AgentBricks[OpenAI] @ https://example.invalid/agentbricks.whl ; python_version < '1'",
        ),
    ],
)
def test_agentbricks_dependency_supports_pep508_forms(
    tmp_path: pathlib.Path, framework: str, requirement: str
):
    _write_onboarded_project(tmp_path, framework)
    (tmp_path / "pyproject.toml").write_text(
        f'[project]\nname = "existing-agent"\ndependencies = [{json.dumps(requirement)}]\n',
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 0, result.output
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agentbricks_dependency"]["status"] == "pass"


def test_malformed_agentbricks_requirement_fails(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path, "langgraph")
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "existing-agent"\ndependencies = ["databricks-agentbricks[langgraph"]\n',
        encoding="utf-8",
    )

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    assert result.exit_code == 1
    checks = {check["id"]: check for check in json.loads(result.output)["checks"]}
    assert checks["agentbricks_dependency"]["status"] == "fail"
    assert "invalid PEP 508 requirement" in checks["agentbricks_dependency"]["detail"]


def test_unknown_framework_next_step_requires_explicit_choice(tmp_path: pathlib.Path):
    text_result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])
    json_result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path)])

    expected = "agentbricks init --framework <langgraph|openai> --existing <directory>"
    assert text_result.exit_code == 1
    assert expected in text_result.output
    assert json_result.exit_code == 1
    assert json.loads(json_result.output)["next_step"] == expected


def test_text_output_sanitizes_and_truncates_repository_content(tmp_path: pathlib.Path):
    project = tmp_path / ("repo\n\x1b[31m" + ("a" * 160)) / ("b" * 100)
    _write_onboarded_project(project, "langgraph")
    (project / "app.yaml").write_text(
        'command: ["uv", "secret\\n\\u001b[31mcommand"]\n',
        encoding="utf-8",
    )

    text_result = CliRunner().invoke(agentbricks, ["doctor", str(project)])
    json_result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(project)])

    assert text_result.exit_code == 0, text_result.output
    assert "\x1b" not in text_result.output
    assert "secret" not in text_result.output
    assert str(project.resolve()) not in text_result.output
    assert r"\n\u001b" in text_result.output
    assert "…" in text_result.output
    assert json_result.exit_code == 0, json_result.output
    assert json.loads(json_result.output)["directory"] == str(project.resolve())


def test_unexpected_inspection_failure_becomes_a_clean_cli_error(
    tmp_path: pathlib.Path, monkeypatch
):
    def _boom(directory: pathlib.Path):
        raise RuntimeError("boom")

    monkeypatch.setattr(doctor_module, "inspect_project", _boom)

    result = CliRunner().invoke(agentbricks, ["doctor", str(tmp_path)])

    assert result.exit_code != 0
    assert "Traceback" not in result.output


def test_doctor_is_registered_and_help_documents_directory():
    runner = CliRunner()

    root = runner.invoke(agentbricks, ["--help"])
    command = runner.invoke(agentbricks, ["doctor", "--help"])

    assert root.exit_code == 0, root.output
    assert "doctor" in root.output
    assert command.exit_code == 0, command.output
    assert "Usage: agentbricks doctor [OPTIONS] [DIRECTORY]" in command.output
    assert "defaults to the current directory" in command.output
    assert "EXAMPLES" in command.output
    assert "agentbricks doctor ." in command.output


def _deployment_name_check(report: dict) -> dict:
    return next(check for check in report["checks"] if check["id"] == "deployment_name")


def test_deployment_name_check_passes_for_recorded_name(tmp_path: pathlib.Path):
    project = tmp_path / "caj-langgraph-agent"
    _write_onboarded_project(project, "langgraph")

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(project)])

    assert result.exit_code == 0, result.output
    check = _deployment_name_check(json.loads(result.output))
    assert check == {
        "id": "deployment_name",
        "status": "pass",
        "detail": "'my-agent' deploys as agent-bricks-my-agent (21/30).",
    }


def test_deployment_name_check_fails_for_long_directory_with_the_fix(tmp_path: pathlib.Path):
    project = tmp_path / "caj-langgraph-agent"
    _write_onboarded_project(project, "langgraph")
    manifest = project / "agent.toml"
    manifest.write_text(
        manifest.read_text().replace('deployment_name = "my-agent"\n', ""), encoding="utf-8"
    )
    fix = f"agentbricks deploy {fit_base_name('caj-langgraph-agent')}"

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(project)])

    assert result.exit_code == 1
    report = json.loads(result.output)
    check = _deployment_name_check(report)
    assert check["status"] == "fail"
    assert check["detail"] == (
        "No deployment_name in agent.toml, and the directory name 'caj-langgraph-agent' is too "
        "long to deploy (agent-bricks-caj-langgraph-agent is 32 > 30). Fix: " + fix
    )
    # The name is the only problem, so the next step is the deploy fix rather than a migration.
    assert report["summary"] == {"total": 8, "passed": 7, "failed": 1}
    assert report["next_step"] == fix

    text = CliRunner().invoke(agentbricks, ["doctor", str(project)])
    assert f"Next: run `{fix}` to deploy under a name that fits" in text.output


def test_deployment_name_check_fails_for_invalid_recorded_name(tmp_path: pathlib.Path):
    _write_onboarded_project(tmp_path / "proj", "openai")
    manifest = tmp_path / "proj" / "agent.toml"
    manifest.write_text(manifest.read_text().replace('"my-agent"', '"My_Agent"'), encoding="utf-8")

    result = CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(tmp_path / "proj")])

    check = _deployment_name_check(json.loads(result.output))
    assert check["status"] == "fail"
    assert check["detail"].startswith("agent.toml deployment_name 'My_Agent' is not a valid")
    assert check["detail"].endswith("Fix: agentbricks deploy my-agent")


def test_deployment_name_failure_with_other_failures_keeps_migration_step(tmp_path: pathlib.Path):
    project = tmp_path / "caj-langgraph-agent"
    project.mkdir()

    report = json.loads(
        CliRunner().invoke(agentbricks, ["--output", "json", "doctor", str(project)]).output
    )

    assert _deployment_name_check(report)["status"] == "fail"
    assert report["next_step"].startswith("agentbricks init --framework")


def _pi_function(tool_id: str) -> str:
    return f"""
[[tools]]
id = "{tool_id}"
auth = "user"
source = {{kind = "uc_function", function = "main.tools.lookup"}}
"""


@pytest.mark.parametrize(
    "binding",
    [
        _pi_function("lookup.v2"),
        "".join(_pi_function(f"lookup{i}") for i in range(9)),
        _pi_function("lookup") + "policy = {approval = true}",
        _pi_function("lookup") + "requires_approval = true",
        '[memory_store]\nname = "unused"',
    ],
)
def test_doctor_rejects_unsupported_pi_bindings(tmp_path, binding):
    root = tmp_path / "chat"
    result = CliRunner().invoke(agentbricks, ["init", "--framework", "pi", str(root)])
    assert result.exit_code == 0, result.output
    with (root / "agent.toml").open("a") as file:
        file.write("\n" + binding + "\n")
    report = doctor_module.inspect_project(root)
    check = next(c for c in report["checks"] if c["id"] == "agent_manifest")
    assert check["status"] == "fail"
    assert "Pi" in check["detail"]


@pytest.mark.parametrize("failure", ["manifest", "app", "name"])
def test_pi_doctor_guides_repairs_in_the_existing_project(tmp_path, failure):
    runner = CliRunner()
    root = tmp_path / "chat"
    result = runner.invoke(agentbricks, ["init", "--framework", "pi", str(root)])
    assert result.exit_code == 0, result.output
    path = root / ("app.yaml" if failure == "app" else "agent.toml")
    original = path.read_text()
    if failure == "manifest":
        path.write_text(original.replace("required = true", "required = false"))
    elif failure == "name":
        path.write_text(
            original.replace('deployment_name = "chat"', 'deployment_name = "Bad_Name"')
        )
    else:
        path.unlink()

    text = runner.invoke(agentbricks, ["doctor", str(root)])
    report = runner.invoke(agentbricks, ["-o", "json", "doctor", str(root)])
    assert text.exit_code == report.exit_code == 1
    step = json.loads(report.output)["next_step"]
    assert step in text.output
    assert "agentbricks init" not in text.output
    assert "migration instructions" not in text.output
    if failure == "name":
        assert step.startswith("agentbricks deploy ")
    else:
        assert ("agent.toml" if failure == "manifest" else "this Pi project") in step
        assert "agentbricks doctor" in step

    path.write_text(original)
    repaired = runner.invoke(agentbricks, ["doctor", str(root)])
    assert repaired.exit_code == 0, repaired.output
    assert "8/8 checks passed" in repaired.output
