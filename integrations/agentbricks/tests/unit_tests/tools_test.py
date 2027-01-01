"""Unit tests for manifest-backed ``agentbricks tools`` commands."""

from __future__ import annotations

import json
import pathlib

import pytest
from click.testing import CliRunner

from databricks_agentbricks.cli.sandbox import add_sandbox
from databricks_agentbricks.cli.tools import tools
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.projects.agent_project import AgentProject, ToolSpec
from databricks_agentbricks.projects.config import write_project_metadata
from databricks_agentkit.runtime import tool_manifest

# The scoped sandbox path is retained behind a disabled gate; these tests cover it with the gate on.
pytestmark = pytest.mark.usefixtures("sandbox_downscope_enabled")


class _Ctx:
    def __init__(self, output: str = "text", *, client=None):
        self.output = output
        self._client = client or _Client()

    def client(self):
        return self._client


class _Client:
    def __init__(self, service="system.ai.web_search", error=None, lookup_error=None):
        self.service = service
        self.error = error
        # Raised by the UC function and Genie space lookups; None means the resource exists.
        self.lookup_error = lookup_error
        self.calls = []

    def get_mcp_service(self, service):
        self.calls.append(service)
        if self.error:
            raise self.error
        if service != self.service:
            raise AgentCliError("MCP service does not exist.", error_code="NOT_FOUND")
        return {"name": f"mcp-services/{service}"}

    def get_uc_function(self, name):
        self.calls.append(name)
        if self.lookup_error:
            raise self.lookup_error
        return {"full_name": name}

    def get_genie_space(self, space_id):
        self.calls.append(space_id)
        if self.lookup_error:
            raise self.lookup_error
        return {"space_id": space_id}


@pytest.mark.parametrize("auth", [None, "app", "user"])
@pytest.mark.parametrize(
    "arguments",
    [
        ["mcp", "system.ai.web_search"],
        ["sandbox", "--scope", "volume:main.data.files"],
        ["uc-function", "main.tools.lookup"],
    ],
)
def test_add_managed_tool_writes_explicit_auth(tmp_path, arguments, auth):
    project = _project(tmp_path)
    options = ["--auth", auth] if auth else []
    result = CliRunner().invoke(
        tools, ["add", *arguments, *options, "--source", str(project)], obj=_Ctx()
    )
    assert result.exit_code == 0, result.output
    assert AgentProject.load(project).tools[0].auth == (auth or "user")
    assert f'auth = "{auth or "user"}"' in (project / "agent.toml").read_text()


def test_add_user_uc_function_preserves_legacy_binding_auth(tmp_path):
    project = _project(tmp_path)
    manifest = AgentProject.load(project)
    legacy = ToolSpec.uc_function("legacy", function="main.tools.legacy")
    manifest.add_tool(legacy)
    manifest.write()
    result = CliRunner().invoke(
        tools,
        ["add", "uc-function", "main.tools.lookup", "--auth", "user", "--source", str(project)],
        obj=_Ctx(),
    )
    assert result.exit_code == 0, result.output
    assert AgentProject.load(project).tools == [
        legacy,
        ToolSpec.uc_function("lookup", function="main.tools.lookup", auth="user"),
    ]


def _project(
    tmp_path: pathlib.Path,
    framework: str = "langgraph",
    *,
    template: str | None = None,
) -> pathlib.Path:
    project = tmp_path / f"agent-{framework}"
    (project / "agent" / "tools").mkdir(parents=True)
    (project / "tests" / "tools").mkdir(parents=True)
    (project / "agent" / "mcps.py").write_text("ORIGINAL = True\n", encoding="utf-8")
    write_project_metadata(project, framework=framework, template=template or f"agent-{framework}")
    server = "custom" if (template or "").startswith("custom-agent-") else "agentbricks"
    AgentProject.create(project, framework=framework, server=server).write()
    return project


def _disable_downscope(monkeypatch):
    monkeypatch.setattr(tool_manifest, "SANDBOX_DOWNSCOPE_ENABLED", False)


@pytest.mark.parametrize("auth", ["user", "app"])
def test_add_unscoped_sandbox_by_default(tmp_path, monkeypatch, auth):
    _disable_downscope(monkeypatch)
    project = _project(tmp_path)

    result = CliRunner().invoke(
        tools, ["add", "sandbox", "--auth", auth, "--source", str(project)], obj=_Ctx()
    )

    assert result.exit_code == 0, result.output
    loaded = AgentProject.load(project).tools[0]
    assert (loaded.source.kind, loaded.auth, loaded.policy.downscope) == ("sandbox", auth, ())
    manifest = (project / "agent.toml").read_text()
    assert "policy = {databricks_access_token_included = true}" in manifest
    assert "downscope" not in manifest


@pytest.mark.parametrize(
    "option",
    [["--scope", "volume:main.data.files"], ["--permission", "read_only"]],
)
def test_add_sandbox_rejects_disabled_scope_options_without_project_changes(
    tmp_path, monkeypatch, option
):
    _disable_downscope(monkeypatch)
    project = _project(tmp_path)
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}

    result = CliRunner().invoke(
        tools, ["add", "sandbox", *option, "--source", str(project)], obj=_Ctx()
    )

    assert result.exit_code != 0
    assert "--scope and --permission are not supported for sandbox tools." in result.output
    assert "without --scope or --permission" in result.output
    assert {path: path.read_bytes() for path in project.rglob("*") if path.is_file()} == before


def test_add_sandbox_help_hides_disabled_scope_options(monkeypatch):
    # `hidden` is fixed when the command is defined, with the shipped gate off.
    result = CliRunner().invoke(tools, ["add", "sandbox", "--help"])

    assert result.exit_code == 0, result.output
    assert "--scope" not in result.output
    assert "--permission" not in result.output


def test_add_sandbox_only_updates_manifest(tmp_path: pathlib.Path):
    project = _project(tmp_path)

    result = CliRunner().invoke(
        tools,
        ["add", "sandbox", "--scope", "volume:main.data.files", "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code == 0, result.output
    loaded = AgentProject.load(project)
    assert loaded.tools[0].source.kind == "sandbox"
    assert loaded.tools[0].policy.downscope[0].resource == "volume:main.data.files"
    assert loaded.tools[0].policy.databricks_access_token_included is True
    assert "databricks_access_token_included = true" in (project / "agent.toml").read_text()
    assert (project / "agent" / "mcps.py").read_text(encoding="utf-8") == "ORIGINAL = True\n"


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("permission", ["read_only", "read_write"])
def test_add_table_sandbox_when_gate_is_enabled(
    tmp_path, monkeypatch, framework, legacy, permission
):
    monkeypatch.setattr(tool_manifest, "SANDBOX_TABLE_SCOPES_ENABLED", True)
    project = _project(tmp_path, framework)
    args = [
        "--scope",
        "table:main.data.rows",
        "--scope",
        "volume:main.data.files",
        "--scope",
        "table:main.data.rows",
        "--permission",
        permission,
        "--source",
        str(project),
    ]
    command = add_sandbox if legacy else tools
    if not legacy:
        args = ["add", "sandbox", *args]

    result = CliRunner().invoke(command, args, obj=_Ctx())

    assert result.exit_code == 0, result.output
    loaded = AgentProject.load(project)
    assert [(scope.resource, scope.permission) for scope in loaded.tools[0].policy.downscope] == [
        ("table:main.data.rows", permission),
        ("volume:main.data.files", permission),
    ]
    assert (project / "agent" / "mcps.py").read_text() == "ORIGINAL = True\n"
    before = (project / "agent.toml").read_bytes()
    repeated = CliRunner().invoke(command, args, obj=_Ctx())
    assert repeated.exit_code == 0, repeated.output
    assert (project / "agent.toml").read_bytes() == before


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("auth", ["user", "app"])
@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("permission", ["read_only", "read_write"])
@pytest.mark.parametrize(
    ("scope", "message"),
    [
        ("table:main.data.rows", "Table sandbox scopes are not supported"),
        ("workspace:/Workspace/Shared", "Workspace sandbox scopes are not supported"),
        ("/Workspace/Shared", "Workspace sandbox scopes are not supported"),
        ("/Workspace/Shared/report:2026", "Workspace sandbox scopes are not supported"),
    ],
)
def test_add_sandbox_rejects_unsupported_scope_without_project_changes(
    tmp_path, framework, auth, legacy, permission, scope, message
):
    project = _project(tmp_path, framework)
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}
    args = [
        "--scope",
        "volume:main.data.files",
        "--scope",
        scope,
        "--permission",
        permission,
        "--source",
        str(project),
    ]
    if legacy:
        command = add_sandbox
    else:
        command = tools
        args = ["add", "sandbox", *args, "--auth", auth]

    result = CliRunner().invoke(command, args, obj=_Ctx())

    assert result.exit_code != 0
    assert message in result.output
    assert {path: path.read_bytes() for path in project.rglob("*") if path.is_file()} == before


def test_add_sandbox_can_disable_databricks_token_env(tmp_path: pathlib.Path):
    project = _project(tmp_path)

    result = CliRunner().invoke(
        tools,
        [
            "add",
            "sandbox",
            "--scope",
            "volume:main.data.files",
            "--no-databricks-access-token-included",
            "--source",
            str(project),
        ],
        obj=_Ctx(),
    )

    assert result.exit_code == 0, result.output
    loaded = AgentProject.load(project)
    assert loaded.tools[0].policy.databricks_access_token_included is False
    assert "databricks_access_token_included = false" in (project / "agent.toml").read_text()


@pytest.mark.parametrize("output", ["text", "json"])
def test_add_sandbox_with_image_uri_writes_environment(tmp_path, monkeypatch, output):
    _disable_downscope(monkeypatch)
    project = _project(tmp_path)
    image_uri = "main.images.sandbox:v1"

    result = CliRunner().invoke(
        tools,
        ["add", "sandbox", "--image-uri", image_uri, "--source", str(project)],
        obj=_Ctx(output),
    )

    assert result.exit_code == 0, result.output
    loaded = AgentProject.load(project).tools[0]
    assert loaded.environment is not None
    assert loaded.environment.image_uri == image_uri
    manifest = (project / "agent.toml").read_text()
    assert 'environment = {image_uri = "main.images.sandbox:v1"}' in manifest
    if output == "json":
        assert json.loads(result.output)["tool"]["image_uri"] == image_uri
    else:
        assert image_uri in result.output


def test_add_sandbox_without_image_uri_omits_environment(tmp_path, monkeypatch):
    _disable_downscope(monkeypatch)
    project = _project(tmp_path)

    result = CliRunner().invoke(
        tools,
        [
            "add",
            "sandbox",
            "--source",
            str(project),
        ],
        obj=_Ctx("json"),
    )

    assert result.exit_code == 0, result.output
    assert AgentProject.load(project).tools[0].environment is None
    assert "environment" not in (project / "agent.toml").read_text()
    assert "image_uri" not in json.loads(result.output)["tool"]


@pytest.mark.parametrize("image_uri", ["", " main.images.sandbox:v1", "main.images.sandbox v1"])
def test_add_sandbox_rejects_invalid_image_uri_without_project_changes(
    tmp_path, monkeypatch, image_uri
):
    _disable_downscope(monkeypatch)
    project = _project(tmp_path)
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}

    result = CliRunner().invoke(
        tools,
        ["add", "sandbox", "--image-uri", image_uri, "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code != 0
    assert "environment.image_uri" in result.output
    assert {path: path.read_bytes() for path in project.rglob("*") if path.is_file()} == before


def test_generic_mcp_rejects_sandbox_scope(tmp_path: pathlib.Path):
    project = _project(tmp_path)

    result = CliRunner().invoke(
        tools,
        [
            "add",
            "mcp",
            "system.ai.web_search",
            "--scope",
            "volume:main.data.files",
            "--source",
            str(project),
        ],
        obj=_Ctx(),
    )

    assert result.exit_code != 0
    assert "No such option" in result.output
    assert "--scope" in result.output
    assert AgentProject.load(project).tools == []


def test_add_mcp_and_uc_function_write_typed_manifest_records(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    runner = CliRunner()

    mcp = runner.invoke(
        tools,
        ["add", "mcp", "system.ai.web_search", "--name", "web", "--source", str(project)],
        obj=_Ctx(),
    )
    uc = runner.invoke(
        tools,
        [
            "add",
            "uc-function",
            "main.tools.lookup_ticket",
            "--source",
            str(project),
        ],
        obj=_Ctx(),
    )

    assert mcp.exit_code == 0, mcp.output
    assert uc.exit_code == 0, uc.output
    loaded = AgentProject.load(project)
    assert [(tool.id, tool.source.kind) for tool in loaded.tools] == [
        ("web", "mcp"),
        ("lookup_ticket", "uc_function"),
    ]


@pytest.mark.parametrize(
    "command",
    [
        ["add", "sandbox", "--scope", "volume:main.data.files"],
        ["add", "mcp", "system.ai.web_search"],
        ["add", "uc-function", "main.tools.lookup_ticket"],
        ["add", "genie-one"],
        ["add", "genie-agent", "a" * 32],
    ],
)
def test_add_manifest_tool_works_for_any_framework(tmp_path: pathlib.Path, command: list[str]):
    # mcp / uc_function / sandbox are framework-neutral agent.toml entries; adding them must succeed
    # regardless of framework (every runtime adapter reads them from the manifest).
    project = _project(tmp_path, framework="openai")

    result = CliRunner().invoke(
        tools,
        [*command, "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code == 0, result.output
    assert AgentProject.load(project).tools, "expected the tool to be written to the manifest"


@pytest.mark.parametrize(
    ("framework", "template"),
    [
        ("langgraph", "custom-agent-langgraph"),
        ("openai", "custom-agent-openai"),
    ],
)
@pytest.mark.parametrize(
    "command",
    [
        ["add", "sandbox", "--scope", "volume:main.data.files"],
        ["add", "mcp", "system.ai.web_search"],
        ["add", "uc-function", "main.tools.lookup_ticket"],
        ["add", "genie-one"],
        ["add", "genie-agent", "a" * 32],
    ],
)
def test_add_managed_tool_rejects_custom_server_template_without_manifest_change(
    tmp_path: pathlib.Path,
    framework: str,
    template: str,
    command: list[str],
):
    project = _project(tmp_path, framework, template=template)
    manifest = project / "agent.toml"
    before = manifest.read_text(encoding="utf-8")

    result = CliRunner().invoke(
        tools,
        [*command, "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code != 0
    output = " ".join(result.output.split())
    assert "require an Agent Bricks server template" in output
    assert "agentbricks init --server agentbricks" in output
    assert "agent/agent.py" in output
    assert manifest.read_text(encoding="utf-8") == before


def test_add_python_is_not_a_cli_command_and_does_not_mutate_project(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    manifest = project / "agent.toml"
    before = manifest.read_text(encoding="utf-8")

    result = CliRunner().invoke(
        tools,
        ["add", "python", "lookup-ticket", "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code != 0
    # The facelift renders unknown commands in the diagnostic grammar (with a did-you-mean hint).
    assert "unknown command `python`" in result.output
    assert manifest.read_text(encoding="utf-8") == before
    assert list((project / "agent" / "tools").iterdir()) == []


def test_add_is_idempotent_and_json_reports_changed_files(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    args = ["add", "mcp", "system.ai.web_search", "--source", str(project)]
    runner = CliRunner()

    first = runner.invoke(tools, args, obj=_Ctx(output="json"))
    second = runner.invoke(tools, args, obj=_Ctx(output="json"))

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    first_payload = json.loads(first.output)
    second_payload = json.loads(second.output)
    assert first_payload["changed"] is True
    assert first_payload["changed_files"] == [str(project / "agent.toml")]
    assert second_payload["changed"] is False
    assert second_payload["changed_files"] == []
    assert len(AgentProject.load(project).tools) == 1


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("name", [None, "_Sales"])
@pytest.mark.parametrize(
    ("command", "kind", "source_value"),
    [
        (["genie-one"], "genie_one", "genie_one"),
        (["genie-agent", "0" * 32], "genie_agent", "0" * 32),
    ],
)
def test_genie_add_remove_is_manifest_only_and_idempotent(
    tmp_path, framework, name, command, kind, source_value
):
    project = _project(tmp_path, framework)
    manifest = project / "agent.toml"
    original_mcps = (project / "agent" / "mcps.py").read_bytes()
    runner = CliRunner()
    args = ["add", *command, "--source", str(project)]
    if name is not None:
        args.extend(["--name", name])
    tool_id = name or kind
    record = {"id": tool_id, "kind": kind, "source": source_value, "auth": "user"}
    first = runner.invoke(tools, args, obj=_Ctx(output="json"))
    assert first.exit_code == 0, first.output
    assert json.loads(first.output) == {
        "schema_version": 1,
        "changed": True,
        "changed_files": [str(manifest)],
        "manifest": str(manifest),
        "tool": record,
    }
    before = manifest.read_bytes()
    second = runner.invoke(tools, args, obj=_Ctx(output="json"))
    assert second.exit_code == 0, second.output
    assert json.loads(second.output)["changed_files"] == []
    assert json.loads(second.output)["changed"] is False
    assert manifest.read_bytes() == before
    loaded = AgentProject.load(project).tools
    assert [(tool.id, tool.source.kind) for tool in loaded] == [(tool_id, kind)]
    assert (project / "agent" / "mcps.py").read_bytes() == original_mcps
    assert list((project / "agent" / "tools").iterdir()) == []
    removed = runner.invoke(tools, ["remove", tool_id, "--source", str(project)], obj=_Ctx())
    assert removed.exit_code == 0, removed.output
    assert AgentProject.load(project).tools == []


@pytest.mark.parametrize(
    ("command", "kind"),
    [(["genie-one"], "genie_one"), (["genie-agent", "0" * 32], "genie_agent")],
)
@pytest.mark.parametrize("auth", ["user", "app"])
def test_genie_add_writes_explicit_auth(tmp_path, command, kind, auth):
    project = _project(tmp_path)
    result = CliRunner().invoke(
        tools,
        ["add", *command, "--auth", auth, "--source", str(project)],
        obj=_Ctx(output="json"),
    )
    assert result.exit_code == 0, result.output
    spec = AgentProject.load(project).tools[0]
    assert spec.source.kind == kind
    assert spec.auth == auth


@pytest.mark.parametrize(
    "command",
    [
        *[["genie-agent", value] for value in ["", "A" * 32, "a" * 31, "g" * 32]],
        ["genie-agent"],
        ["genie-one", "a" * 32],
        *[
            [kind, *(["a" * 32] if kind == "genie-agent" else []), "--name", name]
            for kind in ["genie-one", "genie-agent"]
            for name in ["1sales", "sales-agent", "a" * 49]
        ],
    ],
)
def test_genie_cli_rejects_invalid_args_without_writing(tmp_path, command):
    project = _project(tmp_path)
    manifest = project / "agent.toml"
    before = manifest.read_bytes()
    result = CliRunner().invoke(tools, ["add", *command, "--source", str(project)], obj=_Ctx())
    assert result.exit_code != 0
    assert manifest.read_bytes() == before


@pytest.mark.parametrize("replacement", [["genie-one"], ["genie-agent", "b" * 32]])
def test_genie_cli_conflicts_without_writing(tmp_path, replacement):
    project = _project(tmp_path)
    runner = CliRunner()
    first = runner.invoke(
        tools,
        ["add", "genie-agent", "a" * 32, "--name", "sales", "--source", str(project)],
        obj=_Ctx(),
    )
    assert first.exit_code == 0, first.output
    before = (project / "agent.toml").read_bytes()
    result = runner.invoke(
        tools, ["add", *replacement, "--name", "sales", "--source", str(project)], obj=_Ctx()
    )
    assert result.exit_code != 0
    assert "already exists" in result.output
    assert (project / "agent.toml").read_bytes() == before


def test_genie_commands_are_in_add_help():
    result = CliRunner().invoke(tools, ["add", "--help"])
    assert result.exit_code == 0, result.output
    assert "genie-one" in result.output
    assert "genie-agent" in result.output


@pytest.mark.parametrize("command", ["genie-one", "genie-agent"])
def test_genie_command_help_has_examples(command):
    result = CliRunner().invoke(tools, ["add", command, "--help"])
    assert result.exit_code == 0, result.output
    assert "EXAMPLES" in result.output
    assert f"agentbricks tools add {command}" in result.output


def test_add_missing_mcp_leaves_project_unchanged(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    before = {path: path.read_bytes() for path in project.rglob("*") if path.is_file()}

    result = CliRunner().invoke(
        tools,
        ["add", "mcp", "system.ai.missing_service", "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code == 1, result.output
    assert "NOT_FOUND" in result.output
    assert "system.ai.missing_service" in result.output
    assert "agentbricks tools list --kind mcp" in result.output
    assert {path: path.read_bytes() for path in project.rglob("*") if path.is_file()} == before


@pytest.mark.parametrize("error_code", ["PERMISSION_DENIED", "UNAVAILABLE", "UNAUTHENTICATED"])
def test_add_mcp_lookup_error_preserves_existing_manifest(tmp_path: pathlib.Path, error_code):
    project = _project(tmp_path)
    manifest = AgentProject.load(project)
    manifest.add_tool(ToolSpec.uc_function("existing", function="main.tools.existing"))
    manifest.write()
    before = manifest.path.read_bytes()
    client = _Client(error=AgentCliError("Lookup failed.", error_code=error_code))

    result = CliRunner().invoke(
        tools,
        ["add", "mcp", "system.ai.web_search", "--source", str(project)],
        obj=_Ctx(client=client),
    )

    assert result.exit_code == 1, result.output
    assert error_code in result.output
    assert "Lookup failed" in result.output
    assert manifest.path.read_bytes() == before


def test_add_mcp_looks_up_exact_service_in_custom_schema(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    client = _Client(service="main.tools.ticket_search")

    result = CliRunner().invoke(
        tools,
        ["add", "mcp", "main.tools.ticket_search", "--name", "tickets", "--source", str(project)],
        obj=_Ctx(client=client),
    )

    assert result.exit_code == 0, result.output
    assert client.calls == ["main.tools.ticket_search"]
    assert AgentProject.load(project).tools == [
        ToolSpec.mcp("tickets", service="main.tools.ticket_search", auth="user")
    ]


@pytest.mark.parametrize("service", ["web_search", "system.ai", "system..web_search"])
def test_add_malformed_mcp_rejects_before_lookup(tmp_path: pathlib.Path, service):
    project = _project(tmp_path)
    client = _Client()
    before = (project / "agent.toml").read_bytes()

    result = CliRunner().invoke(
        tools, ["add", "mcp", service, "--source", str(project)], obj=_Ctx(client=client)
    )

    assert result.exit_code == 1, result.output
    assert client.calls == []
    assert (project / "agent.toml").read_bytes() == before


def test_remove_tool_updates_only_the_manifest(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    runner = CliRunner()
    manifest = AgentProject.load(project)
    manifest.add_tool(ToolSpec.mcp("broken", service="system.ai.missing_service"))
    manifest.write()

    result = runner.invoke(
        tools,
        ["remove", "broken", "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code == 0, result.output
    assert "Removed broken" in result.output
    assert AgentProject.load(project).tools == []
    assert (project / "agent" / "mcps.py").read_text(encoding="utf-8") == "ORIGINAL = True\n"


def test_remove_mcp_accepts_the_service_from_the_add_command(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    runner = CliRunner()
    added = runner.invoke(
        tools,
        [
            "add",
            "mcp",
            "system.ai.web_search",
            "--name",
            "web",
            "--source",
            str(project),
        ],
        obj=_Ctx(),
    )
    assert added.exit_code == 0, added.output

    result = runner.invoke(
        tools,
        ["remove", "mcp", "system.ai.web_search", "--source", str(project)],
        obj=_Ctx(),
    )

    assert result.exit_code == 0, result.output
    assert "Removed web" in result.output
    assert AgentProject.load(project).tools == []


def test_remove_tool_is_idempotent_and_reports_json_changes(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    runner = CliRunner()
    added = runner.invoke(
        tools,
        ["add", "mcp", "system.ai.web_search", "--source", str(project)],
        obj=_Ctx(),
    )
    assert added.exit_code == 0, added.output
    args = ["remove", "web_search", "--source", str(project)]

    first = runner.invoke(tools, args, obj=_Ctx(output="json"))
    second = runner.invoke(tools, args, obj=_Ctx(output="json"))

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    assert json.loads(first.output) == {
        "schema_version": 1,
        "changed": True,
        "changed_files": [str(project / "agent.toml")],
        "tool_id": "web_search",
    }
    assert json.loads(second.output) == {
        "schema_version": 1,
        "changed": False,
        "changed_files": [],
        "tool_id": "web_search",
    }


def test_configured_tools_are_inspected_in_manifest(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    runner = CliRunner()
    added = runner.invoke(
        tools,
        ["add", "mcp", "system.ai.web_search", "--source", str(project)],
        obj=_Ctx(),
    )
    assert added.exit_code == 0, added.output

    bindings = AgentProject.load(project).tools
    assert [(tool.id, tool.source.kind, tool.source.service) for tool in bindings] == [
        ("web_search", "mcp", "system.ai.web_search")
    ]


@pytest.mark.parametrize(
    "args",
    [
        ["mcp", "system.ai.web_search"],
        ["sandbox", "--scope", "volume:catalog.schema.volume"],
        ["uc-function", "catalog.schema.function"],
    ],
)
@pytest.mark.parametrize("output", ["text", "json"])
def test_add_points_to_resolved_manifest_on_change_and_noop(tmp_path, args, output):
    project = _project(tmp_path)
    command = ["add", *args, "--source", str(project)]
    for changed in (True, False):
        result = CliRunner().invoke(tools, command, obj=_Ctx(output=output))
        assert result.exit_code == 0, result.output
        if output == "json":
            payload = json.loads(result.stdout)
            assert payload["manifest"] == str(project / "agent.toml")
            assert payload["changed"] is changed
            assert result.stderr == ""
        else:
            assert f"Review {project / 'agent.toml'}" in result.stdout
            assert "configured managed tools and MCP bindings" in result.stdout
            if not changed:
                assert "already configured" in result.stdout


@pytest.mark.parametrize("path", [[], ["sandbox"], ["mcp"], ["uc-function"]])
def test_add_help_explains_manifest_review(path):
    result = CliRunner().invoke(tools, ["add", *path, "--help"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.stdout.split())
    assert "Review" in text
    assert "agent.toml" in text


def _invoke(project: pathlib.Path, *args: str):
    return CliRunner().invoke(tools, [*args, "--source", str(project)], obj=_Ctx())


@pytest.mark.parametrize(
    "remove_args", [["web_search"], ["mcp", "system.ai.web_search"]], ids=["by-id", "by-service"]
)
def test_remove_last_tool_then_add_writes_tools_table(tmp_path: pathlib.Path, remove_args):
    project = _project(tmp_path)
    manifest = project / "agent.toml"
    assert _invoke(project, "add", "mcp", "system.ai.web_search").exit_code == 0

    removed = _invoke(project, "remove", *remove_args)
    assert removed.exit_code == 0, removed.output
    assert "tools =" not in manifest.read_text()
    assert AgentProject.load(project).tools == []

    added = _invoke(project, "add", "mcp", "system.ai.web_search", "--auth", "app")
    assert added.exit_code == 0, added.output
    assert "[[tools]]" in manifest.read_text()
    assert AgentProject.load(project).tools == [
        ToolSpec.mcp("web_search", service="system.ai.web_search", auth="app")
    ]


@pytest.mark.parametrize(
    "existing",
    [
        "tools = []\n",
        'tools = [{id = "lookup", auth = "user", '
        'source = {kind = "uc_function", function = "main.tools.lookup"}}]\n',
    ],
    ids=["empty", "inline"],
)
def test_add_into_hand_written_inline_tools_array(tmp_path: pathlib.Path, existing):
    project = _project(tmp_path)
    manifest = project / "agent.toml"
    manifest.write_text(existing + manifest.read_text(), encoding="utf-8")
    before = AgentProject.load(project).tools

    added = _invoke(project, "add", "mcp", "system.ai.web_search")

    assert added.exit_code == 0, added.output
    assert AgentProject.load(project).tools == [
        *before,
        ToolSpec.mcp("web_search", service="system.ai.web_search", auth="user"),
    ]
    text = manifest.read_text()
    if existing.startswith("tools = [{"):
        assert (
            '{id = "web_search", auth = "user", source = {kind = "mcp", '
            'service = "system.ai.web_search"}}' in text
        )
    assert _invoke(project, "add", "mcp", "system.ai.web_search").exit_code == 0


def test_add_conflict_names_differing_auth_and_remove_command(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    assert _invoke(project, "add", "mcp", "system.ai.web_search", "--auth", "user").exit_code == 0
    before = (project / "agent.toml").read_bytes()

    result = _invoke(project, "add", "mcp", "system.ai.web_search", "--auth", "app")

    assert result.exit_code == 1, result.output
    text = " ".join(result.output.split())
    assert "different auth (existing: user; requested: app)" in text
    assert "system.ai.web_search" not in text
    assert "agentbricks tools remove web_search" in text
    assert (project / "agent.toml").read_bytes() == before


def test_add_conflict_names_each_differing_field(tmp_path: pathlib.Path):
    project = _project(tmp_path)
    added = _invoke(project, "add", "uc-function", "main.tools.lookup", "--name", "web")
    assert added.exit_code == 0, added.output

    result = _invoke(
        project, "add", "mcp", "system.ai.web_search", "--name", "web", "--auth", "app"
    )

    assert result.exit_code == 1, result.output
    text = " ".join(result.output.split())
    assert (
        "different kind, service, function, auth (existing: uc_function, none, "
        "main.tools.lookup, user; requested: mcp, system.ai.web_search, none, app)"
    ) in text
    assert "agentbricks tools remove web" in text


def test_write_refuses_invalid_toml_and_keeps_old_file(tmp_path: pathlib.Path, monkeypatch):
    project = _project(tmp_path)
    manifest = AgentProject.load(project)
    before = manifest.path.read_bytes()
    manifest.add_tool(ToolSpec.mcp("web_search", service="system.ai.web_search"))
    monkeypatch.setattr(
        "databricks_agentbricks.projects.agent_project.tomlkit.dumps", lambda _: "tools = [x\n"
    )

    with pytest.raises(AgentCliError, match="invalid agent manifest"):
        manifest.write()
    assert manifest.path.read_bytes() == before


@pytest.mark.parametrize(
    ("arguments", "label", "error_code"),
    [
        (
            ["uc-function", "main.no_such_schema.no_such_fn"],
            "Unity Catalog function 'main.no_such_schema.no_such_fn'",
            "SCHEMA_DOES_NOT_EXIST",
        ),
        (
            ["uc-function", "main.tools.no_such_fn"],
            "Unity Catalog function 'main.tools.no_such_fn'",
            "RESOURCE_DOES_NOT_EXIST",
        ),
        (["genie-agent", "f" * 32], f"Genie space '{'f' * 32}'", "NOT_FOUND"),
    ],
)
def test_add_rejects_missing_uc_function_or_genie_space(tmp_path, arguments, label, error_code):
    project = _project(tmp_path)
    manifest = project / "agent.toml"
    before = manifest.read_text(encoding="utf-8")
    client = _Client(lookup_error=AgentCliError("It does not exist.", error_code=error_code))

    result = CliRunner().invoke(
        tools, ["add", *arguments, "--source", str(project)], obj=_Ctx(client=client)
    )

    output = " ".join(result.output.split())
    assert result.exit_code == 1, result.output
    assert error_code in output
    assert f"Could not find {label}: It does not exist." in output
    assert client.calls == [arguments[1]]
    assert manifest.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("arguments", "label"),
    [
        (["uc-function", "main.tools.lookup"], "Unity Catalog function 'main.tools.lookup'"),
        (["genie-agent", "a" * 32], f"Genie space '{'a' * 32}'"),
    ],
)
def test_add_warns_and_keeps_binding_when_lookup_is_inconclusive(tmp_path, arguments, label):
    # The tool may run with app auth, which can reach a resource the caller cannot read.
    project = _project(tmp_path)
    client = _Client(
        lookup_error=AgentCliError("Caller lacks access.", error_code="PERMISSION_DENIED")
    )

    result = CliRunner().invoke(
        tools,
        ["add", *arguments, "--auth", "app", "--source", str(project)],
        obj=_Ctx(client=client),
    )

    output = " ".join(result.output.split())
    assert result.exit_code == 0, result.output
    assert f"Could not validate {label}: Caller lacks access. Adding it anyway" in output
    assert "app identity" in output
    assert len(AgentProject.load(project).tools) == 1


def test_readding_configured_uc_function_skips_lookup(tmp_path):
    project = _project(tmp_path)
    assert _invoke(project, "add", "uc-function", "main.tools.lookup").exit_code == 0
    client = _Client(lookup_error=AgentCliError("It does not exist.", error_code="NOT_FOUND"))

    result = CliRunner().invoke(
        tools,
        ["add", "uc-function", "main.tools.lookup", "--source", str(project)],
        obj=_Ctx(client=client),
    )

    assert result.exit_code == 0, result.output
    assert client.calls == []
