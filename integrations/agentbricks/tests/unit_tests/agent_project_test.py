"""Unit tests for the canonical ``agent.toml`` project model."""

from __future__ import annotations

import json
import pathlib
from typing import Any, cast

import pytest
import tomli

from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.projects.agent_project import (
    AgentProject,
    Scope,
    ToolEnvironment,
    ToolPolicy,
    ToolSource,
    ToolSpec,
    default_store_name,
    manifest_problems,
)
from databricks_agentbricks.projects.types import CUSTOM_FRAMEWORK, AgentFramework, AgentServer
from databricks_agentkit.runtime import tool_manifest
from databricks_agentkit.runtime.tool_manifest import ToolManifestError, load_tools

# The scoped sandbox path is retained behind a disabled gate; these tests cover it with the gate on.
pytestmark = pytest.mark.usefixtures("sandbox_downscope_enabled")


@pytest.mark.parametrize("kind", ["mcp", "sandbox", "uc_function", "genie_one", "genie_agent"])
@pytest.mark.parametrize("auth", [None, "app", "user"])
def test_auth_round_trip_through_both_manifest_parsers(tmp_path, monkeypatch, kind, auth):
    _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    if kind == "sandbox":
        spec = ToolSpec.sandbox("tool", scopes=[Scope.volume("main.data.files")], auth=auth)
    elif kind == "mcp":
        spec = ToolSpec.mcp("tool", service="system.ai.web_search", auth=auth)
    elif kind == "genie_one":
        spec = ToolSpec.genie_one("tool", auth=auth)
    elif kind == "genie_agent":
        spec = ToolSpec.genie_agent("tool", space_id="0" * 32, auth=auth)
    else:
        spec = ToolSpec.uc_function("tool", function="main.tools.lookup", auth=auth)
    project.add_tool(spec)
    project.write()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    assert AgentProject.load(tmp_path).tools[0].auth == auth
    assert load_tools(expected_framework="langgraph")[0].auth == auth
    serialized = tomli.loads(project.path.read_text())["tools"][0]
    assert serialized.get("auth") == auth
    assert "# keep me" in project.path.read_text()


@pytest.mark.parametrize("auth", ['"invalid"', '""', "true", "1", "[]"])
def test_both_manifest_parsers_reject_invalid_auth(tmp_path, monkeypatch, auth):
    path = _write_manifest(tmp_path)
    with path.open("a") as output:
        output.write(
            f'\n[[tools]]\nid = "tool"\nauth = {auth}\n'
            'source = {kind = "mcp", service = "system.ai.web_search"}\n'
        )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    with pytest.raises(AgentCliError, match="auth"):
        AgentProject.load(tmp_path)
    with pytest.raises(RuntimeError, match="auth"):
        load_tools(expected_framework="langgraph")


@pytest.mark.parametrize("kind", ["genie_one", "genie_agent"])
def test_genie_specs_reject_invalid_auth(kind):
    source = ToolSource(kind=kind, space_id="0" * 32 if kind == "genie_agent" else None)
    with pytest.raises(AgentCliError, match="auth"):
        ToolSpec("tool", source, auth=cast(Any, "invalid"))


def test_user_uc_function_requires_request_auth(tmp_path, monkeypatch):
    from databricks_agentkit.runtime.auth import InvocationAuthPolicy

    path = _write_manifest(tmp_path)
    with path.open("a") as output:
        output.write(
            '\n[[tools]]\nid = "lookup"\nauth = "user"\n'
            'source = {kind = "uc_function", function = "main.tools.lookup"}\n'
        )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    policy = InvocationAuthPolicy.from_manifest()
    assert policy.user_tools == ("lookup",)
    assert policy.requires_user is True


def _write_manifest(root: pathlib.Path, body: str | None = None) -> pathlib.Path:
    path = root / "agent.toml"
    path.write_text(
        body
        or 'schema_version = 1\n# keep me\n\n[agent]\nframework = "langgraph"\nserver = "agentbricks"\n',
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("reader", ["project", "runtime"])
@pytest.mark.parametrize(
    ("resource", "message"),
    [
        ("table:main.data.rows", "Table sandbox scopes are not supported"),
        ("workspace:/Workspace/Shared", "Workspace sandbox scopes are not supported"),
    ],
)
def test_manifest_rejects_unsupported_downscope_without_writes(
    tmp_path, monkeypatch, framework, reader, resource, message
):
    manifest = _write_manifest(
        tmp_path,
        f"""schema_version = 1

[agent]
framework = "{framework}"
server = "agentbricks"

[[tools]]
id = "sandbox"
source = {{ kind = "sandbox", service = "system.ai.sandbox" }}
policy = {{ downscope = [{{ resource = "{resource}", permission = "read_only" }}] }}
""",
    )
    before = manifest.read_bytes()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    error_type = AgentCliError if reader == "project" else RuntimeError

    with pytest.raises(error_type, match=message):
        if reader == "project":
            AgentProject.load(tmp_path)
        else:
            load_tools(expected_framework=framework)

    assert manifest.read_bytes() == before


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("reader", ["project", "runtime"])
@pytest.mark.parametrize("kind", ["sandbox", "mcp"])
def test_manifest_downscope_fails_with_removal_action_when_disabled(
    tmp_path, monkeypatch, framework, reader, kind
):
    monkeypatch.setattr(tool_manifest, "SANDBOX_DOWNSCOPE_ENABLED", False)
    service = "system.ai.sandbox" if kind == "sandbox" else "system.ai.web_search"
    manifest = _write_manifest(
        tmp_path,
        f"""schema_version = 1

[agent]
framework = "{framework}"
server = "agentbricks"

[[tools]]
id = "files"
source = {{ kind = "{kind}", service = "{service}" }}
policy = {{ downscope = [{{ resource = "volume:main.data.files", permission = "read_only" }}] }}
""",
    )
    before = manifest.read_bytes()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    error_type = AgentCliError if reader == "project" else ToolManifestError

    with pytest.raises(error_type) as raised:
        if reader == "project":
            AgentProject.load(tmp_path)
        else:
            load_tools(expected_framework=framework)

    message = str(raised.value)
    assert (
        "Tool 'files' declares policy.downscope, which system.ai.sandbox does not support"
        in message
    )
    assert (
        "Remove policy.downscope from the [[tools]] entry with id = 'files' in agent.toml."
        in message
    )
    assert manifest.read_bytes() == before


def test_scope_is_rejected_when_downscope_is_disabled(monkeypatch):
    monkeypatch.setattr(tool_manifest, "SANDBOX_DOWNSCOPE_ENABLED", False)
    with pytest.raises(AgentCliError, match="Sandbox scopes are not supported"):
        Scope.volume("main.data.files")


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("token_included", [True, False])
def test_unscoped_sandbox_round_trips_and_sends_empty_downscope(
    tmp_path, monkeypatch, framework, token_included
):
    monkeypatch.setattr(tool_manifest, "SANDBOX_DOWNSCOPE_ENABLED", False)
    project = AgentProject.create(tmp_path, framework=framework, server="agentbricks")
    project.add_tool(ToolSpec.sandbox("sandbox", databricks_access_token_included=token_included))
    manifest = project.write()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    assert "downscope" not in manifest.read_text()
    loaded = AgentProject.load(tmp_path).tools[0]
    assert loaded.policy == ToolPolicy(databricks_access_token_included=token_included)
    record = load_tools(expected_framework=framework)[0]
    assert tool_manifest.sandbox_meta(record) == {
        "downscope": {},
        "databricks_access_token_included": token_included,
    }


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize(
    "image_uri", ["main.images.sandbox:v1", "main.images.sandbox@sha256:" + "a" * 64]
)
def test_sandbox_image_round_trips_and_sends_environment_spec(
    tmp_path, monkeypatch, framework, image_uri
):
    monkeypatch.setattr(tool_manifest, "SANDBOX_DOWNSCOPE_ENABLED", False)
    project = AgentProject.create(tmp_path, framework=framework, server="agentbricks")
    project.add_tool(ToolSpec.sandbox("sandbox", image_uri=image_uri))
    manifest = project.write()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    assert tomli.loads(manifest.read_text())["tools"][0]["environment"] == {"image_uri": image_uri}
    loaded = AgentProject.load(tmp_path).tools[0]
    assert loaded == ToolSpec.sandbox("sandbox", image_uri=image_uri)
    assert loaded.environment == ToolEnvironment(image_uri)
    record = load_tools(expected_framework=framework)[0]
    assert record.image_uri == image_uri
    assert tool_manifest.sandbox_meta(record) == {
        "downscope": {},
        "databricks_access_token_included": True,
        "com.databricks/environment_spec": {"image_uri": image_uri},
    }


@pytest.mark.parametrize(
    ("environment", "message"),
    [
        ('"main.images.sandbox:v1"', "environment must be a table"),
        ("{}", "must declare image_uri"),
        (
            '{ image_uri = "main.images.sandbox:v1", python_dependencies = [] }',
            "python_dependencies",
        ),
        ('{ image_uri = "" }', "non-empty string"),
        ("{ image_uri = 1 }", "non-empty string"),
        ('{ image_uri = " main.images.sandbox:v1" }', "whitespace"),
        ('{ image_uri = "main.images.sandbox:v1\\n" }', "whitespace"),
    ],
)
def test_both_manifest_parsers_reject_invalid_sandbox_environment(
    tmp_path, monkeypatch, environment, message
):
    _write_manifest(
        tmp_path,
        f"""schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "sandbox"
source = {{ kind = "sandbox", service = "system.ai.sandbox" }}
environment = {environment}
""",
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    with pytest.raises(AgentCliError, match=message):
        AgentProject.load(tmp_path)
    with pytest.raises(ToolManifestError, match=message):
        load_tools(expected_framework="langgraph")


def test_both_manifest_parsers_reject_environment_on_non_sandbox_tool(tmp_path, monkeypatch):
    _write_manifest(
        tmp_path,
        """schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "search"
source = { kind = "mcp", service = "system.ai.web_search" }
environment = { image_uri = "main.images.sandbox:v1" }
""",
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    with pytest.raises(AgentCliError, match="Only sandbox bindings accept environment"):
        AgentProject.load(tmp_path)
    with pytest.raises(ToolManifestError, match="Only sandbox bindings accept environment"):
        load_tools(expected_framework="langgraph")
    with pytest.raises(AgentCliError, match="Only sandbox bindings accept environment"):
        ToolSpec(
            id="search",
            source=ToolSource(kind="mcp", service="system.ai.web_search"),
            environment=ToolEnvironment("main.images.sandbox:v1"),
        )


def test_add_sandbox_with_different_image_is_not_idempotent(tmp_path: pathlib.Path):
    project = AgentProject.create(tmp_path, framework="langgraph", server="agentbricks")
    assert project.add_tool(ToolSpec.sandbox("sandbox", image_uri="main.images.sandbox:v1"))
    assert not project.add_tool(ToolSpec.sandbox("sandbox", image_uri="main.images.sandbox:v1"))

    with pytest.raises(AgentCliError, match="already exists with a different configuration"):
        project.add_tool(ToolSpec.sandbox("sandbox", image_uri="main.images.sandbox:v2"))


def test_scope_rejects_unsupported_table_resource():
    with pytest.raises(AgentCliError, match="Table sandbox scopes are not supported"):
        Scope(kind="table", value="main.data.rows")


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
@pytest.mark.parametrize("permission", ["read_only", "read_write"])
def test_table_scopes_round_trip_when_gate_is_enabled(tmp_path, monkeypatch, framework, permission):
    monkeypatch.setattr(tool_manifest, "SANDBOX_TABLE_SCOPES_ENABLED", True)
    project = AgentProject.create(tmp_path, framework=framework, server="agentbricks")
    project.add_tool(
        ToolSpec.sandbox(
            "sandbox",
            scopes=[
                Scope.parse("table:main.data.rows", permission),
                Scope.volume("main.data.files"),
            ],
        )
    )
    manifest = project.write()
    before = manifest.read_bytes()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    assert (
        AgentProject.load(tmp_path).tools[0].policy.downscope[0].resource == "table:main.data.rows"
    )
    record = load_tools(expected_framework=framework)[0]
    assert tool_manifest.sandbox_meta(record) == {
        "downscope": {
            "tables": [{"name": "main.data.rows", "permission": permission}],
            "volumes": [{"name": "main.data.files", "permission": "read_only"}],
        },
        "databricks_access_token_included": True,
    }

    monkeypatch.setattr(tool_manifest, "SANDBOX_TABLE_SCOPES_ENABLED", False)
    with pytest.raises(AgentCliError, match="Table sandbox scopes are not supported"):
        AgentProject.load(tmp_path)
    with pytest.raises(ToolManifestError, match="Table sandbox scopes are not supported"):
        load_tools(expected_framework=framework)
    assert manifest.read_bytes() == before


def test_scope_rejects_unsupported_workspace_resource():
    with pytest.raises(AgentCliError, match="Workspace sandbox scopes are not supported"):
        Scope(kind="workspace", value="/Workspace/Shared")


@pytest.mark.parametrize(
    "value", ["/Workspace/Shared/report:2026", "workspace:/Workspace/Shared/report:2026"]
)
def test_scope_parse_rejects_workspace_paths_containing_colons(value):
    with pytest.raises(AgentCliError, match="Workspace sandbox scopes are not supported"):
        Scope.parse(value)


def test_user_auth_defaults_match_across_cli_and_runtime(tmp_path, monkeypatch):
    _write_manifest(tmp_path)
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    project = AgentProject.load(tmp_path)
    runtime_config = tool_manifest.load_user_auth()

    assert project.user_auth.required is False
    assert project.user_auth.additional_api_scopes == ()
    assert runtime_config.required is False
    assert runtime_config.additional_api_scopes == ()


def test_user_auth_scopes_deduplicate_and_preserve_comments(tmp_path, monkeypatch):
    manifest = _write_manifest(
        tmp_path,
        """schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

# keep auth comment
[auth.user]
required = true
additional_api_scopes = ["sql", "ai-gateway", "sql"]
""",
    )
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))

    project = AgentProject.load(tmp_path)
    runtime_config = tool_manifest.load_user_auth()
    project.write()

    assert project.user_auth.required is True
    assert project.user_auth.additional_api_scopes == ("sql", "ai-gateway")
    assert runtime_config == project.user_auth
    assert "# keep auth comment" in manifest.read_text(encoding="utf-8")
    assert AgentProject.load(tmp_path).user_auth == project.user_auth


@pytest.mark.parametrize("reader", ["project", "runtime"])
@pytest.mark.parametrize(
    ("auth_body", "message"),
    [
        ('auth = "user"', "auth must be a table"),
        ('[auth]\nuser = "required"', "auth.user must be a table"),
        ("[auth.user]\nunknown = true", "unsupported fields"),
        ('[auth.user]\nrequired = "true"', "required must be a boolean"),
        ('[auth.user]\nrequired = true\nadditional_api_scopes = "sql"', "must be an array"),
        ("[auth.user]\nrequired = true\nadditional_api_scopes = [1]", "must contain strings"),
        ('[auth.user]\nrequired = true\nadditional_api_scopes = [""]', "non-empty"),
        ('[auth.user]\nrequired = true\nadditional_api_scopes = [" sql"]', "whitespace"),
        (
            '[auth.user]\nrequired = true\nadditional_api_scopes = ["sql\\u0001"]',
            "control characters",
        ),
        (
            '[auth.user]\nrequired = false\nadditional_api_scopes = ["sql"]',
            "requires auth.user.required = true",
        ),
    ],
)
def test_user_auth_validation_matches_across_cli_and_runtime(
    tmp_path, monkeypatch, reader, auth_body, message
):
    prefix = "schema_version = 1\n"
    if auth_body == 'auth = "user"':
        prefix += auth_body + "\n\n"
        auth_body = ""
    manifest = _write_manifest(
        tmp_path,
        prefix
        + '\n[agent]\nframework = "langgraph"\nserver = "agentbricks"\n\n'
        + auth_body
        + "\n",
    )
    before = manifest.read_bytes()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    error_type = AgentCliError if reader == "project" else ToolManifestError

    with pytest.raises(error_type, match=message):
        if reader == "project":
            AgentProject.load(tmp_path)
        else:
            tool_manifest.load_user_auth()

    assert manifest.read_bytes() == before


def test_agent_project_round_trips_tool_specs_without_losing_comments(tmp_path: pathlib.Path):
    path = _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)

    changed = project.add_tool(
        ToolSpec.sandbox("sandbox", scopes=[Scope.volume("main.data.files")])
    )
    project.write()

    assert changed is True
    assert "# keep me" in path.read_text(encoding="utf-8")
    loaded = AgentProject.load(tmp_path)
    assert loaded.framework == "langgraph"
    assert loaded.server == "agentbricks"
    assert loaded.tools[0].source.kind == "sandbox"
    assert loaded.tools[0].policy.downscope == (
        Scope(kind="volume", value="main.data.files", permission="read_only"),
    )
    assert loaded.tools[0].policy.databricks_access_token_included is True
    assert (
        tomli.loads(path.read_text())["tools"][0]["policy"]["databricks_access_token_included"]
        is True
    )


def test_agent_project_defaults_sandbox_token_policy_to_false(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        """schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "sandbox"
source = { kind = "sandbox", service = "system.ai.sandbox" }
policy = { downscope = [{ resource = "volume:main.data.files" }] }
""",
    )

    tool = AgentProject.load(tmp_path).tools[0]

    assert tool.policy.databricks_access_token_included is False


@pytest.mark.parametrize("value", ['"true"', "1", "[]"])
def test_agent_project_rejects_non_boolean_sandbox_token_policy(tmp_path, value):
    _write_manifest(
        tmp_path,
        f"""schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "sandbox"
source = {{ kind = "sandbox", service = "system.ai.sandbox" }}
policy = {{ downscope = [{{ resource = "volume:main.data.files" }}], databricks_access_token_included = {value} }}
""",
    )

    with pytest.raises(AgentCliError, match="databricks_access_token_included"):
        AgentProject.load(tmp_path)


def test_add_same_tool_is_idempotent(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        'schema_version = 1\n\n[agent]\nframework = "openai"\nserver = "agentbricks"\n',
    )
    project = AgentProject.load(tmp_path)
    spec = ToolSpec.mcp("web", service="system.ai.web_search")

    assert project.add_tool(spec) is True
    assert project.add_tool(spec) is False


@pytest.mark.parametrize("framework", ["langgraph", "openai"])
def test_genie_bindings_round_trip_through_both_readers(tmp_path, monkeypatch, framework):
    manifest = _write_manifest(
        tmp_path,
        f'schema_version = 1\n# keep me\n[agent]\nframework = "{framework}"\nserver = "agentbricks"\n',
    )
    project = AgentProject.load(tmp_path)
    specs = [ToolSpec.genie_one(), ToolSpec.genie_agent("_Sales", space_id="0" * 32)]
    for spec in specs:
        assert project.add_tool(spec) is True
        assert project.add_tool(spec) is False
    project.write()

    assert "# keep me" in manifest.read_text()
    assert AgentProject.load(tmp_path).tools == specs
    document = tomli.loads(manifest.read_text())
    assert document["tools"] == [
        {"id": "genie_one", "source": {"kind": "genie_one"}},
        {"id": "_Sales", "source": {"kind": "genie_agent", "space_id": "0" * 32}},
    ]
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    records = load_tools(expected_framework=framework)
    assert [(record.id, record.kind, record.space_id) for record in records] == [
        ("genie_one", "genie_one", None),
        ("_Sales", "genie_agent", "0" * 32),
    ]


@pytest.mark.parametrize("kind", ["genie_one", "genie_agent"])
@pytest.mark.parametrize("tool_id", ["_", "_Sales42", "a" * 48])
def test_genie_binding_accepts_function_prefixes(kind, tool_id):
    spec = (
        ToolSpec.genie_one(tool_id)
        if kind == "genie_one"
        else ToolSpec.genie_agent(tool_id, space_id="0123456789abcdef" * 2)
    )
    assert spec.id == tool_id
    assert len(spec.id + "_query_result") < 64


@pytest.mark.parametrize("kind", ["genie_one", "genie_agent"])
@pytest.mark.parametrize(
    "tool_id", ["", "1sales", "sales-agent", "sales.agent", "a" * 49, "café", "sales\n"]
)
def test_genie_binding_rejects_invalid_function_prefixes(kind, tool_id):
    with pytest.raises(AgentCliError, match="tool id"):
        if kind == "genie_one":
            ToolSpec.genie_one(tool_id)
        else:
            ToolSpec.genie_agent(tool_id, space_id="a" * 32)


@pytest.mark.parametrize(
    "space_id",
    ["", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "a" * 32 + "\n", " " + "a" * 32, None, 123],
)
def test_genie_agent_rejects_invalid_space_ids(space_id):
    with pytest.raises(AgentCliError, match="space_id"):
        ToolSpec.genie_agent("sales", space_id=space_id)


@pytest.mark.parametrize("kind", ["genie_one", "genie_agent"])
@pytest.mark.parametrize("field", ["service", "function"])
def test_genie_specs_reject_unrelated_sources(kind, field):
    values = {"space_id": "a" * 32} if kind == "genie_agent" else {}
    values[field] = ""
    with pytest.raises(AgentCliError, match=field):
        ToolSpec("sales", ToolSource(kind=kind, **values))


@pytest.mark.parametrize("kind", ["genie_one", "genie_agent"])
def test_genie_specs_reject_downscope(kind):
    values = {"space_id": "a" * 32} if kind == "genie_agent" else {}
    with pytest.raises(AgentCliError, match="downscope"):
        ToolSpec("sales", ToolSource(kind=kind, **values), ToolPolicy((Scope.volume("c.s.v"),)))


@pytest.mark.parametrize("kind", ["genie_one", "mcp", "uc_function", "sandbox"])
def test_other_specs_reject_space_id(kind):
    with pytest.raises(AgentCliError, match="space_id"):
        ToolSpec("binding", ToolSource(kind=kind, space_id="a" * 32))


@pytest.mark.parametrize("reader", ["project", "runtime"])
@pytest.mark.parametrize(
    ("tool_id", "source", "policy", "message"),
    [
        ("sales", 'kind = "genie_agent"', "", "space_id"),
        *[
            ("sales", f'kind = "genie_agent", space_id = {json.dumps(value)}', "", "space_id")
            for value in ["", "a" * 31, "a" * 33, "A" * 32, "g" * 32, "a" * 32 + "\n", 123, False]
        ],
        *[
            ("sales", f'kind = "{kind}", space_id = "{"a" * 32}"', "", "space_id")
            for kind in ["genie_one", "mcp", "uc_function", "sandbox"]
        ],
        *[
            (tool_id, 'kind = "genie_one"', "", "tool id")
            for tool_id in ["1sales", "sales-agent", "sales.agent", "a" * 49, "café", "sales\n"]
        ],
        *[
            ("sales", source + f", {field} = {value}", "", field)
            for source in ['kind = "genie_one"', f'kind = "genie_agent", space_id = "{"a" * 32}"']
            for field, value in [
                ("service", '""'),
                ("function", "false"),
                ("url", '"https://example.com"'),
                ("entrypoint", '"agent.tools:f"'),
            ]
        ],
        *[
            ("sales", source, "policy = { downscope = [] }", "downscope")
            for source in ['kind = "genie_one"', f'kind = "genie_agent", space_id = "{"a" * 32}"']
        ],
        ("sales", 'kind = "mcp", service = "c.s.m", space_id = false', "", "space_id"),
    ],
)
def test_genie_manifest_validation_matches_runtime(
    tmp_path, monkeypatch, reader, tool_id, source, policy, message
):
    manifest = _write_manifest(tmp_path)
    manifest.write_text(
        manifest.read_text()
        + f"\n[[tools]]\nid = {json.dumps(tool_id)}\nsource = {{ {source} }}\n{policy}\n"
    )
    before = manifest.read_bytes()
    monkeypatch.setenv("AGENTBRICKS_PROJECT_ROOT", str(tmp_path))
    error_type = AgentCliError if reader == "project" else ToolManifestError
    with pytest.raises(error_type, match=message):
        if reader == "project":
            AgentProject.load(tmp_path)
        else:
            load_tools(expected_framework="langgraph")
    assert manifest.read_bytes() == before


def test_genie_agent_space_conflict_does_not_write(tmp_path):
    manifest = _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    project.add_tool(ToolSpec.genie_agent("sales", space_id="a" * 32))
    project.write()
    before = manifest.read_bytes()
    with pytest.raises(AgentCliError, match="already exists"):
        project.add_tool(ToolSpec.genie_agent("sales", space_id="b" * 32))
    assert manifest.read_bytes() == before


def test_add_conflicting_tool_id_fails_without_writing(tmp_path: pathlib.Path):
    path = _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    project.add_tool(ToolSpec.mcp("shared", service="system.ai.web_search"))
    project.write()
    before = path.read_text(encoding="utf-8")

    with pytest.raises(AgentCliError, match="already exists"):
        project.add_tool(ToolSpec.uc_function("shared", function="main.tools.lookup"))

    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("factory", "message"),
    [
        (lambda: ToolSpec.mcp("web", service="not-three-parts"), "MCP service"),
        (lambda: ToolSpec.uc_function("lookup", function="catalog.schema"), "UC function"),
        (
            lambda: ToolSpec.sandbox("sandbox", scopes=[Scope(kind="unknown", value="c.s.t")]),
            "scope kind",
        ),
    ],
)
def test_tool_spec_rejects_invalid_resources(factory, message: str):
    with pytest.raises(AgentCliError, match=message):
        factory()


_TWO_TOOLS = """schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "web"
source = {{ kind = "mcp", service = "system.ai.web_search" }}

[[tools]]
{second}
"""


@pytest.mark.parametrize(
    ("second_tool", "message"),
    [
        (
            'id = "lookup"\nauth = "admin"\nsource = { kind = "mcp", service = "main.tools.mcp" }',
            "Tool 'lookup': auth must be 'user' or 'app', got 'admin'.",
        ),
        (
            'id = "lookup"\nsource = { kind = "mcp" }',
            "Tool 'lookup': MCP tools require a service.",
        ),
        (
            'id = "lookup"\nsource = { service = "main.tools.mcp" }',
            "agent.toml must declare a source kind for tool 'lookup'.",
        ),
        (
            'id = "lookup"\nsource = { kind = "uc_function" }',
            "Tool 'lookup': UC function tools require a function name.",
        ),
        (
            'id = "lookup"\nsource = { kind = "sandbox", service = "main.tools.sandbox" }',
            "Tool 'lookup': sandbox tools must bind system.ai.sandbox, got 'main.tools.sandbox'.",
        ),
    ],
)
def test_load_names_the_tool_whose_entry_is_invalid(
    tmp_path: pathlib.Path, second_tool: str, message: str
):
    _write_manifest(tmp_path, _TWO_TOOLS.format(second=second_tool))

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message == message


def test_scope_lists_the_supported_permissions_when_rejecting_one():
    with pytest.raises(AgentCliError, match="Unsupported sandbox permission 'write'") as error:
        Scope.volume("main.default.files", permission="write")

    assert error.value.hint == "Supported permissions: read_only, read_write."


def test_load_rejects_unsupported_schema_before_mutation(tmp_path: pathlib.Path):
    path = _write_manifest(tmp_path, 'schema_version = 2\n\n[agent]\nframework = "openai"\n')
    before = path.read_text(encoding="utf-8")

    with pytest.raises(AgentCliError, match="schema"):
        AgentProject.load(tmp_path)

    assert path.read_text(encoding="utf-8") == before


def test_load_rejects_python_tool_entries_with_code_first_migration(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        """schema_version = 1

[agent]
framework = "langgraph"
server = "agentbricks"

[[tools]]
id = "lookup-ticket"
source = { kind = "python", entrypoint = "agent.tools.lookup_ticket:lookup_ticket" }
""",
    )

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message.startswith(
        "agent.toml: tools[0]: Python tools are code-first and cannot be declared in agent.toml."
    )
    assert "Remove this entry" in error.value.message
    assert "framework-native agent code" in error.value.message
    assert "remain active" not in error.value.message


def test_write_is_atomic_when_replace_fails(tmp_path: pathlib.Path, monkeypatch):
    path = _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    project.add_tool(ToolSpec.mcp("web", service="system.ai.web_search"))
    before = path.read_text(encoding="utf-8")

    def fail_replace(source, target):
        raise OSError("replace failed")

    monkeypatch.setattr("databricks_agentbricks.projects.agent_project.os.replace", fail_replace)
    with pytest.raises(AgentCliError, match="replace failed"):
        project.write()

    assert path.read_text(encoding="utf-8") == before


def test_bind_and_unbind_stores_round_trip(tmp_path: pathlib.Path):
    _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)

    assert project.bind_session_store("sessions") is True
    assert project.bind_memory_store("mem") is True
    assert project.bind_session_store("sessions") is False  # idempotent no-op
    project.write()

    reloaded = AgentProject.load(tmp_path)
    assert reloaded.session_store == "sessions"
    assert reloaded.memory_store == "mem"
    assert "# keep me" in (tmp_path / "agent.toml").read_text(encoding="utf-8")

    assert reloaded.unbind_session_store() is True
    assert reloaded.unbind_session_store() is False  # already gone
    reloaded.write()

    final = AgentProject.load(tmp_path)
    assert final.session_store is None
    assert final.memory_store == "mem"


def test_create_declares_given_store_names(tmp_path: pathlib.Path):
    AgentProject.create(
        tmp_path,
        framework="openai",
        server="agentbricks",
        memory_store="mem-x",
        session_store="sess-y",
    ).write()

    reloaded = AgentProject.load(tmp_path)
    assert reloaded.memory_store == "mem-x"
    assert reloaded.session_store == "sess-y"


def test_create_without_store_names_declares_none(tmp_path: pathlib.Path):
    # create() declares only the names it is given; init applies the dir-derived defaults.
    AgentProject.create(tmp_path, framework="openai", server="agentbricks").write()

    reloaded = AgentProject.load(tmp_path)
    assert reloaded.memory_store is None
    assert reloaded.session_store is None


@pytest.mark.parametrize("framework", list(AgentFramework))
@pytest.mark.parametrize("server", list(AgentServer))
def test_project_selections_round_trip_as_enums_and_serialize_as_values(
    tmp_path: pathlib.Path, framework: AgentFramework, server: AgentServer
):
    project = AgentProject.create(tmp_path, framework=framework, server=server)
    assert project.framework is framework
    assert project.server is server
    project.write()

    manifest = tomli.loads((tmp_path / "agent.toml").read_text())
    assert manifest["agent"] == {"framework": framework.value, "server": server.value}
    reloaded = AgentProject.load(tmp_path)
    assert reloaded.framework is framework
    assert reloaded.server is server


@pytest.mark.parametrize("selection", ["framework", "server"])
def test_load_and_create_share_unsupported_selection_validation(
    tmp_path: pathlib.Path, selection: str
):
    values = {"framework": "langgraph", "server": "agentbricks", selection: "unsupported"}
    with pytest.raises(AgentCliError) as created:
        AgentProject.create(tmp_path, **values)
    assert not (tmp_path / "agent.toml").exists()

    path = _write_manifest(
        tmp_path,
        "schema_version = 1\n\n[agent]\n"
        f'framework = "{values["framework"]}"\nserver = "{values["server"]}"\n',
    )
    before = path.read_text()
    with pytest.raises(AgentCliError) as loaded:
        AgentProject.load(tmp_path)

    assert created.value.message == f"Unsupported Agent Bricks {selection} 'unsupported'."
    assert loaded.value.message.startswith(
        f'agent.toml: agent.{selection}: "unsupported" is not valid'
    )
    assert path.read_text() == before


@pytest.mark.parametrize(
    ("selection", "raw", "expected"),
    [
        ("server", None, "agent.server: missing; use agentbricks or custom"),
        ("server", '""', 'agent.server: "" is not valid; use agentbricks or custom'),
        ("server", "42", "agent.server: 42 is not valid; use agentbricks or custom"),
        ("framework", '""', 'agent.framework: "" is not valid; use langgraph, openai, or custom'),
        ("framework", "42", "agent.framework: 42 is not valid; use langgraph, openai, or custom"),
    ],
)
def test_required_project_selections_name_agent_manifest(
    tmp_path: pathlib.Path, selection: str, raw: str | None, expected: str
):
    values = {"framework": '"langgraph"', "server": '"agentbricks"', selection: raw}
    _write_manifest(
        tmp_path,
        "schema_version = 1\n\n[agent]\n"
        + "".join(f"{key} = {value}\n" for key, value in values.items() if value is not None),
    )

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)
    assert error.value.message == f"agent.toml: {expected}"


def test_load_lists_every_manifest_problem_in_one_error(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        'schema_version = 2\n\n[agent]\nframework = "durable"\ndeployment_name = ""\n'
        '\n[[tools]]\nid = "lookup"\n',
    )

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message.splitlines() == [
        "agent.toml has 5 problems:",
        "  • schema_version: 2 is not supported; use 1",
        '  • agent.framework: "durable" is not valid; use langgraph, openai, or custom',
        "  • agent.server: missing; use agentbricks or custom",
        "  • agent.deployment_name: must be a non-empty string",
        "  • tools[0]: Each agent.toml tool must declare a source table.",
    ]


def test_manifest_problems_name_allowed_values_from_the_enums():
    problems = {
        problem.field: problem.message
        for problem in manifest_problems({"agent": {"framework": "durable", "server": "fastapi"}})
    }

    assert set(problems) == {"schema_version", "agent.framework", "agent.server"}
    assert problems["schema_version"] == "missing; use 1"
    for value in [*(framework.value for framework in AgentFramework), CUSTOM_FRAMEWORK]:
        assert value in problems["agent.framework"]
    for value in (server.value for server in AgentServer):
        assert value in problems["agent.server"]


def _manifest_with(**tables) -> dict:
    return {
        "schema_version": 1,
        "agent": {"framework": "langgraph", "server": "agentbricks"},
        **tables,
    }


def test_manifest_problems_report_every_invalid_model_service_field():
    document = _manifest_with(
        experimental={
            "model_services": {
                "router": {"name": "catalog.schema", "default": 3},
                "writer": {"name": "main.agents.writer", "default": ""},
                "critic": {"default": "system.ai.x"},
            }
        }
    )

    assert [p.field for p in manifest_problems(document)] == [
        "experimental.model_services.router.name",
        "experimental.model_services.router.default",
        "experimental.model_services.writer.default",
        "experimental.model_services.critic.name",
    ]


def test_manifest_problems_report_every_invalid_prompt():
    document = _manifest_with(
        experimental={"prompts": {"writer": "a.b", "judge": 1, "Bad-Key": "main.p.q"}}
    )

    assert [p.field for p in manifest_problems(document)] == [
        "experimental.prompts.writer",
        "experimental.prompts.judge",
        "experimental.prompts.Bad-Key",
    ]


def test_manifest_problems_report_auth_user_fields_together():
    document = _manifest_with(
        auth={"user": {"required": "yes", "additional_api_scopes": ["sql", ""]}}
    )

    assert [p.field for p in manifest_problems(document)] == [
        "auth.user.required",
        "auth.user.additional_api_scopes",
    ]


def test_manifest_problems_check_scopes_need_required_only_when_both_are_valid():
    document = _manifest_with(auth={"user": {"required": False, "additional_api_scopes": ["sql"]}})

    assert [str(p) for p in manifest_problems(document)] == [
        "auth.user.additional_api_scopes: agent.toml auth.user.additional_api_scopes "
        "requires auth.user.required = true."
    ]


def test_load_lists_every_invalid_model_service_binding_in_one_error(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        'schema_version = 1\n\n[agent]\nframework = "langgraph"\nserver = "agentbricks"\n'
        '\n[experimental.model_services.router]\nname = "catalog.schema"\n'
        '\n[experimental.model_services.writer]\nname = "bad"\n',
    )

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message.splitlines()[0] == "agent.toml has 2 problems:"
    assert "experimental.model_services.router.name" in error.value.message
    assert "experimental.model_services.writer.name" in error.value.message


def test_manifest_problems_report_a_missing_agent_table():
    assert [str(p) for p in manifest_problems({"schema_version": 1})] == [
        "agent: missing; add an [agent] table with framework and server"
    ]


@pytest.mark.parametrize("framework_line", ['framework = "custom"\n', ""])
def test_load_accepts_a_framework_less_agentbricks_server(
    tmp_path: pathlib.Path, framework_line: str
):
    _write_manifest(
        tmp_path, f'schema_version = 1\n\n[agent]\n{framework_line}server = "agentbricks"\n'
    )

    project = AgentProject.load(tmp_path)

    assert project.framework is None
    assert project.server is AgentServer.AGENTBRICKS


@pytest.mark.parametrize(
    ("framework_line", "expected"),
    [
        (
            'framework = "custom"\n',
            'agent.framework: "custom" needs agent.server = "agentbricks"; use langgraph or openai',
        ),
        ("", "agent.framework: missing; use langgraph or openai"),
    ],
)
def test_load_rejects_a_framework_less_custom_server(
    tmp_path: pathlib.Path, framework_line: str, expected: str
):
    _write_manifest(tmp_path, f'schema_version = 1\n\n[agent]\n{framework_line}server = "custom"\n')

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message == f"agent.toml: {expected}"


def test_invalid_framework_on_a_custom_server_names_only_frameworks(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path, 'schema_version = 1\n\n[agent]\nframework = "durable"\nserver = "custom"\n'
    )

    with pytest.raises(AgentCliError) as error:
        AgentProject.load(tmp_path)

    assert error.value.message == (
        'agent.toml: agent.framework: "durable" is not valid; use langgraph or openai'
    )


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("My_Agent", "my-agent-memory"),
        ("a.b c", "a-b-c-memory"),
        ("___", "agent-memory"),  # only punctuation reduces to the fallback
        ("2048-game", "2048-game-memory"),  # digits are kept: the backend prefixes memory-/session-
        ("123", "123-memory"),  # an all-numeric directory is a valid store name
    ],
)
def test_default_store_name_sanitizes(raw: str, expected: str):
    assert default_store_name(raw, "memory") == expected


def test_default_store_name_inserts_token_before_suffix():
    # The token sits before the store kind so the name still ends with the kind (never a digit).
    assert default_store_name("my-agent", "sessions", "abcxyz") == "my-agent-abcxyz-sessions"


@pytest.mark.parametrize("server", ["", "other"])
def test_load_rejects_missing_or_unsupported_server(tmp_path: pathlib.Path, server: str):
    server_line = f'server = "{server}"\n' if server else ""
    _write_manifest(
        tmp_path,
        f'schema_version = 1\n\n[agent]\nframework = "openai"\n{server_line}',
    )

    with pytest.raises(AgentCliError, match="server"):
        AgentProject.load(tmp_path)


def test_deployment_name_round_trips(tmp_path: pathlib.Path):
    _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    assert project.deployment_name is None

    assert project.set_deployment_name("my-agent") is True
    assert project.set_deployment_name("my-agent") is False  # idempotent no-op
    project.write()

    reloaded = AgentProject.load(tmp_path)
    assert reloaded.deployment_name == "my-agent"
    assert "# keep me" in (tmp_path / "agent.toml").read_text(encoding="utf-8")

    assert reloaded.set_deployment_name("renamed") is True  # a new name wins
    reloaded.write()
    assert AgentProject.load(tmp_path).deployment_name == "renamed"


def test_load_rejects_empty_deployment_name(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        'schema_version = 1\n\n[agent]\nframework = "openai"\nserver = "agentbricks"\ndeployment_name = ""\n',
    )
    with pytest.raises(AgentCliError, match="deployment_name"):
        AgentProject.load(tmp_path)


def test_rebinding_replaces_the_store_name(tmp_path: pathlib.Path):
    _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    project.bind_memory_store("first")
    project.bind_memory_store("second")
    project.write()

    assert AgentProject.load(tmp_path).memory_store == "second"


def test_bind_memory_store_records_id(tmp_path: pathlib.Path):
    # The runtime needs the store id (not the display name) for the entries API, so bind writes both.
    _write_manifest(tmp_path)
    project = AgentProject.load(tmp_path)
    assert project.bind_memory_store("mem", "mem-id-123") is True
    project.write()

    reloaded = AgentProject.load(tmp_path)
    assert reloaded.memory_store == "mem"
    assert reloaded.memory_store_id == "mem-id-123"
    assert 'id = "mem-id-123"' in (tmp_path / "agent.toml").read_text(encoding="utf-8")

    # Unbinding clears both name and id.
    assert reloaded.unbind_memory_store() is True
    reloaded.write()
    final = AgentProject.load(tmp_path)
    assert final.memory_store is None
    assert final.memory_store_id is None


def test_load_rejects_store_table_without_name(tmp_path: pathlib.Path):
    _write_manifest(
        tmp_path,
        'schema_version = 1\n\n[agent]\nframework = "openai"\nserver = "agentbricks"\n\n[session_store]\ndescription = "x"\n',
    )
    with pytest.raises(AgentCliError, match="session_store"):
        AgentProject.load(tmp_path)


def test_load_without_root_finds_project_from_working_directory(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    _write_manifest(
        tmp_path,
        'schema_version = 1\n\n[agent]\nframework = "openai"\nserver = "agentbricks"\n',
    )
    nested = tmp_path / "runtime"
    nested.mkdir()
    monkeypatch.chdir(nested)

    assert AgentProject.load().framework == "openai"


def test_load_without_discoverable_project_uses_cli_error(
    tmp_path: pathlib.Path, monkeypatch
) -> None:
    monkeypatch.chdir(tmp_path)

    with pytest.raises(AgentCliError, match="Could not locate agent.toml"):
        AgentProject.load()
