"""`agentbricks feedback`: validation, the FastFeedbackLog upload, and linking to a recent command.

The workspace client is a fake that records the upload; the command, its validation, the telemetry
hook, and the local recent-invocation record are real.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from types import SimpleNamespace

import click
import pytest
import requests
from click.testing import CliRunner
from databricks.sdk.errors import Unauthenticated

import databricks_agentbricks.cli.app as cli
from databricks_agentbricks.cli import telemetry
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.telemetry import recent_invocations
from databricks_agentbricks.telemetry.scrub import scrub_feedback_text

_USER_AGENT = "agentbricks/0.13.0 databricks-sdk-py/0.173.0 agent/claude-code"


class _ApiClient:
    def __init__(self, response=None, error: BaseException | None = None, block=None):
        self.bodies: list[dict] = []
        self.response = {"numProtoSuccess": 1} if response is None else response
        self.error = error
        self.block = block

    def do(self, method: str, path: str, *, body: dict):
        assert (method, path) == ("POST", "/telemetry-ext")
        self.bodies.append(body)
        if self.block is not None:
            self.block.wait()
        if self.error is not None:
            raise self.error
        return self.response


def _workspace(api_client: _ApiClient):
    return SimpleNamespace(api_client=api_client, config=SimpleNamespace(user_agent=_USER_AGENT))


@pytest.fixture
def api(monkeypatch) -> _ApiClient:
    api_client = _ApiClient()
    workspace = _workspace(api_client)
    monkeypatch.setattr(
        cli,
        "ApiClientProvider",
        lambda _: SimpleNamespace(get=lambda: SimpleNamespace(workspace_client=workspace)),
    )
    return api_client


@pytest.fixture
def no_auth(monkeypatch):
    """Fail the test if the command authenticates, which input errors must not need."""

    def get():
        raise AssertionError("authenticated before validating input")

    monkeypatch.setattr(cli, "ApiClientProvider", lambda _: SimpleNamespace(get=get))


@pytest.fixture
def telemetry_on(monkeypatch):
    monkeypatch.delenv("AGENTBRICKS_DISABLE_TELEMETRY", raising=False)
    # Record command events without uploading them.
    monkeypatch.setattr(telemetry, "_send", lambda ctx, payload: None)


def _run(*args: str):
    return CliRunner().invoke(cli.agentbricks, ["-o", "json", "feedback", *args])


def _feedback(api: _ApiClient) -> tuple[str, dict]:
    (body,) = api.bodies
    assert body["items"] == []
    (proto_log,) = body["protoLogs"]
    encoded = json.loads(proto_log)
    return encoded["frontend_log_event_id"], encoded["entry"]["fast_feedback_log"]


def test_feedback_uploads_a_fast_feedback_log_for_the_custom_agent_team(api):
    result = _run("--command", "deploy", "  deploy hung at waiting for compute  ")

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    event_id, log = _feedback(api)
    assert receipt == {
        "received": True,
        "feedback_id": event_id,
        "linked_command": None,
        "linked_invocation_id": None,
    }
    assert uuid.UUID(event_id).version == 4
    assert log == {
        "parent_ui": "AgentBricks.CustomAgent",
        "origin": "cli_deploy",
        "can_be_contacted": False,
        "ui_versions": f"agentbricks-cli:{telemetry._package_version()}",
        "user_agent": _USER_AGENT,
        "text": "deploy hung at waiting for compute",
    }


def test_feedback_is_sent_with_telemetry_disabled(api, monkeypatch):
    monkeypatch.setenv("AGENTBRICKS_DISABLE_TELEMETRY", "1")
    result = _run("the CLI should support X")
    assert result.exit_code == 0, result.output
    _, log = _feedback(api)
    assert log["origin"] == "cli"


def test_contact_consent_is_sent_only_when_given(api):
    assert _run("--can-be-contacted", "please follow up").exit_code == 0
    assert _feedback(api)[1]["can_be_contacted"] is True


@pytest.mark.parametrize(
    "command, origin",
    [
        ("deployments wait", "cli_deployments_wait"),
        ("agentbricks deploy", "cli_deploy"),
        ("  memory   stores  ", "cli_memory_stores"),
    ],
)
def test_command_names_resolve_to_the_static_command_tree(api, command, origin):
    result = _run("--command", command, "message")
    assert result.exit_code == 0, result.output
    assert _feedback(api)[1]["origin"] == origin


def test_text_receipt_names_the_reference(api):
    result = CliRunner().invoke(cli.agentbricks, ["feedback", "message"])
    assert result.exit_code == 0, result.output
    event_id, _ = _feedback(api)
    assert "Feedback sent" in result.output
    assert event_id in result.output


@pytest.mark.usefixtures("no_auth")
@pytest.mark.parametrize(
    "args, expected",
    [
        ((), "Missing argument 'MESSAGE'"),
        (("   ",), "1 to 10000 visible characters"),
        (("\x1b[31m\x1b[0m",), "1 to 10000 visible characters"),
        (("x" * 10_001,), "1 to 10000 visible characters"),
        (("deploy", "is", "slow"), "received 3; put quotes around the whole message"),
        (("--command", "bundle", "message"), "is not an Agent Bricks command"),
        (("--command", "deploy -t dev", "message"), "is not an Agent Bricks command"),
        (("--command", "deploy wait", "message"), "is not an Agent Bricks command"),
        (("--command", "", "message"), "is not an Agent Bricks command"),
        (("--command", "deplyo", "message"), "Did you mean `deploy`"),
        (("--command", "deployments wiat", "message"), "Did you mean `deployments wait`"),
    ],
)
def test_input_errors_are_reported_before_authenticating(args, expected):
    result = _run(*args)
    assert result.exit_code == 2
    assert expected in result.output


def test_auth_failure_says_the_feedback_was_not_sent(monkeypatch):
    def get():
        raise AgentCliError("Could not initialize Databricks auth: no profile", hint="log in")

    monkeypatch.setattr(cli, "ApiClientProvider", lambda _: SimpleNamespace(get=get))
    result = _run("message")
    assert result.exit_code == 1
    assert "Feedback was not sent: Could not initialize Databricks auth" in result.output


@pytest.mark.parametrize(
    "api_client, expected",
    [
        (_ApiClient(error=Unauthenticated("token expired")), "was not sent: token expired"),
        (_ApiClient(response={"numProtoSuccess": 0}), "was not sent: Databricks did not accept"),
        (_ApiClient(error=requests.ConnectionError("reset")), "could not be confirmed as sent"),
        (_ApiClient(response={}), "could not be confirmed as sent"),
    ],
)
def test_upload_failures_say_whether_the_feedback_may_have_been_stored(api_client, expected):
    with pytest.raises(AgentCliError, match=expected) as raised:
        telemetry.send_feedback(
            _workspace(api_client),
            text="message",
            origin="cli",
            can_be_contacted=False,
            reference_event_id=None,
        )
    event_id = json.loads(api_client.bodies[0]["protoLogs"][0])["frontend_log_event_id"]
    assert event_id in raised.value.message


def test_accepted_count_may_be_a_proto_json_string():
    api_client = _ApiClient(response={"numProtoSuccess": "1"})
    feedback_id = telemetry.send_feedback(
        _workspace(api_client),
        text="m",
        origin="cli",
        can_be_contacted=False,
        reference_event_id=None,
    )
    assert uuid.UUID(feedback_id)


def test_a_hung_upload_is_bounded_and_reported_as_unconfirmed():
    release = threading.Event()
    api_client = _ApiClient(block=release)
    started = time.monotonic()
    try:
        with pytest.raises(AgentCliError, match="did not answer within 0.2s"):
            telemetry.send_feedback(
                _workspace(api_client),
                text="message",
                origin="cli",
                can_be_contacted=False,
                reference_event_id=None,
                wait_s=0.2,
            )
    finally:
        release.set()
    assert time.monotonic() - started < 5


@pytest.mark.usefixtures("telemetry_on")
def test_feedback_links_to_the_most_recent_command_and_its_event(api, monkeypatch):
    sent = []
    monkeypatch.setattr(telemetry, "_send", lambda ctx, payload: sent.append(payload))
    assert CliRunner().invoke(cli.agentbricks, ["logout"]).exit_code == 0
    command_event = json.loads(sent[-1]["protoLogs"][0])["entry"]["agentbricks_cli_log"]

    result = _run("logout said nothing about the profile")

    assert result.exit_code == 0, result.output
    receipt = json.loads(result.output)
    _, log = _feedback(api)
    assert log["reference_event_id"] == command_event["invocation_id"]
    assert receipt["linked_command"] == "agentbricks logout"
    assert receipt["linked_invocation_id"] == command_event["invocation_id"]


@pytest.mark.usefixtures("telemetry_on")
def test_feedback_is_never_linked_to_an_earlier_feedback(api):
    assert CliRunner().invoke(cli.agentbricks, ["logout"]).exit_code == 0
    assert _run("first").exit_code == 0
    assert _run("second").exit_code == 0
    first, second = (json.loads(body["protoLogs"][0]) for body in api.bodies)
    reference = first["entry"]["fast_feedback_log"]["reference_event_id"]
    assert second["entry"]["fast_feedback_log"]["reference_event_id"] == reference


@pytest.mark.usefixtures("telemetry_on")
def test_named_command_links_to_its_own_latest_run_or_to_nothing(api):
    path = telemetry.recent_invocations_path()
    deploy_id, wait_id, init_id = (str(uuid.uuid4()) for _ in range(3))
    now = time.time()
    for invocation_id, command_path in (
        (deploy_id, "agentbricks deploy"),
        (wait_id, "agentbricks deployments wait"),
        (init_id, "agentbricks init"),
    ):
        recent_invocations.record(
            path, recent_invocations.RecentInvocation(invocation_id, command_path, now)
        )

    _run("--command", "deploy", "a")
    _run("--command", "deployments", "b")
    _run("--command", "dev", "c")
    _run("d")

    references = [
        json.loads(body["protoLogs"][0])["entry"]["fast_feedback_log"].get("reference_event_id")
        for body in api.bodies
    ]
    assert references == [deploy_id, wait_id, None, init_id]


@pytest.mark.usefixtures("telemetry_on")
@pytest.mark.parametrize("background_child", [False, True])
def test_deploy_records_its_details_link_id_but_not_its_background_child(background_child):
    context = click.Context(cli.agentbricks, info_name="agentbricks")
    deploy = click.Context(cli.agentbricks.commands["deploy"], info_name="deploy", parent=context)
    with deploy:
        telemetry.begin_invocation(deploy)
        telemetry.begin_deployment(background_child=background_child)
        url = telemetry.deployment_details_url("https://workspace.example/ml/agents/details/x")
        telemetry.emit_command(deploy, exit_code=0)
    latest = recent_invocations.latest(telemetry.recent_invocations_path())
    if background_child:
        assert latest is None
    else:
        assert latest is not None and url is not None
        assert latest.command_path == "agentbricks deploy"
        assert f"cli_invocation_id={latest.invocation_id}" in url


def test_commands_are_not_recorded_when_telemetry_is_disabled(api):
    assert CliRunner().invoke(cli.agentbricks, ["logout"]).exit_code == 0
    assert not telemetry.recent_invocations_path().exists()
    assert _run("message").exit_code == 0
    assert "reference_event_id" not in _feedback(api)[1]


def test_scrubbing_keeps_prose_and_paths_but_removes_credentials():
    text = scrub_feedback_text(
        "the token: expired error in /Users/me/agent/app.py at https://x.cloud.databricks.com/apps\n"
        "header was Bearer abc.def-123 and token dapi0123456789abcdef0123"
    )
    assert "the token: expired error in /Users/me/agent/app.py" in text
    assert "https://x.cloud.databricks.com/apps" in text
    assert "abc.def-123" not in text
    assert "dapi0123456789abcdef0123" not in text


def test_root_help_lists_feedback_under_support():
    result = CliRunner().invoke(cli.agentbricks, ["--help"])
    assert result.exit_code == 0, result.output
    support = result.output[result.output.index("SUPPORT") :]
    assert "feedback" in support.splitlines()[1]
    assert 'Feedback: agentbricks feedback "<what happened>"' in result.output
