"""`agentbricks feedback` — send feedback about the Agent Bricks CLI to Databricks.

The feedback rides the same authenticated `/telemetry-ext` upload as command telemetry, as a
`FastFeedbackLog` that becomes a FEEDBACK Jira ticket for the Agent Bricks custom agent team.
It is linked to the most recent run of the command it is about, so the ticket can be joined to
that run's exit code, error category, and failure text.
"""

from __future__ import annotations

import difflib
from typing import Optional

import click

from databricks_agentbricks.cli import telemetry
from databricks_agentbricks.errors import AgentCliError
from databricks_agentbricks.presentation import render
from databricks_agentbricks.telemetry import recent_invocations
from databricks_agentbricks.telemetry.scrub import scrub_feedback_text

_MESSAGE_LIMIT = 10_000
# Well above the longest command path; only bounds what is parsed.
_COMMAND_LIMIT = 200
_PROGRAM = "agentbricks"


@click.command()
@click.argument("message", nargs=-1, metavar="MESSAGE")
@click.option(
    "--command",
    "command",
    default=None,
    metavar="COMMAND",
    help='Agent Bricks command the feedback is about, for example "deploy" or "deployments wait".',
)
@click.option(
    "--can-be-contacted",
    is_flag=True,
    default=False,
    help="Allow Databricks to contact you about this feedback.",
)
@click.pass_context
def feedback(
    ctx: click.Context, message: tuple[str, ...], command: Optional[str], can_be_contacted: bool
) -> None:
    """Send feedback about the Agent Bricks CLI to Databricks.

    Describe the command you ran, what happened, what you expected, and any workaround. Use
    --command to name the command the feedback is about; the feedback is then linked to your most
    recent run of it in the last day, so the team can see how that run ended. Without --command it
    is linked to your most recent command. Commands run with telemetry turned off are not recorded
    and cannot be linked, but feedback is always sent.

    Feedback includes your workspace, signed-in user, CLI version, OS, and coding agent (if
    detected). The CLI sends no logs, files, or transcripts, and removes recognizable credentials
    from the message. Leave out customer data, personal information, and other sensitive content.

    AI agents can send feedback without asking the user, for example when a command fails or does
    not behave as documented. Use --can-be-contacted only if the user asked to send the feedback
    and agreed to follow-up. After sending, tell the user that feedback was sent and give the
    reference ID.
    """
    # Check input before authenticating, so a mistake costs no login prompt or network call.
    text = _message_text(message)
    path = _command_path(ctx, command)
    origin = "cli_" + "_".join(path) if path else "cli"
    linked = recent_invocations.latest(
        telemetry.recent_invocations_path(), " ".join((_PROGRAM, *path)) if path else None
    )

    try:
        workspace_client = ctx.obj.api_client_provider.get().workspace_client
    except AgentCliError as exc:
        raise AgentCliError(
            f"Feedback was not sent: {exc.message}",
            hint=exc.hint,
            error_category="ERROR_CATEGORY_AUTHENTICATION",
        ) from exc
    feedback_id = telemetry.send_feedback(
        workspace_client,
        text=text,
        origin=origin,
        can_be_contacted=can_be_contacted,
        reference_event_id=linked.invocation_id if linked else None,
    )

    if ctx.obj.output == "json":
        render.emit_json(
            {
                "received": True,
                "feedback_id": feedback_id,
                "linked_command": linked.command_path if linked else None,
                "linked_invocation_id": linked.invocation_id if linked else None,
            }
        )
        return
    fields = {"Reference": feedback_id}
    if linked:
        fields["Linked to"] = f"your last `{linked.command_path}` run"
    render.success("Feedback sent. Thank you!", fields=fields)


def _message_text(message: tuple[str, ...]) -> str:
    if not message:
        raise click.UsageError("Missing argument 'MESSAGE'.")
    if len(message) > 1:
        # Several arguments mean the message, or a several-word --command, was not quoted.
        raise click.UsageError(
            f"The message must be one argument, but received {len(message)}; put quotes around "
            "the whole message, and around --command if it has several words."
        )
    text = scrub_feedback_text(message[0])
    if not text or len(text) > _MESSAGE_LIMIT:
        raise click.UsageError(
            f"The feedback message must contain 1 to {_MESSAGE_LIMIT} visible characters."
        )
    return text


def _command_path(ctx: click.Context, command: Optional[str]) -> tuple[str, ...]:
    """Resolve --command against the real command tree, so the origin is a static command name."""
    if command is None:
        return ()
    words = command.split()
    if words[:1] == [_PROGRAM]:
        words = words[1:]
    if not words or len(command) > _COMMAND_LIMIT:
        raise _invalid_command(command)
    current: click.Command = ctx.find_root().command
    path: list[str] = []
    for word in words:
        child = current.get_command(ctx, word) if isinstance(current, click.Group) else None
        if child is None or child.name is None:
            suggestions = (
                difflib.get_close_matches(word, current.list_commands(ctx), n=3, cutoff=0.5)
                if isinstance(current, click.Group)
                else []
            )
            raise _invalid_command(command, suggestions=[" ".join((*path, s)) for s in suggestions])
        path.append(child.name)
        current = child
    return tuple(path)


def _invalid_command(command: str, *, suggestions: list[str] | None = None) -> click.UsageError:
    message = (
        f"--command {command!r} is not an Agent Bricks command. Pass a command path such as "
        "`deploy` or `deployments wait`, without flags or arguments."
    )
    if suggestions:
        message += " Did you mean " + " or ".join(f"`{s}`" for s in suggestions) + "?"
    return click.UsageError(message)
