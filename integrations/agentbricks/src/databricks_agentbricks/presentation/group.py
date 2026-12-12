"""A `click.Group` subclass carrying the facelift's `--help` upgrades.

1. **"Did you mean?" on unknown commands.** Click's default dead-ends with
   ``Error: No such command 'foo'.``. `AgentBricksGroup` turns that into the CLI's diagnostic grammar —
   ``error: unknown command `foo``` — plus up to three ranked suggestions and a ``--help`` pointer,
   so a typo resolves itself instead of stranding the user.

2. **Grouped command listing.** On the root group, commands are listed by intent
   (SETUP / DEVELOP / SHIP) instead of one flat alphabetical dump — the fix for the "blank-page
   problem". Subgroups keep Click's default single-section listing.

3. **Grayed `--help`.** `AgentBricksHelpFormatter` renders section headings and description text in the
   muted secondary color (and headings uppercased, colon-less), reserving the terminal's default
   foreground for the command/option names — so the page reads as scannable structure, not a wall
   of equal-weight text. Installed on every command via `AgentBricksContext`.
"""

from __future__ import annotations

import difflib
import inspect
import time
from typing import Iterable, Iterator, Optional

import click
from click.core import ParameterSource

from databricks_agentbricks import errors
from databricks_agentbricks.agent_hint import workflow_hint
from databricks_agentbricks.errors import AgentCliError

# Ordered intent sections for the root command list. Each command name must be a real subcommand;
# any not registered is silently skipped, so this stays robust if the command set changes.
CommandSections = tuple[tuple[str, tuple[str, ...]], ...]


def dim(text: str) -> str:
    """Recede `text` for `--help` output (the facelift graying of headings and descriptions).

    Uses the terminal's adaptive "dim" attribute (ANSI SGR 2) rather than a fixed gray hex. A fixed
    shade tuned for the design mock's dark background washes out on a light terminal (and on
    terminals without 24-bit color), which made the help hard to read; SGR 2 dims relative to the
    reader's own foreground, so secondary text stays legible on both light and dark backgrounds
    while the command/option names — left at full intensity — still stand out.

    ``click.style`` emits the code on a TTY and ``click.echo`` strips it when output is piped or
    ``NO_COLOR`` is set. Shared with `help.py` so the epilog (getting-started / examples) recedes to
    match the formatter-rendered sections.
    """
    return click.style(text, dim=True)


class _FlushEpilog:
    """Render the epilog flush-left instead of one indent level in.

    Click's default `format_epilog` wraps the epilog in `with formatter.indentation():`, so an
    epilog section heading (our `GETTING STARTED` / `EXAMPLES`) lands two columns to the right of
    the real sections (`OPTIONS` / `SETUP` / …). We treat those blocks as first-class grayed
    sections, so they should sit flush-left like the others, with their content at the same 2-space
    column as command rows. Dropping the extra `indentation()` does exactly that.
    """

    epilog: Optional[str]

    def format_epilog(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        if self.epilog:
            formatter.write_paragraph()
            formatter.write_text(inspect.cleandoc(self.epilog))


class AgentBricksGroup(_FlushEpilog, click.Group):
    """Group with typo suggestions and (optionally) an intent-grouped command listing."""

    # Set only on the root group. When present, `format_commands` renders these sections instead of
    # Click's flat "Commands:" list.
    command_sections: Optional[CommandSections] = None

    def make_context(self, info_name, args, parent=None, **extra):
        if parent is None and not extra.get("resilient_parsing"):
            if message := workflow_hint():
                try:
                    click.echo(message, err=True)
                except Exception:
                    pass
            # Usage errors can fire before any command callback runs, so record the raw line's
            # `-o/--output` choice (if any) up front: the last value on the line decides how errors
            # render, even when the bad option or unknown command comes before it.
            errors.set_usage_output_mode(_scan_output(self, args))
        return super().make_context(info_name, args, parent=parent, **extra)

    def resolve_command(self, ctx: click.Context, args: list[str]):
        try:
            return super().resolve_command(ctx, args)
        except click.UsageError:
            # Click raises `UsageError("No such command '<name>'.")`; re-render it in the CLI's
            # diagnostic grammar with suggestions. The offending token is the first arg.
            name = args[0] if args else ""
            raise self._unknown_command_error(ctx, name) from None

    def _unknown_command_error(self, ctx: click.Context, name: str) -> AgentCliError:
        invocation = ctx.command_path or "agentbricks"
        # Repeating the executable as a command is a common paste typo — call it out directly.
        program = invocation.split(maxsplit=1)[0]
        if ctx.parent is None and name == program:
            return AgentCliError(
                f"unknown command `{name}`",
                hint=f"you typed `{name}` twice — drop the extra `{name}` (run `{invocation} --help`)",
            )
        suggestions = difflib.get_close_matches(name, self.list_commands(ctx), n=3, cutoff=0.5)
        if suggestions:
            quoted = ", ".join(f"`{s}`" for s in suggestions)
            hint = f"did you mean {quoted}? (run `{invocation} --help` to see all commands)"
        else:
            hint = f"run `{invocation} --help` to see available commands"
        return AgentCliError(f"unknown command `{name}`", hint=hint)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        if not self.command_sections:
            super().format_commands(ctx, formatter)
            return
        listed: set[str] = set()
        for label, names in self.command_sections:
            rows: list[tuple[str, str]] = []
            for name in names:
                command = self.get_command(ctx, name)
                if command is None or command.hidden:
                    continue
                listed.add(name)
                rows.append((name, command.get_short_help_str(limit=60)))
            if rows:
                with formatter.section(label):
                    formatter.write_dl(rows)
        # Any command not placed in a section still needs to appear, so nothing goes missing if a
        # new command is added without updating the section map.
        leftovers: list[tuple[str, str]] = []
        for name in self.list_commands(ctx):
            if name in listed:
                continue
            command = self.get_command(ctx, name)
            if command is None or command.hidden:
                continue
            leftovers.append((name, command.get_short_help_str(limit=60)))
        if leftovers:
            with formatter.section("Other commands"):
                formatter.write_dl(leftovers)


class AgentBricksHelpFormatter(click.HelpFormatter):
    """A help formatter that grays the page's structure.

    Section headings render uppercase, colon-less, and in the muted secondary color; description
    text (the second column of every option/command list) renders in the same secondary color. The
    command and option *names* keep the terminal's default foreground, so the eye lands on what's
    runnable. Command docstrings (the intro prose) are left untouched so the most important text
    stays at full contrast.
    """

    def write_heading(self, heading: str) -> None:
        self.write(f"{'':>{self.current_indent}}{dim(heading.upper())}\n")

    def write_dl(
        self,
        rows: Iterable[tuple[str, str]],
        col_max: int = 30,
        col_spacing: int = 2,
    ) -> None:
        # Gray only the description column. Click ≥8.4 measures column widths and wraps with
        # `term_len` (ANSI-aware), so styling the description doesn't disturb alignment or wrapping.
        grayed = [(term, dim(desc) if desc else desc) for term, desc in rows]
        super().write_dl(grayed, col_max=col_max, col_spacing=col_spacing)


_OUTPUT_CHOICES = ("text", "json")


def _takes_value(command: click.Command) -> set[str]:
    """Option spellings on `command` that consume the next token as their value."""
    return {
        opt
        for param in command.params
        if isinstance(param, click.Option) and not (param.is_flag or param.count)
        for opt in param.opts
    }


def _short_cluster_output(token: str, tokens: Iterator[str], value_opts: set[str]) -> Optional[str]:
    """Return the `-o` value inside a short-option cluster such as `-yojson`, consuming its value.

    Like Click, flags are read until a value-taking option, which takes the rest of the token or else
    the next token.
    """
    for i in range(1, len(token)):
        opt, rest = f"-{token[i]}", token[i + 1 :]
        if opt == "-o":
            return rest or next(tokens, None)
        if opt in value_opts:
            if not rest:
                next(tokens, None)
            return None
    return None


def _scan_output(root: click.Group, args: list[str]) -> Optional[str]:
    """Return the last valid `-o/--output` value in the raw line, before any `--`.

    Walks the line with each command's own options, so a value like `--description --output=text`
    is not read as an output choice.
    """
    found: Optional[str] = None
    command: click.Command = root
    value_opts = _takes_value(root)
    tokens = iter(args)
    for token in tokens:
        if token == "--":
            break
        if token in ("-o", "--output"):
            value = next(tokens, None)
        elif token.startswith("--output="):
            value = token.partition("=")[2]
        elif token in value_opts:
            next(tokens, None)
            continue
        elif token.startswith("-") and not token.startswith("--"):
            value = _short_cluster_output(token, tokens, value_opts)
        elif isinstance(command, click.Group) and token in command.commands:
            command = command.commands[token]
            value_opts = _takes_value(command)
            continue
        else:
            continue
        if value in _OUTPUT_CHOICES:
            found = value
    return found


def _apply_output(ctx: click.Context, _param: click.Parameter, value: Optional[str]) -> None:
    """Let a command's `-o/--output` override the root group's choice."""
    if value is None:
        return
    errors.set_output_mode(value)
    # Duck-typed: commands read the mode from the root's `CliContext` on `ctx.obj`.
    if ctx.obj is not None and hasattr(ctx.obj, "output"):
        ctx.obj.output = value
    # Telemetry records each context's parsed params, and this option is `expose_value=False`, so
    # mirror the effective choice onto the root's `--output` for the invocation record.
    root = ctx
    while root.parent is not None:
        root = root.parent
    if "output" in root.params:
        root.params["output"] = value
        root.set_parameter_source("output", ParameterSource.COMMANDLINE)


def _output_option() -> click.Option:
    """The per-command `-o/--output`; `None` means "keep the root's value"."""
    return click.Option(
        ["--output", "-o"],
        type=click.Choice(list(_OUTPUT_CHOICES)),
        default=None,
        expose_value=False,
        is_eager=True,
        callback=_apply_output,
        help="Output format (default: text).",
    )


class AgentBricksCommand(_FlushEpilog, click.Command):
    """A leaf command whose help and invocation telemetry use Agent Bricks conventions."""

    def invoke(self, ctx: click.Context):
        """Run one leaf and record its outcome without changing Click's exception behavior."""

        started = time.monotonic()
        try:
            result = super().invoke(ctx)
        except BaseException as exc:
            exit_code = self._telemetry_exit_code(exc)
            success = isinstance(exc, (click.exceptions.Exit, SystemExit)) and exit_code == 0
            if not success and exit_code == 0:
                # An exception with a zero-valued `code` still failed the command.
                exit_code = 1
            self._emit_telemetry(
                ctx,
                started,
                exit_code=exit_code,
                error_category=None if success else self._telemetry_error_category(exc),
                exception=None if success else exc,
            )
            raise
        else:
            self._emit_telemetry(ctx, started, exit_code=0)
            return result

    @staticmethod
    def _telemetry_exit_code(exc: BaseException) -> int:
        try:
            from databricks_agentbricks.cli import telemetry

            return telemetry._exit_code(exc)
        except BaseException:
            return 1

    @staticmethod
    def _telemetry_error_category(exc: BaseException) -> str:
        try:
            from databricks_agentbricks.cli import telemetry

            return telemetry._error_category(exc)
        except BaseException:
            return "ERROR_CATEGORY_OTHER"

    @staticmethod
    def _emit_telemetry(
        ctx: click.Context,
        started: float,
        *,
        exit_code: int,
        error_category: Optional[str] = None,
        exception: BaseException | None = None,
    ) -> None:
        # Lazy import and a final guard keep telemetry entirely outside command behavior.  In
        # particular, an SDK import or a malformed test context must never replace the original
        # command exception.
        try:
            from databricks_agentbricks.cli import telemetry

            elapsed_ms = int(max(0.0, time.monotonic() - started) * 1000)
            telemetry.emit_command(
                ctx,
                execution_time_ms=elapsed_ms,
                exit_code=exit_code,
                error_category=error_category,
                exception=exception,
            )
        except BaseException:
            return


class AgentBricksPassthroughCommand(AgentBricksCommand):
    """Leaf whose option and help behavior belongs to a delegated command."""


class AgentBricksContext(click.Context):
    """Context that renders help through `AgentBricksHelpFormatter`."""

    formatter_class = AgentBricksHelpFormatter


def _usage_error_show(self: click.exceptions.UsageError, file=None) -> None:
    """Render a Click usage error (bad/unknown option, missing or extra argument) in the agentbricks
    diagnostic grammar, matching the errors we raise ourselves.

    Click's own `UsageError.show` prints `Error: <msg>` plus a `Usage:` / `Try … --help` block.
    `format_message()` already includes Click's own "Did you mean …?" for a mistyped option, so we
    keep the message verbatim and add the agentbricks `error:` keyword and an indented `help:` pointer.
    """
    # Local imports avoid a module-load cycle (render/errors import from click, not from here).
    from rich.console import Console

    from databricks_agentbricks import errors
    from databricks_agentbricks.presentation import render

    invocation = self.ctx.command_path if self.ctx is not None else "agentbricks"
    message = self.format_message()
    hint = f"run `{invocation} --help` to see the available options and arguments"
    if errors.error_output_mode() == "json":
        import json

        click.echo(json.dumps({"error": {"message": message, "hint": hint}}, indent=2), err=True)
        return
    render.diagnostic("error", message, help=hint, con=Console(stderr=True))


def apply_group_class(root: click.Group, sections: CommandSections) -> None:
    """Upgrade the whole command tree in place: `AgentBricksGroup` on every group (typo suggestions +
    the intent-grouped root listing) and `AgentBricksContext` on every command (grayed `--help`), and
    route Click's own usage errors through the agentbricks diagnostic grammar.

    Reassigning ``__class__`` upgrades the already-built Click groups (their instance layout is
    compatible), so this works without rewiring how commands are declared across the codebase.
    """
    _upgrade(root)
    assert isinstance(root, AgentBricksGroup)  # _upgrade just set root.__class__ = AgentBricksGroup
    root.command_sections = sections
    # Override once: every UsageError subclass (NoSuchOption, BadParameter, MissingParameter, …)
    # inherits `show`, so parse-time errors render like the ones we raise. Keeps Click's `main()`
    # intact (exit codes, --help, broken-pipe/abort handling), unlike wrapping the entry point.
    click.exceptions.UsageError.show = _usage_error_show  # type: ignore[method-assign]


def _upgrade(command: click.Command) -> None:
    # Every command — groups and leaves — renders help through AgentBricksContext, and every epilog
    # renders flush-left (AgentBricksGroup / AgentBricksCommand both mix in _FlushEpilog).
    command.context_class = AgentBricksContext
    if isinstance(command, click.Group):
        if not isinstance(command, AgentBricksGroup):
            command.__class__ = AgentBricksGroup
        for child in command.commands.values():
            _upgrade(child)
    else:
        if not isinstance(command, AgentBricksCommand):
            command.__class__ = AgentBricksCommand
    # Delegated leaves own their option and help contract, including `-o/--output`.
    if isinstance(command, AgentBricksPassthroughCommand):
        return
    # Accept `-o/--output` after any command or group name, unless it already defines the option.
    taken = {opt for param in command.params for opt in param.opts}
    if not taken & {"-o", "--output"}:
        command.params.append(_output_option())
