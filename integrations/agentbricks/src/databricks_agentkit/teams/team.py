"""Run a roster of personas inside a single parent invocation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Protocol, runtime_checkable

from ._communication import CommunicationBackend
from ._runtime import TeamRuntime
from ._types import AgentContext, Persona, RoutePolicy, RunnerFactory, StateProvider, Turn


@runtime_checkable
class _ChildFactory(Protocol):
    def for_child(self) -> RunnerFactory: ...


class Team:
    """A reusable roster. Only the main agent decides whether to launch a child.

    Supply a runner factory for main, or a Persona to include main instructions.
    String personas use default_runner or the main factory's for_child() factory.
    Each typed Persona supplies its own runner and optional routing hint.
    """

    def __init__(
        self,
        *,
        main: Persona | RunnerFactory,
        personas: Mapping[str, str | Persona],
        when_to_use: Mapping[str, str] | None = None,
        default_runner: RunnerFactory | None = None,
        state: StateProvider | None = None,
        communication: CommunicationBackend | None = None,
        routes: RoutePolicy | None = None,
    ) -> None:
        hints = when_to_use or {}
        if hints.keys() - personas.keys():
            raise ValueError("Each when_to_use key must name a registered persona")

        assistant = main if isinstance(main, Persona) else Persona("", main)
        members: dict[str, Persona] = {}
        roster = []
        for name, spec in personas.items():
            if not name or name == "main" or name != name.strip() or len(name.splitlines()) > 1:
                raise ValueError("Persona names must be nonempty, single-line and cannot be 'main'")
            if isinstance(spec, str):
                if default_runner is None:
                    # Never reuse a main runner that might carry privileged tools.
                    if not isinstance(assistant.runner, _ChildFactory):
                        raise ValueError(
                            "String personas require default_runner or main.for_child()"
                        )
                    default_runner = assistant.runner.for_child()
                spec = Persona(spec, default_runner)
            members[name] = spec
            hint = hints.get(name, spec.when_to_use)
            roster.append(f"- {name}: {hint}" if hint else f"- {name}")

        self._main = assistant.runner
        main_prompt = assistant.prompt
        if roster:
            instructions = "Delegate only when useful. Available personas:\n" + "\n".join(roster)
            main_prompt = f"{main_prompt}\n\n{instructions}" if main_prompt else instructions
        self._runtime = TeamRuntime(
            personas=members,
            main_prompt=main_prompt,
            state=state,
            communication=communication,
            routes=routes,
        )

    async def _run_main(self, ctx: AgentContext, turn: Turn) -> Any:
        runner = self._main(ctx.state)
        return await runner(ctx, turn)

    async def run(self, prompt: str, *, invocation: Any = None) -> Any:
        """Start main in a fresh run and return its result after all children stop."""
        async with self._runtime.open(invocation) as run:
            return await run.run(main=self._run_main, prompt=prompt)
