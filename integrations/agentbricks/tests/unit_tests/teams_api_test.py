"""Exercise Team through public contracts without a framework or workspace."""

import asyncio

import pytest

from databricks_agentkit.teams import (
    Envelope,
    InMemoryCommunication,
    MemberState,
    Persona,
    Team,
    TeamError,
    TeamRuntime,
    TurnFinished,
)


@pytest.mark.asyncio
async def test_main_can_finish_alone_and_reuse_the_team_concurrently() -> None:
    sessions = set()

    def assistant(state):
        async def run(ctx, turn):
            assert ctx.me == ctx.main
            assert ctx.state is state
            assert not state.history
            state.history.append(turn.task)
            sessions.add(state.session_id)
            assert await ctx.list_agents() == []
            assert ctx.prompt.startswith("Answer directly")
            assert "editor" in ctx.prompt and "Only for drafts" in ctx.prompt
            assert "private instruction" not in ctx.prompt
            return turn.task

        return run

    def unused(state):
        pytest.fail("Declaring a persona must not instantiate it")

    team = Team(
        main=Persona("Answer directly", assistant),
        personas={"editor": Persona("private instruction", unused, when_to_use="Only for drafts")},
    )
    assert await asyncio.gather(team.run("one"), team.run("two")) == ["one", "two"]
    assert len(sessions) == 2


@pytest.mark.asyncio
async def test_string_personas_use_child_factory_with_private_sessions() -> None:
    sessions = set()

    class Assistant:
        def __call__(self, state):
            async def main(ctx, turn):
                assert ctx.me == ctx.main
                assert "researcher" in ctx.prompt and "Look up facts" in ctx.prompt
                assert "child only" not in ctx.prompt
                state.history.append("main only")
                sessions.add(state.session_id)
                children = [await ctx.spawn("researcher", task) for task in ("A", "B")]
                results = [await ctx.wait(timeout=1) for _ in children]
                for child, task in zip(children, ("A", "B"), strict=True):
                    assert TurnFinished(child, child.turn_id, "completed", [task]) in results
                assert state.history == ["main only"]
                return "combined"

            return main

        def for_child(self):
            return child_factory

    def child_factory(state):
        async def child(ctx, turn):
            assert ctx.prompt == "child only"
            assert not state.history
            sessions.add(state.session_id)
            state.history.append(turn.task)
            with pytest.raises(TeamError, match="Only"):
                await ctx.spawn("researcher", "nested")
            return state.history

        return child

    team = Team(
        main=Assistant(),
        personas={"researcher": "child only"},
        when_to_use={"researcher": "Look up facts"},
    )
    assert await team.run("investigate") == "combined"
    assert len(sessions) == 3


@pytest.mark.asyncio
async def test_explicit_runner_and_typed_persona_exchange_one_authorized_message() -> None:
    host = object()
    sent = []

    class Transport(InMemoryCommunication):
        async def send(self, envelope):
            sent.append(envelope)
            return await super().send(envelope)

    async def state(invocation, agent):
        assert invocation is host
        return MemberState(session_id=agent.id)

    async def reader(ctx, turn):
        assert ctx.prompt == "Read"
        reviewer = next(a for a in await ctx.list_agents() if a.persona == "reviewer")
        await ctx.send(reviewer, "notes")
        return "read"

    async def reviewer(ctx, turn):
        assert ctx.prompt == "Check"
        assert ctx.state.session_id == ctx.me.id
        assert await ctx.list_agents() == [ctx.main]
        message = await ctx.wait(timeout=1)
        assert isinstance(message, Envelope)
        return message.body

    async def main(ctx, turn):
        assert ctx.prompt.count("reviewer") == 1
        assert "After reading" in ctx.prompt and "Old hint" not in ctx.prompt
        first = await ctx.spawn("reviewer", "verify")
        second = await ctx.spawn("reader", "read")
        results = [await ctx.wait(timeout=1) for _ in range(2)]
        assert TurnFinished(first, first.turn_id, "completed", "notes") in results
        assert TurnFinished(second, second.turn_id, "completed", "read") in results
        return first

    team = Team(
        main=lambda state: main,
        personas={
            "reader": "Read",
            "reviewer": Persona("Check", lambda state: reviewer, "Old hint"),
        },
        default_runner=lambda state: reader,
        when_to_use={"reviewer": "After reading"},
        communication=Transport(),
        state=state,
        routes=lambda sender, target: sender.persona == "reader" and target.persona == "reviewer",
    )
    result = await team.run("go", invocation=host)
    assert len(sent) == 1 and sent[0].recipient == result


@pytest.mark.asyncio
async def test_empty_roster_preserves_main_instructions_and_runtime_default() -> None:
    async def main(ctx, turn):
        return ctx.prompt

    team = Team(main=Persona("Help", lambda state: main), personas={})
    assert await team.run("hello") == "Help"
    async with TeamRuntime(personas={}).open() as run:
        assert await run.run(main=main, prompt="hello") == ""


def test_string_personas_cannot_implicitly_reuse_a_custom_main() -> None:
    def factory(state):
        pytest.fail("Unexpected runner creation")

    with pytest.raises(ValueError, match="default_runner"):
        Team(main=Persona("Private tools", factory), personas={"reader": "Read"})
    with pytest.raises(ValueError, match="when_to_use"):
        Team(main=factory, personas={}, when_to_use={"typo": "unused"})


@pytest.mark.parametrize("name", ["", "main", "  ", "one\ntwo"])
def test_invalid_persona_names(name) -> None:
    def factory(state):
        pytest.fail("Unexpected runner creation")

    with pytest.raises(ValueError, match="Persona names"):
        Team(main=factory, personas={name: Persona("read", factory)})
