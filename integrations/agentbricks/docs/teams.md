# Run a team inside an invocation

A team lets an async parent delegate work to one or more agents in the same process.
The parent decides what to launch and what to publish. Child messages stay inside the team.
No additional HTTP requests, workspace resources or model dependencies are required.

## Start with Team

With the [editable SDK](../CONTRIBUTING.md#editable-install-cli--templates) installed,
save this as `review.py` and run `python review.py`. The same team handles a short
request directly and sends each line of a longer request to a fresh editor
(up to the default limit of 16 launches).

```python
import asyncio

from databricks_agentkit.teams import Team, TurnFinished


async def edit(ctx, turn):
    return turn.task.strip().capitalize()


async def answer(ctx, turn):
    lines = turn.task.splitlines()
    if len(lines) < 2:
        return turn.task
    editors = [await ctx.spawn("editor", line) for line in lines]
    results = {}
    for _ in editors:
        event = await ctx.wait(timeout=10)
        if not isinstance(event, TurnFinished) or event.status != "completed":
            raise RuntimeError("Line edit failed or timed out")
        results[event.agent] = event.result
    return "\n".join(results[editor] for editor in editors)


team = Team(
    main=lambda state: answer,
    personas={"editor": "Capitalize one line."},
    when_to_use={"editor": "Multi-line drafts"},
    default_runner=lambda state: edit,
)


async def demo():
    print(await team.run("Hello"))
    print(await team.run("first line\nsecond line"))


asyncio.run(demo())
```

```text
Hello
First line
Second line
```

In an async handler, use `await team.run(text, invocation=invocation)`. The main
runner receives the original text in `turn.task`. Its `ctx.prompt` lists the persona
names and hints. To prepend instructions, pass `main=Persona("Review drafts", factory)`.
The runner chooses how to use these instructions. Here the decision is plain Python.

- A factory takes a member's `MemberState` and returns an async runner. For a string
  persona, the child receives the string as its own `ctx.prompt`. Set `default_runner`
  explicitly unless the main factory implements `for_child()` to return a separate
  factory without main tools, instructions or history.
- Use `Persona(prompt="Check facts", runner=factory, when_to_use="Claims")` as a
  mapping value to select a different runner. Import `Persona` from
  `databricks_agentkit.teams`. A matching `when_to_use` entry on `Team` overrides
  the persona hint. Only the name and hint appear in the roster.
- Pass `state`, `communication` or `routes` to customize bindings, transport or peer
  access. Keep tools and credentials scoped to each runner. Only the trusted state
  provider receives the invocation. Each run returns the main result after cleanup.

## Use TeamRuntime for limits, recovery or inspecting outcomes

Run [the quote example](../examples/teams.py) from an editable install with
`python examples/teams.py`. The checker remembers the original quote for a second turn.
The parent waits for both a correlated reply and the second result. A second run tries to
send more input to a cancelled checker.

```text
Annual billing. Annual plan at $120 confirmed.
Cancelled. Further input rejected.
```

```python
from databricks_agentkit.teams import AgentContext, Persona, TeamRuntime, Turn, TurnFinished


async def worker(ctx: AgentContext, turn: Turn):
    return f"{ctx.prompt} {turn.task}"


async def parent(ctx: AgentContext, turn: Turn):
    child = await ctx.spawn("editor", turn.task or "")
    outcome = await ctx.wait(timeout=10)
    if (
        isinstance(outcome, TurnFinished)
        and outcome.agent == child
        and outcome.status == "completed"
    ):
        return outcome.result
    raise RuntimeError("No completed review")


runtime = TeamRuntime(personas={"editor": Persona("Review", lambda state: worker)})


async def run_review(text, invocation=None):
    async with runtime.open(invocation) as team:
        return await team.run(main=parent, prompt=text)
```

Inside an existing `@app.invoke` handler, pass the handler's invocation context to
`run_review` and return or emit the public result from the parent. Keep the handler's
credentials, approval decisions and event emitter out of child inputs. For local Python,
use `await run_review("section 4")`. The parent always runs and can finish without children.

## Route work

Import public types from `databricks_agentkit.teams`. All five context operations are async.

| Operation | Behavior |
| --- | --- |
| `spawn(persona, task)` | Parent only. Admit an assignment for a fresh instance of a registered persona. The returned `AgentRef` includes the initial turn ID. |
| `list_agents()` | Return live recipients visible to this caller. Two instances of one persona have distinct handles. |
| `send(target, body, in_reply_to=None)` | Enqueue a JSON value. A `Receipt` confirms acceptance. Supply the optional reply ID by keyword. |
| `wait(timeout=seconds)` | Take one queued event or yield capacity until an event or `Timeout`. Use zero to check without blocking. |
| `cancel(target)` | Parent only. Fence a child, interrupt its active work, discard late results and reject further sends. |

The main agent and each child can exchange messages by default. A sibling route requires
`routes=lambda sender, recipient: ...` on the runtime. For example,
`sender.persona == "editor" and recipient.persona == "researcher"` grants one direction.
Grant the return direction separately for replies. IDs in message bodies confer no authority.
A handle works only in the current attempt. Treat all in-process runners as trusted code.
Logical separation does not isolate files, credentials or Python globals.

Check both `event.sender == target` and `event.in_reply_to == receipt.id` for an
`Envelope` reply. A child can report progress and still fail. Collect each `TurnFinished`
by agent and turn ID. Its status is `completed`, `failed` or `cancelled`. Only completed
turns publish results. A failed child closes. The parent sees the failure status without
private exception details. For diagnostics, record the failing stage and member and turn
IDs inside your runners and hooks. Keep private inputs and exception text out of replies.

A timeout leaves work running. The timeout bounds the wait for an event. Before the
runner can resume, it must reacquire a slot, which can take longer. With one slot, a
child that waits for the parent while holding the slot can stall the run until its
deadline. Use `ctx.wait` for team events so other runners can make progress.

A runner receives the persona instructions as `ctx.prompt` and its assignment as
`turn.task`. Call `wait` between safe steps to handle incoming messages during a turn.
Remaining messages trigger serialized follow-ups with a fresh turn ID, `task=None` and
an ordered batch in `turn.messages`. The parent never starts a follow-up. The host can
inspect `team.outcomes` and `team.delivery_failures` after the run. Accepted messages
that could not be handed to the runner yield `DeliveryFailed` with the receipt ID.

## Configure limits and extensions

By default one invocation allows four concurrent runners including the parent, 16 launches,
64 follow-up turns, 256 messages and 64 outstanding messages per recipient. Configure
`max_concurrency`, `max_launches`, `max_followups`, `max_messages` and `max_inbox` on
`TeamRuntime`. Route, capacity and lifecycle violations raise `TeamError`. A message
that fails JSON serialization raises `TypeError`. A negative or nonfinite wait timeout
raises `ValueError`. The run deadline
(`timeout=300` seconds) raises `asyncio.TimeoutError`. Use cooperative async runners and
transports that propagate cancellation. Shutdown waits for their cleanup. The concurrency
limit applies to runners, so avoid starting extra model calls in detached tasks.

* A `Persona` factory receives `MemberState` once and returns an async runner reused across
  turns. Each member gets a new session ID and a history list for the runner to maintain.
  Memory is disabled by default. A trusted async `state(invocation, agent)` provider can
  supply isolated session and memory bindings. When a memory store is supplied without a
  scope, the runtime uses the member ID. The runner implements reads and writes.
* A `CommunicationBackend` implements async `send(envelope) -> Receipt` and
  `receive(recipient_id) -> Envelope`. Preserve the message ID and FIFO order. Reject
  failed sends explicitly. The runtime drives a single receiver per live inbox and calls
  optional async `close_member(recipient_id)` at shutdown. The default
  `InMemoryCommunication` has no retry or crash guarantee.
* A parent can supply `recovery` hooks. Awaited `before_turn(agent, turn, state)` records
  each child assignment before dispatch. `after_turn(outcome)` can commit reports before
  publication. A hook error fails the turn. Cancellation can interrupt either operation.
  Store stable work identifiers and persona revisions in the parent, reconcile unfinished
  effects, revalidate authority and reuse committed results when safe. The team does not
  restore inboxes, retry external writes or replay earlier attempts.
