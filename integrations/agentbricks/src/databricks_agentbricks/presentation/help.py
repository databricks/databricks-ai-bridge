"""Discover the Agent Bricks CLI command tree and render help for nested commands."""

from __future__ import annotations

import re
from collections.abc import Iterator

import click

from databricks_agentbricks.presentation.group import apply_group_class, dim

CommandPath = tuple[str, ...]

# Root commands grouped by intent, so the top-level `agentbricks --help` reads as a workflow instead of a
# flat alphabetical dump. Ordered SETUP → DEVELOP → SHIP, matching the
# getting-started path. Any command missing here still lists under "Other commands" (see
# `_group.AgentBricksGroup`).
_COMMAND_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("SETUP", ("login", "logout", "init", "doctor")),
    ("DEVELOP", ("dev", "tools", "memory", "sessions", "tracing", "eval")),
    ("SHIP", ("deploy", "deployments")),
    ("EXPERIMENTAL", ("experimental",)),
)

# Each example is either a bare command, or a (command, comment) pair. The comment is a short gloss
# rendered beside/above the command so a first-time reader can tell what each example does without
# running it. See `_example_epilog` for how comments are laid out.
Example = str | tuple[str, str]

_EXAMPLES: dict[CommandPath, tuple[Example, ...]] = {
    (): (
        ("agentbricks login --profile my-workspace", "authenticate and save a default profile"),
        ("agentbricks init my-agent", "scaffold a new agent project"),
        ("cd my-agent", "enter the project directory"),
        ("agentbricks dev", "run the agent locally with a chat UI"),
        ("agentbricks deploy", "deploy the agent to Databricks Apps"),
    ),
    ("login",): (("agentbricks login --profile my-workspace", "save a profile as your default"),),
    ("logout",): (("agentbricks logout", "forget the saved default profile"),),
    ("init",): (
        ("agentbricks init my-agent", "scaffold a new agent project"),
        (
            "agentbricks init --name billing-bot billing-support-agent",
            "scaffold it and record a deployment name of up to 17 characters",
        ),
        (
            "agentbricks init --framework langgraph --existing .",
            "prepare a coding-agent migration bundle for an existing agent",
        ),
    ),
    ("doctor",): (
        ("agentbricks doctor .", "check an existing repository's Agent Bricks onboarding"),
    ),
    ("dev",): (
        ("agentbricks dev", "run the agent locally with a chat UI"),
        ("agentbricks dev --app-port 8002", "run a second agent alongside it"),
    ),
    ("eval",): (
        (
            "agentbricks eval --data eval.jsonl --predict agent.eval:predict --scorer agent.eval:matches",
            "evaluate project code against a local dataset",
        ),
        (
            "agentbricks eval validate --data eval.jsonl",
            "check dataset shape without running the agent",
        ),
        ("agentbricks eval traces --help", "inspect or score saved traces"),
    ),
    ("eval", "validate"): (
        ("agentbricks eval validate --data eval.jsonl", "validate records without MLflow access"),
    ),
    ("eval", "traces"): (
        ("agentbricks eval traces search --experiment-id <id> --run-id <id>", "find saved traces"),
        (
            "agentbricks eval traces evaluate-local --experiment-id <id> --run-id <id> --scorer agent.eval:matches",
            "score saved traces without rerunning the predictor",
        ),
    ),
    ("eval", "traces", "search"): (
        ("agentbricks eval traces search --experiment-id <id>", "list recent traces"),
        (
            "agentbricks eval traces search --experiment-id <id> --run-id <id> --output json",
            "traces from one evaluation run, as JSON",
        ),
        (
            "agentbricks eval traces search --experiment-id <id> --filter-string \"status = 'ERROR'\"",
            "only failed traces",
        ),
        (
            "agentbricks --profile my-workspace eval traces --warehouse <id> search --experiment-id <id>",
            "Unity Catalog-backed experiment",
        ),
    ),
    ("eval", "traces", "get"): (
        ("agentbricks eval traces get --trace-id <id>", "print the whole trace"),
        (
            'agentbricks eval traces get --trace-id <id> --extract-fields "info.trace_id,info.assessments.*"',
            "print selected fields",
        ),
    ),
    ("eval", "traces", "evaluate"): (
        (
            "agentbricks eval traces evaluate --experiment-id <id> --trace-ids <id>,<id> --scorers Correctness,Safety",
            "score with built-in judges",
        ),
        (
            "agentbricks eval traces evaluate --experiment-id <id> --trace-ids <id> --scorers my_judge",
            "score with a registered judge",
        ),
    ),
    ("eval", "traces", "log-feedback"): (
        (
            'agentbricks eval traces log-feedback --trace-id <id> --name relevance --value 0.9 --rationale "On topic"',
            "record a score",
        ),
        (
            "agentbricks eval traces log-feedback --trace-id <id> --name quality --value good --source-type HUMAN",
            "record a reviewer's label",
        ),
    ),
    ("eval", "traces", "log-expectation"): (
        (
            "agentbricks eval traces log-expectation --trace-id <id> --name expected_answer --value Paris",
            "record the expected answer",
        ),
    ),
    ("eval", "traces", "evaluate-local"): (
        (
            "agentbricks eval traces evaluate-local --experiment-id <id> --run-id <id> --scorer agent.eval:matches",
            "score traces from an MLflow run",
        ),
    ),
    ("eval", "scorers"): (
        ("agentbricks eval scorers list --builtin", "discover built-in MLflow scorers"),
        (
            'agentbricks eval scorers register-llm-judge --name polite --instructions "Is {{ outputs }} polite? Answer yes or no." --experiment-id <id>',
            "register an LLM judge",
        ),
    ),
    ("eval", "scorers", "list"): (
        ("agentbricks eval scorers list --builtin", "built-in scorers"),
        (
            "agentbricks eval scorers list --experiment-id <id>",
            "scorers registered in an experiment",
        ),
    ),
    ("eval", "scorers", "register-llm-judge"): (
        (
            'agentbricks eval scorers register-llm-judge --name polite --instructions "Is {{ outputs }} polite? Answer yes or no." --experiment-id <id>',
            "register a judge with the default model",
        ),
        (
            'agentbricks eval scorers register-llm-judge --name on_topic --instructions "Does {{ outputs }} answer {{ inputs }}?" --model databricks --experiment-id <id>',
            "register a judge with a chosen model",
        ),
    ),
    ("eval", "datasets", "list"): (
        ("agentbricks eval datasets list --experiment-id <id>", "datasets in an experiment"),
        (
            "agentbricks eval datasets list --experiment-id <id> --filter-string \"name LIKE 'qa_%'\"",
            "datasets whose names start with qa_",
        ),
    ),
    ("eval", "datasets"): (
        ("agentbricks eval datasets list --experiment-id <id>", "list evaluation datasets"),
        (
            "agentbricks eval datasets create-from-traces --name support --experiment-id <id> --run-id <id>",
            "create a dataset from saved traces",
        ),
    ),
    ("eval", "datasets", "create-from-traces"): (
        (
            "agentbricks eval datasets create-from-traces --name support --experiment-id <id> --run-id <id>",
            "create a dataset from saved traces",
        ),
    ),
    ("eval", "datasets", "export-traces"): (
        (
            "agentbricks eval datasets export-traces --experiment-id <id> --trace-id <id> --output-file eval.jsonl",
            "export inputs for manual expectation curation",
        ),
    ),
    ("eval", "compare"): (
        (
            "agentbricks eval compare --baseline-run-id <id> --candidate-run-id <id> --metric accuracy --direction higher --max-regression 0.05",
            "compare runs and enforce a regression gate",
        ),
    ),
    ("memory",): (
        ("agentbricks memory stores create --display-name agent-memory", "create a memory store"),
        ("agentbricks memory bind agent-memory", "bind it to the agent (wired in on dev / deploy)"),
        (
            "agentbricks memory entries create --store <store> --actor-id alice "
            '--path /preferences/style.md --content "Terse, code first."',
            "add a memory entry for an actor (--store takes the store id)",
        ),
        (
            'agentbricks memory entries search --store <store> --actor-id alice --query "style"',
            "search an actor's entries",
        ),
    ),
    ("memory", "bind"): (
        ("agentbricks memory bind agent-memory --source .", "declare a memory store in agent.toml"),
    ),
    ("memory", "unbind"): (
        ("agentbricks memory unbind --source .", "remove the memory store binding from agent.toml"),
    ),
    ("memory", "stores"): (("agentbricks memory stores list", "list managed memory stores"),),
    ("memory", "stores", "create"): (
        ("agentbricks memory stores create --display-name agent-memory", "create a memory store"),
    ),
    ("memory", "stores", "list"): (
        ("agentbricks memory stores list", "list managed memory stores"),
        ("agentbricks memory stores list --name agent-memory", "find stores by part of the name"),
    ),
    ("memory", "stores", "get"): (
        ("agentbricks memory stores get <store>", "show one store's details"),
        ("agentbricks memory stores get agent-memory", "look up by the name in agent.toml"),
    ),
    ("memory", "stores", "update"): (
        ('agentbricks memory stores update <store> --description "Agent memory"', "edit a store"),
    ),
    ("memory", "stores", "permissions"): (
        ("agentbricks memory stores permissions get <store-id>", "show your own effective access"),
        (
            "agentbricks memory stores permissions list <store-id> --all",
            "list every explicit grant",
        ),
    ),
    ("memory", "stores", "permissions", "get"): (
        ("agentbricks memory stores permissions get <store-id>", "show your own effective access"),
    ),
    ("memory", "stores", "permissions", "list"): (
        (
            "agentbricks memory stores permissions list <store-id> --all",
            "list every explicit grant",
        ),
    ),
    ("memory", "stores", "permissions", "grant"): (
        (
            "agentbricks memory stores permissions grant <store-id> --user teammate@example.com --permission READ",
            "grant a user read access",
        ),
    ),
    ("memory", "stores", "permissions", "revoke"): (
        (
            "agentbricks memory stores permissions revoke <store-id> --service-principal <application-id>",
            "revoke both READ and WRITE grants after confirmation",
        ),
    ),
    ("memory", "stores", "delete"): (
        ("agentbricks memory stores delete <store>", "delete a store"),
    ),
    ("memory", "entries"): (
        (
            "agentbricks memory entries list --store <store> --actor-id alice",
            "list an actor's entries",
        ),
    ),
    ("memory", "entries", "create"): (
        (
            "agentbricks memory entries create --store <store> --actor-id alice "
            '--path /preferences/style.md --content "Terse, code first."',
            "add a memory entry for an actor",
        ),
    ),
    ("memory", "entries", "get"): (
        ("agentbricks memory entries get --store <store> <entry>", "show one entry"),
    ),
    ("memory", "entries", "list"): (
        (
            "agentbricks memory entries list --store <store> --actor-id alice",
            "list an actor's entries",
        ),
    ),
    ("memory", "entries", "search"): (
        (
            'agentbricks memory entries search --store <store> --actor-id alice --query "style"',
            "search an actor's entries",
        ),
    ),
    ("memory", "entries", "update"): (
        (
            'agentbricks memory entries update --store <store> <entry> --content "Concise"',
            "edit an entry",
        ),
    ),
    ("memory", "entries", "delete"): (
        ("agentbricks memory entries delete --store <store> <entry>", "delete an entry"),
    ),
    ("memory", "changes"): (
        ("agentbricks memory changes list --store <store>", "list memory write history"),
        ("agentbricks memory changes get <change-id> --store <store>", "inspect entry versions"),
    ),
    ("memory", "changes", "list"): (
        (
            "agentbricks memory changes list --store <store> --actor-id alice "
            "--source-type dreamer --path /preferences/",
            "filter change metadata",
        ),
        (
            "agentbricks memory changes list --store <store> --memory-entry-id <entry-id>",
            "list one entry's version history",
        ),
    ),
    ("memory", "changes", "get"): (
        (
            "agentbricks -o json memory changes get <change-id> --store <store>",
            "read a change's entry versions and predecessor links",
        ),
        (
            "agentbricks memory changes get <change-id> --store <store>",
            "see what the change did to each entry",
        ),
    ),
    ("memory", "pipeline"): (
        (
            "agentbricks memory pipeline create --memory-store agent-memory "
            "--session-store agent-sessions "
            "--model system.ai.gpt-5-6-sol",
            "create a cross-session memory pipeline",
        ),
        ("agentbricks memory pipeline list", "list memory pipelines"),
    ),
    ("memory", "pipeline", "create"): (
        (
            "agentbricks memory pipeline create --memory-store agent-memory "
            "--session-store agent-sessions "
            "--model system.ai.gpt-5-6-sol",
            "create a memory pipeline",
        ),
        (
            "agentbricks memory pipeline create --memory-store agent-memory "
            "--session-store agent-sessions --trigger scheduled",
            "run it automatically about every 24 hours",
        ),
    ),
    ("memory", "pipeline", "list"): (
        ("agentbricks memory pipeline list", "list memory pipelines"),
    ),
    ("memory", "pipeline", "get"): (
        ("agentbricks memory pipeline get <pipeline>", "show one memory pipeline"),
    ),
    ("memory", "pipeline", "update"): (
        (
            "agentbricks memory pipeline update <pipeline> "
            "--instructions @/path/to/instructions.md --model system.ai.gpt-5-6-sol",
            "edit a memory pipeline",
        ),
    ),
    ("memory", "pipeline", "delete"): (
        ("agentbricks memory pipeline delete <pipeline>", "delete a memory pipeline"),
    ),
    ("memory", "pipeline", "pause"): (
        ("agentbricks memory pipeline pause <pipeline>", "pause scheduled runs"),
    ),
    ("memory", "pipeline", "resume"): (
        ("agentbricks memory pipeline resume <pipeline>", "enable scheduled runs"),
    ),
    ("memory", "pipeline", "run"): (
        ("agentbricks memory pipeline run <pipeline>", "start a Dreamer run"),
    ),
    ("memory", "pipeline", "runs"): (
        ("agentbricks memory pipeline runs list <pipeline> --page-size 50", "list recorded runs"),
        (
            "agentbricks memory pipeline runs get memory-pipelines/<pipeline>/runs/<run-id>",
            "get run details through the memory pipeline API",
        ),
    ),
    ("memory", "pipeline", "runs", "get"): (
        (
            "agentbricks memory pipeline runs get memory-pipelines/<pipeline>/runs/<run-id>",
            "get run details through the memory pipeline API",
        ),
    ),
    ("memory", "pipeline", "runs", "list"): (
        ("agentbricks memory pipeline runs list <pipeline> --page-size 50", "list recorded runs"),
    ),
    ("sessions",): (
        ("agentbricks sessions stores create --name agent-sessions", "create a session store"),
        (
            "agentbricks sessions bind agent-sessions",
            "bind it to the agent (wired in on dev / deploy)",
        ),
        (
            "agentbricks sessions create --store agent-sessions --actor-id alice",
            "start a session for an actor",
        ),
        (
            "agentbricks sessions items append --store agent-sessions --session-id <session-id> "
            '--data \'{"role":"user","content":"Hello"}\'',
            "append an item to the session",
        ),
        (
            "agentbricks sessions items list --store agent-sessions --session-id <session-id>",
            "list the session's items",
        ),
    ),
    ("sessions", "bind"): (
        (
            "agentbricks sessions bind agent-sessions --source .",
            "declare a session store in agent.toml",
        ),
    ),
    ("sessions", "unbind"): (
        (
            "agentbricks sessions unbind --source .",
            "remove the session store binding from agent.toml",
        ),
    ),
    ("sessions", "stores"): (("agentbricks sessions stores list", "list managed session stores"),),
    ("sessions", "stores", "create"): (
        ("agentbricks sessions stores create --name agent-sessions", "create a session store"),
    ),
    ("sessions", "stores", "list"): (
        ("agentbricks sessions stores list", "list managed session stores"),
        (
            "agentbricks sessions stores list --name agent-sessions",
            "find stores by part of the name",
        ),
    ),
    ("sessions", "stores", "get"): (
        ("agentbricks sessions stores get agent-sessions", "show one store's details"),
    ),
    ("sessions", "stores", "update"): (
        (
            'agentbricks sessions stores update agent-sessions --description "Agent sessions"',
            "edit a store",
        ),
    ),
    ("sessions", "stores", "permissions"): (
        (
            "agentbricks sessions stores permissions get agent-sessions",
            "show your own effective access",
        ),
        (
            "agentbricks sessions stores permissions list agent-sessions --all",
            "list every explicit grant",
        ),
    ),
    ("sessions", "stores", "permissions", "get"): (
        (
            "agentbricks sessions stores permissions get agent-sessions",
            "show your own effective access",
        ),
    ),
    ("sessions", "stores", "permissions", "list"): (
        (
            "agentbricks sessions stores permissions list agent-sessions --all",
            "list every explicit grant",
        ),
    ),
    ("sessions", "stores", "permissions", "grant"): (
        (
            "agentbricks sessions stores permissions grant agent-sessions --user teammate@example.com --permission READ",
            "grant a user read access",
        ),
    ),
    ("sessions", "stores", "permissions", "revoke"): (
        (
            "agentbricks sessions stores permissions revoke agent-sessions --service-principal <application-id>",
            "revoke both READ and WRITE grants after confirmation",
        ),
    ),
    ("sessions", "stores", "delete"): (
        ("agentbricks sessions stores delete agent-sessions", "delete a store"),
    ),
    ("sessions", "items"): (
        (
            "agentbricks sessions items list --store agent-sessions --session-id <session-id>",
            "list a session's items",
        ),
    ),
    ("sessions", "items", "list"): (
        (
            "agentbricks sessions items list --store agent-sessions --session-id <session-id>",
            "list a session's items",
        ),
    ),
    ("sessions", "items", "append"): (
        (
            "agentbricks sessions items append --store agent-sessions --session-id <session-id> "
            '--data \'{"role":"user","content":"Hello"}\'',
            "append an item to a session",
        ),
    ),
    ("sessions", "items", "pop"): (
        (
            "agentbricks sessions items pop --store agent-sessions --session-id <session-id>",
            "remove the last item",
        ),
    ),
    ("sessions", "items", "clear"): (
        (
            "agentbricks sessions items clear --store agent-sessions --session-id <session-id>",
            "remove all items",
        ),
    ),
    ("sessions", "create"): (
        (
            "agentbricks sessions create --store agent-sessions --actor-id alice",
            "start a new session",
        ),
    ),
    ("sessions", "list"): (
        ("agentbricks sessions list --store agent-sessions", "list sessions in a store"),
    ),
    ("sessions", "get"): (
        ("agentbricks sessions get <session-id> --store agent-sessions", "show one session"),
    ),
    ("sessions", "update"): (
        (
            "agentbricks sessions update <session-id> --store agent-sessions "
            '--metadata \'{"status":"reviewed"}\'',
            "edit a session's metadata",
        ),
    ),
    ("sessions", "delete"): (
        ("agentbricks sessions delete <session-id> --store agent-sessions", "delete a session"),
    ),
    ("sessions", "fork"): (
        (
            "agentbricks sessions fork --store agent-sessions --source-session-id <session-id> "
            "--actor-id alice",
            "copy a session into a new one",
        ),
    ),
    ("tracing",): (
        (
            "agentbricks tracing bind --experiment-name /Shared/agentbricks_traces/my-agent",
            "bind tracing to an experiment by name",
        ),
        ("agentbricks tracing bind --experiment-id 12345", "or by experiment id"),
        ("agentbricks tracing unbind", "turn tracing off"),
    ),
    ("tracing", "bind"): (
        (
            "agentbricks tracing bind --experiment-name /Shared/agentbricks_traces/my-agent",
            "trace to a specific experiment by name",
        ),
        ("agentbricks tracing bind --experiment-id 12345", "or by experiment id"),
    ),
    ("tracing", "unbind"): (("agentbricks tracing unbind", "turn tracing off"),),
    ("experimental",): (
        (
            "agentbricks experimental models status",
            "the model behind each of the agent's LLM calls",
        ),
        ("agentbricks experimental prompts list", "the prompts the agent loads"),
    ),
    ("experimental", "models"): (
        (
            "agentbricks experimental models bind main.my_agent.llm --default system.ai.claude-sonnet-5-5",
            "call a model service you own (deploy creates it)",
        ),
        (
            "agentbricks experimental models upgrade -c claude-haiku-4-5 --predict agent.eval:predict "
            "--train-data agent.eval:TRAIN --val-data agent.eval:VAL --scorer agent.eval:SCORERS",
            "search models (and prompts) on your eval set, as a Databricks job",
        ),
        ("agentbricks experimental models status", "check on the job and see its recommendation"),
        ("agentbricks experimental models apply", "apply the recommendation"),
        ("agentbricks experimental models rollback", "undo the last apply or set"),
    ),
    ("experimental", "models", "bind"): (
        (
            "agentbricks experimental models bind main.my_agent.llm --default system.ai.claude-sonnet-5-5",
            "declare the agent's model service in agent.toml",
        ),
        (
            "agentbricks experimental models bind main.my_agent.router_llm --role router "
            "--default system.ai.claude-haiku-4-5",
            "one service per LLM call in a compound agent",
        ),
    ),
    ("experimental", "models", "unbind"): (
        ("agentbricks experimental models unbind", "remove the agent's only binding"),
        ("agentbricks experimental models unbind --role router", "remove one role's binding"),
    ),
    ("experimental", "prompts"): (
        (
            "agentbricks experimental prompts bind main.my_agent.writer",
            "declare a Prompt Registry prompt the agent loads",
        ),
        ("agentbricks experimental prompts list", "bound prompts and their @production versions"),
    ),
    ("experimental", "prompts", "bind"): (
        (
            "agentbricks experimental prompts bind main.my_agent.writer",
            "declare a Prompt Registry prompt the agent loads",
        ),
        (
            "agentbricks experimental prompts bind main.my_agent.v2_writer --key writer",
            "bind it under a different key",
        ),
    ),
    ("experimental", "prompts", "unbind"): (
        ("agentbricks experimental prompts unbind writer", "remove a prompt binding"),
    ),
    ("experimental", "prompts", "list"): (
        ("agentbricks experimental prompts list", "bound prompts and their @production versions"),
    ),
    ("experimental", "models", "list"): (
        ("agentbricks experimental models list", "models you can route a service to"),
    ),
    ("experimental", "models", "status"): (
        ("agentbricks experimental models status", "each role's model and the latest run"),
    ),
    ("experimental", "models", "upgrade"): (
        (
            "agentbricks experimental models upgrade -c router=claude-haiku-4-5,gpt-5-4-nano "
            "-c writer=claude-haiku-4-5 --prompt prompts:/main.my_agent.writer@production "
            "--predict agent.eval:predict --train-data agent.eval:TRAIN "
            "--val-data agent.eval:VAL --scorer agent.eval:SCORERS",
            "search every role's model and a prompt together",
        ),
        (
            "agentbricks experimental models upgrade -c claude-haiku-4-5 --predict agent.eval:predict "
            "--train-data agent.eval:TRAIN --val-data agent.eval:VAL --scorer agent.eval:SCORERS "
            "--apply ask",
            "wait for the result and confirm before applying it",
        ),
        (
            "agentbricks experimental models upgrade -c claude-haiku-4-5 --predict agent.eval:predict "
            "--train-data agent.eval:TRAIN --val-data agent.eval:VAL --scorer agent.eval:SCORERS "
            "--run-on local",
            "run the search in this process instead of a job",
        ),
    ),
    ("experimental", "models", "apply"): (
        ("agentbricks experimental models apply", "promote every model and prompt that won"),
    ),
    ("experimental", "models", "set"): (
        (
            "agentbricks experimental models set system.ai.claude-haiku-4-5",
            "switch the model by name",
        ),
        (
            "agentbricks experimental models set claude-haiku-4-5 --role router",
            "switch one role's model",
        ),
    ),
    ("experimental", "models", "rollback"): (
        ("agentbricks experimental models rollback", "undo the last apply: its models and prompts"),
        (
            "agentbricks experimental models rollback --role router",
            "undo one role's last model switch",
        ),
    ),
    ("tracing", "list"): (
        (
            "agentbricks tracing list --experiment-name /Shared/agentbricks_traces/my-agent",
            "list a specific experiment's traces",
        ),
        ("agentbricks tracing list --experiment-id 12345", "or by experiment id"),
    ),
    ("tracing", "get"): (("agentbricks tracing get <trace-id>", "show one trace"),),
    ("deploy",): (
        ("agentbricks deploy my-agent", "deploy the agent"),
        ("agentbricks deploy my-agent --instances 2", "deploy with two instances"),
        ("agentbricks deploy my-agent --no-wait", "start in the background, then wait"),
    ),
    ("deployments",): (("agentbricks deployments list", "list agent deployments"),),
    ("deployments", "list"): (("agentbricks deployments list", "list agent deployments"),),
    ("deployments", "get"): (
        ("agentbricks deployments get agent-bricks-my-agent", "show one deployment"),
    ),
    ("deployments", "wait"): (
        ("agentbricks deployments wait", "wait for this project's deployment"),
        ("agentbricks deployments wait agent-bricks-my-agent", "wait for a named deployment"),
    ),
    ("deployments", "logs"): (
        ("agentbricks deployments logs agent-bricks-my-agent", "stream a deployment's logs"),
    ),
    ("deployments", "start"): (
        ("agentbricks deployments start agent-bricks-my-agent", "start a deployment"),
    ),
    ("deployments", "stop"): (
        ("agentbricks deployments stop agent-bricks-my-agent", "stop a deployment"),
    ),
    ("deployments", "delete"): (
        ("agentbricks deployments delete agent-bricks-my-agent", "delete a deployment"),
        (
            "agentbricks deployments delete agent-bricks-my-agent --delete-source",
            "delete a deployment and its uploaded source folder",
        ),
    ),
    ("endpoint",): (
        (
            "agentbricks endpoint invoke agent-bricks-my-agent --path /api/invocations "
            "--json "
            '\'{"id":"00000000-0000-4000-8000-000000000001",'
            '"session_id":"support-case-123",'
            '"input":[{"role":"user","content":"Hello"}]}\'',
            "invoke a deployed HTTP agent",
        ),
    ),
    ("endpoint", "invoke"): (
        (
            "agentbricks endpoint invoke agent-bricks-my-agent --path /api/invocations "
            "--json "
            '\'{"id":"00000000-0000-4000-8000-000000000001",'
            '"session_id":"support-case-123",'
            '"input":[{"role":"user","content":"Hello"}]}\'',
            "invoke a deployed HTTP agent",
        ),
        (
            "agentbricks endpoint invoke --url http://localhost:8000 --path /custom/run "
            '--json \'{"input":"hello"}\'',
            "invoke a local or arbitrary HTTP server",
        ),
    ),
    ("endpoint", "loadtest"): (
        (
            "agentbricks endpoint loadtest agent-bricks-my-agent --path /api/invocations "
            "--requests requests.json --concurrency 5 --max-duration 60 --max-requests 200 "
            "--report-dir results/loadtest --save-responses responses.json",
            "load test with Locust and optionally save all successful responses",
        ),
    ),
    ("tools",): (
        ("agentbricks tools add --help", "see all tool types you can add"),
        ("agentbricks tools add sandbox", "add a sandbox tool"),
        ("agentbricks tools add mcp system.ai.web_search", "add a managed MCP tool"),
        ("agentbricks tools remove mcp system.ai.web_search", "remove a tool binding"),
        ("agentbricks tools list", "browse available integrations to add"),
    ),
    ("tools", "add"): (
        ("agentbricks tools add sandbox", "add a sandbox tool"),
        ("agentbricks tools add mcp system.ai.web_search", "add a managed MCP tool"),
        (
            "agentbricks tools add uc-function catalog.schema.lookup_ticket",
            "add a UC function tool",
        ),
        ("agentbricks tools add genie-one", "add workspace-wide Genie One tools"),
        ("agentbricks tools add genie-agent SPACE_ID", "add tools for one Genie Space"),
    ),
    ("tools", "add", "sandbox"): (
        ("agentbricks tools add sandbox", "add a sandbox tool that runs as the calling user"),
        (
            "agentbricks tools add sandbox --auth app",
            "run sandbox code as the App service principal",
        ),
    ),
    ("tools", "add", "mcp"): (
        ("agentbricks tools add mcp system.ai.web_search", "add a managed MCP tool"),
    ),
    ("tools", "add", "uc-function"): (
        (
            "agentbricks tools add uc-function catalog.schema.lookup_ticket",
            "add a UC function tool",
        ),
    ),
    ("tools", "remove"): (
        ("agentbricks tools remove mcp system.ai.web_search", "remove an MCP tool by service"),
        ("agentbricks tools remove web_search", "remove a tool by id"),
    ),
    ("tools", "list"): (
        ("agentbricks tools list", "browse built-in recipes and system.ai MCP Services"),
        ("agentbricks tools list --kind mcp", "discover MCP Services in system.ai"),
        (
            "agentbricks tools list --kind mcp --schema main.tools",
            "replace the default MCP schema",
        ),
        ("agentbricks tools list --kind sandbox", "show the local recipe without authentication"),
        ("agentbricks tools list --kind genie-one", "show the Genie One add recipe"),
        ("agentbricks tools list --kind genie-agent", "show the Genie Agent add recipe"),
    ),
}

# Longest command we align an inline `# comment` after. Past this, a group's comments would be
# pushed so far right they wrap or scroll off, so we stack the comment on the line above instead.
_INLINE_COMMENT_MAX = 46

# Where to send a reader who wants more than the help text — best-practice CLI help links out to
# docs and a support/issues path. Shown only on the root `agentbricks --help`, so subcommand help stays
# uncluttered.
_DOCS_URL = "https://github.com/databricks/databricks-ai-bridge/tree/main/integrations/agentbricks"
_ISSUES_URL = "https://github.com/databricks/databricks-ai-bridge/issues"

# Short, one-line descriptors for the root command list. Click renders that list as a scannable
# index and truncates a long first docstring line with `…`; a curated `short_help` keeps each row
# crisp while the command's own `--help` page still shows its full docstring. Keep these under ~45
# chars so they never truncate.
_SHORT_HELP: dict[CommandPath, str] = {
    ("login",): "Authenticate and save a default profile",
    ("logout",): "Forget the saved default profile",
    ("init",): "Scaffold a new agent project",
    ("doctor",): "Check an existing agent's onboarding",
    ("dev",): "Run the agent locally with a chat UI",
    ("deploy",): "Deploy an agent to Databricks Apps",
    ("deployments",): "Manage deployed agents",
    ("memory",): "Manage an agent's long-term memory",
    ("sessions",): "Manage an agent's conversation sessions",
    ("tools",): "Discover integrations and manage tool bindings",
    ("tracing",): "Set up and inspect agent tracing",
    ("eval",): "Evaluate datasets and saved traces",
}


def _walk(
    command: click.Command, prefix: CommandPath = ()
) -> Iterator[tuple[CommandPath, click.Command]]:
    if not isinstance(command, click.Group):
        return
    for name, child in command.commands.items():
        path = (*prefix, name)
        yield path, child
        yield from _walk(child, path)


def _split(example: Example) -> tuple[str, str | None]:
    """Normalize an example into (command, comment-or-None)."""
    if isinstance(example, tuple):
        return example[0], example[1]
    return example, None


def _example_epilog(examples: tuple[Example, ...]) -> str:
    """Render the Examples block, keeping commands left-aligned and comments legible.

    Commands sit flush at a two-space indent so the block scans as a clean column. The whole group
    uses one comment layout for consistency: if every command is short enough, comments go inline
    (`cmd  # what it does`) aligned across the group; if any command is long, all comments stack on
    the line above their command so nothing wraps.
    """
    pairs = [_split(example) for example in examples]
    stack = any(comment and len(cmd) > _INLINE_COMMENT_MAX for cmd, comment in pairs)
    inline_width = max((len(cmd) for cmd, comment in pairs if comment), default=0)
    # Heading grayed + uppercased to match the formatter-rendered sections (OPTIONS/SETUP/…); the
    # commands stay at the terminal's default foreground and the `# comments` are grayed like every
    # other description on the page. `ljust` is computed on the plain command so alignment survives.
    lines = ["\b", dim("EXAMPLES")]
    for cmd, comment in pairs:
        if not comment:
            lines.append(f"  {cmd}")
        elif stack:
            lines.append(f"  {dim(f'# {comment}')}")
            lines.append(f"  {cmd}")
        else:
            lines.append(f"  {cmd.ljust(inline_width)}  {dim(f'# {comment}')}")
    return "\n".join(lines)


def _getting_started_epilog() -> str:
    """The root's numbered "Getting started" path: login → init → cd → dev → deploy.

    A numbered, ordered path — rather than an unlabeled grab-bag of examples — removes the
    "blank-page problem" for a first-time reader: it says *start here, in this order*. Reuses the
    root happy-path examples so the path and their glosses stay in one place.
    """
    pairs = [_split(example) for example in _EXAMPLES[()]]
    width = max(len(cmd) for cmd, _ in pairs)
    lines = ["\b", dim("GETTING STARTED")]
    for i, (cmd, comment) in enumerate(pairs, start=1):
        row = f"  {i}  {cmd.ljust(width)}"
        if comment:
            row += f"  {dim(f'# {comment}')}"
        lines.append(row)
    return "\n".join(lines)


def _root_epilog() -> str:
    """The root help footer: the numbered getting-started path, an auth note, then Docs/Issues links.

    Each block is its own `\\b` paragraph so Click renders it verbatim (commands and URLs intact)
    instead of rewrapping it.
    """
    # The auth note (setup instructions) and the Docs/Issues links stay at full intensity — this is
    # important standalone content, not the secondary command *descriptions* that the graying is for.
    auth = "\n".join(
        [
            "\b",
            "Not authenticated yet? Create a profile with the Databricks CLI first:",
            "  databricks auth login --profile my-workspace",
            "Then `agentbricks login --profile my-workspace` saves it as your default.",
        ]
    )
    links = "\n".join(["\b", f"Docs:   {_DOCS_URL}", f"Issues: {_ISSUES_URL}"])
    return f"{_getting_started_epilog()}\n\n{auth}\n\n{links}"


# A capabilities row: indent, label (single word), a 2+ space gap, then the description.
_CAPABILITY_ROW = re.compile(r"^(\s*)(\S+)(\s{2,})(.*)$")


def _dim_capabilities_block(help_text: str) -> str:
    """Gray only the *descriptions* in the root docstring's `\\b` capabilities block.

    The block (Models/Tools/…) is a reference list that lives in the docstring, which the formatter
    leaves at full contrast. Match the rest of the help page: the label column (left) stays at full
    weight and the description recedes as secondary. A row is ``indent label  description``; a
    wrapped continuation line has no label, so it dims whole. Leading indent is preserved so
    alignment and Click's dedent are unaffected. Scoped to the single `\\b` verbatim block (marked by
    a lone ``\\x08``), up to the next blank line.
    """
    out: list[str] = []
    dimming = False
    for line in help_text.split("\n"):
        stripped = line.strip()
        if not dimming and stripped == "\x08":
            dimming = True
            out.append(line)
        elif dimming and stripped == "":
            dimming = False
            out.append(line)
        elif dimming:
            row = _CAPABILITY_ROW.match(line)
            if row:
                indent, label, gap, description = row.groups()
                # Label full-weight; only the description recedes.
                out.append(f"{indent}{label}{gap}{dim(description)}")
            else:
                # A wrapped continuation line (no label) is all description — dim it whole.
                lead = line[: len(line) - len(line.lstrip(" "))]
                out.append(lead + dim(line[len(lead) :]))
        else:
            out.append(line)
    return "\n".join(out)


def configure_help(root: click.Group) -> None:
    """Attach curated short help and examples, and upgrade the group class (typo suggestions +
    intent-grouped root listing)."""
    root.epilog = _root_epilog()
    if root.help:
        root.help = _dim_capabilities_block(root.help)
    for path, command in _walk(root):
        if path in _SHORT_HELP:
            command.short_help = _SHORT_HELP[path]
        examples = _EXAMPLES.get(path)
        if examples:
            command.epilog = _example_epilog(examples)
    apply_group_class(root, _COMMAND_SECTIONS)
