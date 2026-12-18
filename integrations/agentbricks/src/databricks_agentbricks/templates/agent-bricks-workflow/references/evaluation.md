# Evaluate agent behavior

`agentbricks eval` runs a project-local predictor against explicit data and scorers. Evaluation does
not deploy the agent, but it writes an MLflow run. MLflow may invoke the predictor once for input
validation before evaluating records. The predictor or an LLM judge may call a hosted model and incur
cost. Run model-backed evaluations only when requested and when the tracking destination and expected
cost are understood.

## Dataset evaluation

Run from the agent project's Python environment so its dependencies are available. Each non-empty
JSONL line must contain an `inputs` object and may contain an `expectations` object. The predictor
receives each input field as a keyword argument:

```json
{"inputs":{"question":"When does my order arrive?"},"expectations":{"expected_delivery_date":"Friday"}}
```

Use the project's predictor and deterministic code scorers where possible. The CLI does not create a
predictor or infer expected answers:

```sh
uv run agentbricks eval \
  --data eval.jsonl \
  --predict agent.eval:predict \
  --scorer agent.eval:delivery_date_matches \
  --experiment my-agent-eval
```

Repeat `--scorer` for additional Python scorers, MLflow built-in scorers, or judges registered in the
run's experiment with `agentbricks eval scorers register-llm-judge`. A yes/no judge logs a
`<name>/mean` metric, the share of "yes" answers, for `--threshold` and `compare`. A judge that uses the
Databricks-managed model needs `databricks-agents`; if the CLI reports it missing, add it with the
project's package manager instead of installing it globally. Run
`agentbricks eval validate --data eval.jsonl` first to check JSONL structure without importing the
project or contacting MLflow. `--limit` evaluates only the first records. `--threshold
metric>=value` or `--threshold metric<=value` makes a metric a quality gate; the gate also fails if that scorer errored on any record, since the metric leaves those records out. `--results-csv` writes
per-record output to a new private CSV and never overwrites an existing file.

## Saved traces

Score traces from an MLflow run or selected trace IDs without invoking the predictor again. The
scores are added to that run, and the experiment comes from the run:

```sh
uv run agentbricks eval traces score --run-id <run-id> --scorer agent.eval:delivery_date_matches
```

For Unity Catalog-backed experiments, pass `--warehouse <id>` on the `traces` group or set
`MLFLOW_TRACING_SQL_WAREHOUSE_ID`. MLflow's `traces search`, `get`, `log-feedback`, and
`log-expectation` commands are forwarded to the installed MLflow CLI. With `-o json`, every eval
command prints JSON, including an `mlflow_url` link to the run, trace, or comparison in the MLflow UI. Use
`agentbricks eval scorers list --builtin` to discover scorers. A judge scorer may call a hosted model.

Every score and label on a trace (judge and code scores, `log-feedback`, `log-expectation`) is an
entry in `info.assessments`, with `assessment_name`, `source.source_type` (`LLM_JUDGE`, `CODE`, or
`HUMAN`), a `feedback.value` or `expectation.value`, and a `rationale`. Read them without the rest of
the trace:

```sh
uv run agentbricks eval traces get --trace-id <trace-id> --extract-fields info.assessments
```

Text expectations are under `expectation.value`; list and object expectations, such as
`expected_facts`, are under `expectation.serialized_value.value`.

## Build and compare datasets

`agentbricks eval datasets export-traces` writes selected trace inputs to a new private JSONL file
and writes a trace ID manifest beside it. The export has no expectations. Review and label records
before treating them as a golden dataset. `datasets create-from-traces` creates an MLflow dataset
from selected traces; on a Databricks workspace its `--name` must be a Unity Catalog table
(`catalog.schema.table`) in a schema where you can create tables.

`agentbricks eval compare` compares one metric across two MLflow runs and exits nonzero when the
candidate regresses more than `--max-regression` in the selected `--direction`. Check the metric and
direction before using it as a release gate. It also fails when either run has scorer errors for the
compared metric (the `<scorer>/error_count` run metric that `agentbricks eval` records), since the
metric leaves those records out.

For many eval commands in a row (a coding agent iterating, or a demo), set `AGENTBRICKS_WARM=1`: later
eval commands run in a forked copy of an already-loaded per-user server instead of a new process, and
start in milliseconds instead of about 2.5 s. Each command still runs in its own copy.

Evaluation does not require a deploy or a project binding change. If project imports are unavailable,
use the project's declared environment, for example `uv run agentbricks eval`, instead of installing
project dependencies globally.
