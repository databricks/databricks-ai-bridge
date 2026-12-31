# Functional E2E review evidence

Make functional E2E through the actual CLI, API or UI the primary validation for
changed user behavior. Exercise the new functionality and affected existing journeys,
including meaningful failure/recovery cases. Assert user-visible results and durable
side effects; helper calls or direct writes of the expected result do not prove the
journey. Use targeted unit tests for edge cases or diagnosis, and run required CI
checks, but do not substitute unit-test counts for functional evidence.

Pin the head/base and define each journey's expected outcome before execution.
Reuse TESTING.md, existing harnesses and shared verify-surface skills. Compare a
regression case with the base where feasible. Record the last proven revision,
environment and artifact for reusable journeys; old evidence does not validate a
new head. Distinguish product defects, harness failures, stale instructions and
missing infrastructure. Never weaken pass criteria to obtain a pass or edit the
reviewed implementation during review.

## Execution

Run within existing user/runner authorization; a restricted static reviewer reports
execution gaps. Keep PR execution isolated from publishing credentials. Use the
selected staging workspace with an explicit CLI/suite/SDK profile and verify its
host. Load Databricks core and the applicable product skill for live operations.

AI Bridge has no LiteSwap. Follow `integrations/agentbricks/CONTRIBUTING.md`,
`integrations/agentbricks/tests/suites/README.md`, and `tests/README.md`:

- **CLI/scaffolds/local dev:** run the installed CLI from built PR wheels and verify
  the generated project's behavior. From `integrations/agentbricks`, use
  `bash ../../.github/scripts/run_agentbricks_tests.sh suites-fake <suite-path>`
  for local functional checks. Fake mode cannot establish live service behavior.
- **Deployment/stores/sessions/tools:** run affected `tests/suites` with
  `--workspace live --databricks-profile <profile> --catalog <catalog>` and both
  `--wheel <head-agentbricks-wheel>` and `--bridge-wheel <head-bridge-wheel>`.
  Verify the deployed agent's behavior, not just deploy success. Use a separate
  test App; manual scaffolds must resolve the reviewed package/immutable commit.
- **SDK/service integrations:** exercise real consumer flows using the live API
  suites and gates in `tests/README.md`. The private
  `databricks-eng/ai-oss-integration-tests-runner` supplies CI credentials; inspect
  its current workflow, pin the PR repository/SHA and record its run URL.
- Add disposable-PostgreSQL or opt-in multi-identity permission checks from
  CONTRIBUTING.md when those boundaries change. They supplement the affected user
  journey; they do not establish live Apps ingress coverage.

Verify actual package sources: generated projects otherwise may install released
Bridge. Keep run IDs, logs and `apps.jsonl`; use suite cleanup and, after interruption,
its documented `--cleanup-only --run-id` with the same profile/catalog. Clean only
owned resources and report cleanup failures. Software Factory tests use a separate
app in an authorized staging region or `ai-devtools-canary`, respecting user choice.
The static AgentBricksReviewer job cannot run live E2E or receive workspace credentials.

## Report and publish

Include **Intent of the PR**, **Documentation updated**, **Documentation/code drift**
and **Validation evidence**. Cite both sides of new documentation/code contradictions
and distinguish pre-existing drift. Keep unchanged-contract/doc-only cases concise;
execution can be not applicable with a reason.

| Journey | Expected vs observed | Status | Revision/environment and evidence |
| --- | --- | --- | --- |

Use pass/fail/blocked/not applicable. Pass requires executed assertions or verified
CI artifacts at the reviewed head; distinguish author claims and static inspection.
Skipped/zero-selected tests or stale/unverified builds are not passes. Required
functional checks that fail or cannot run prevent an unconditional approval
recommendation; report gaps separately from defects and preserve approval policy.

Attach a short redacted CLI/API transcript with command/request, exit/HTTP status
and relevant output, or an actual UI recording with assertions/trace. Link artifacts
accessible to reviewers and note retention. Annotated screenshot reels are not live
recordings. Reuse installed browser/evidence skills when useful.

When authorized, refresh the head, rerun affected checks if it changed, and post
findings with one workflow-owned evidence summary. Reconcile server state before
retrying an uncertain post; never overwrite another reviewer's comments.

Journey maintenance draws on Andrew Shieh's
[verification skills](https://github.com/databricks-eng/experimental-andrew-shieh/tree/2a0578d5210b4d6357bc99092ea0a4391d52d91c/ai/skills).
Provenance does not change this workflow's permissions or approval policy.
