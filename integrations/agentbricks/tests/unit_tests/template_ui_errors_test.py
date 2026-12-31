"""Exercise the shipped chat UIs on session and invocation failures."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

TEMPLATES = Path(__file__).parents[2] / "src/databricks_agentbricks/templates/ui"


def _ui_functions(template, names):
    source = (TEMPLATES / template / "ui/app.js").read_text()
    functions = []
    for name in names.split():
        match = re.search(rf"^(?:async )?function {name}\(.*?^\}}", source, re.M | re.S)
        assert match, f"Missing shipped UI function: {name}"
        functions.append(match.group())
    return "\n".join(functions)


@pytest.mark.parametrize("template", ["agent-openai", "agent-langgraph", "agent-google-adk"])
def test_failed_turn_shows_agent_error_message(template):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the shipped JavaScript")
    program = (
        _ui_functions(
            template, "errorMessage jsonResponse handleEvent parseSseFrame invokeStreaming"
        )
        + r"""
import assert from 'node:assert/strict';
const state = {};
const addEvent = () => {};
const finishDraft = () => {};
const invocationPayload = () => ({ id: 'run-1' });
const invocationHeaders = () => ({});
const error = { code: 'UPSTREAM_RATE_LIMITED', message: 'Exceeded workspace rate limit' };
const json = (status, body) => ({ ok: status < 400, status, json: async () => body });

// Synchronous: the failed invocation body carries an error object.
await assert.rejects(
  jsonResponse(json(429, { id: 'run-1', status: 'failed', error })),
  { message: 'Agent invocation failed: Exceeded workspace rate limit' },
);
// Auth failures keep their {"error": {...}} body and show their own message.
await assert.rejects(
  jsonResponse(json(403, { error: { code: 'MCP_PERMISSION_DENIED', message: 'Permission denied' } })),
  { message: 'Permission denied' },
);
await assert.rejects(jsonResponse(json(404, { detail: 'invocation not found' })), { message: 'invocation not found' });

// Streaming: run.failed carries the same error object.
const stream = (events) => ({
  ok: true,
  body: { getReader: () => {
    const chunks = events.map((event) => new TextEncoder().encode(`data: ${JSON.stringify(event)}\n\n`));
    return { read: async () => (chunks.length ? { value: chunks.shift(), done: false } : { done: true }) };
  } },
});
globalThis.fetch = async () => stream([{ type: 'run.started' }, { type: 'run.failed', error }]);
await assert.rejects(invokeStreaming({}), { message: 'Agent invocation failed: Exceeded workspace rate limit' });
globalThis.fetch = async () => stream([{ type: 'run.started' }, { type: 'run.failed' }]);
await assert.rejects(invokeStreaming({}), /Agent invocation run-1 failed/);
"""
    )
    result = subprocess.run(
        [node, "--input-type=module", "-"],
        input=program,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_langgraph_retries_managed_session_before_sending():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the shipped JavaScript")
    names = "errorMessage jsonResponse ensureManagedSession refreshSession dispatch sendText"
    program = (
        _ui_functions("agent-langgraph", names)
        + r"""
import assert from 'node:assert/strict';
const config = { caller_scoped: true, session: { managed: true, history: true } };
const state = { config };
const elements = { approvalPanel: {} };
const ensureSessionId = () => 'chat';
const demoUrl = path => path;
const routingHeaders = () => ({});
const setBusy = busy => { state.busy = busy; };
const noop = () => {};
const stateMessage = noop, addEvent = noop, appendMessage = noop, appendError = noop;
const finishDraft = noop, refreshSessionView = noop;
const calls = [];
let unavailable = true;
async function fetch(path) {
  calls.push(path);
  return { ok: !unavailable, json: async () => ({detail: 'session unavailable'}) };
}
const invokeSync = () => calls.push('invoke');

await refreshSession();
await assert.rejects(sendText('hello', 'sync'), /session unavailable/);
assert.deepEqual(calls, ['/api/demo/sessions', '/api/demo/sessions']);
unavailable = false;
await Promise.all([sendText('hello', 'sync'), sendText('hello', 'sync')]);
assert.deepEqual(calls.slice(2), ['/api/demo/sessions', 'invoke']);
assert.equal(state.managedSessionId, 'chat');

state.managedSessionId = '';
state.config.session.managed = false;
await sendText('local', 'sync');
state.config = { caller_scoped: false, session: { managed: true } };
await sendText('delegated', 'sync');
assert.deepEqual(calls.slice(4), ['invoke', 'invoke']);

// A fast first send must wait for the initial configuration to identify managed mode.
state.config = null;
config.session.managed = true;
const initialConfig = Promise.resolve().then(() => { state.config = config; return config; });
await sendText('early', 'sync');
assert.deepEqual(calls.slice(6), ['/api/demo/sessions', 'invoke']);
"""
    )
    subprocess.run([node, "--input-type=module", "-"], input=program, text=True, check=True)
