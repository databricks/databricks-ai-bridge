"""Exercise the Microsoft Agent Framework chat UI's transcript reload with rendering stubbed."""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

APP_JS = (
    Path(__file__).parents[2]
    / "src/databricks_agentbricks/templates/ui/agent-microsoft-agent-framework/ui/app.js"
)


def test_reloaded_transcript_shows_saved_tool_requests():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is required to exercise the shipped JavaScript")
    source = APP_JS.read_text()
    names = (
        "formatJson normalizeRole extractText extractReasoning toolSummary renderSessionTranscript"
    )
    functions = []
    for name in names.split():
        match = re.search(rf"^(?:async )?function {name}\(.*?^\}}", source, re.M | re.S)
        assert match, f"Missing shipped UI function: {name}"
        functions.append(match.group())
    program = (
        "\n".join(functions)
        + r"""
import assert from 'node:assert/strict';
const state = {};
const elements = { chatLog: { replaceChildren() {} }, emptyState: {} };
const rows = [];
const appendMessage = (role, content, label) => (rows.push({ role, content, label }), { text: {} });
const renderReasoning = () => {};
// The shapes /api/demo/session/items returns for a turn with text, a tool call and more text.
renderSessionTranscript([
  { data: { role: 'user', content: 'What time is it?' } },
  { data: { role: 'assistant', content: 'Let me check.' } },
  { data: { role: 'assistant', content: '', tool_calls: [{ name: 'get_current_time', args: {} }] } },
  { data: { role: 'tool', name: 'get_current_time', content: '12:00' } },
  { data: { role: 'assistant', content: 'It is noon.' } },
]);
assert.deepEqual(rows.map(row => [row.label, row.content]), [
  ['You', 'What time is it?'],
  ['Agent', 'Let me check.'],
  ['Tool request', 'get_current_time({})'],
  ['Tool result', 'get_current_time\n12:00'],
  ['Agent', 'It is noon.'],
]);
"""
    )
    result = subprocess.run(
        [node, "--input-type=module", "-e", program],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
