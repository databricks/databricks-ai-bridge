"""Tests for warm mode, which runs `agentbricks eval` commands in an already-loaded process."""

from __future__ import annotations

import io
import json
import os
import pathlib
import socket
import subprocess
import sys
import time

import pytest

from databricks_agentbricks.cli import warm

pytestmark = pytest.mark.skipif(os.name != "posix", reason="warm mode needs Unix sockets")


@pytest.mark.parametrize(
    ("argv", "expected"),
    [
        (["eval", "validate"], True),
        (["-p", "profile", "-o", "json", "eval", "traces", "get"], True),
        (["--profile=profile", "-ojson", "eval"], True),
        (["--help", "eval"], True),
        (["--version"], True),
        (["deploy"], False),
        (["tracing", "eval"], False),
        ([], False),
    ],
)
def test_only_eval_commands_and_root_help_use_warm_mode(argv, expected):
    assert warm._is_eval_command(argv) is expected


def test_disabled_by_default_and_inside_a_warm_command(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(warm.ENABLE_ENV, raising=False)
    assert warm.try_run(["eval", "validate"]) is None
    monkeypatch.setenv(warm.ENABLE_ENV, "1")
    monkeypatch.setenv(warm._CHILD_ENV, "1")
    assert warm.try_run(["eval", "validate"]) is None


_CLIENT = (
    "import sys\n"
    "from databricks_agentbricks.cli import warm\n"
    "code = warm.try_run(sys.argv[1:])\n"
    "sys.stdout.flush()\n"
    "print('WARM' if code is not None else 'COLD', code)\n"
)


def _client(env: dict[str, str], cwd: pathlib.Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", _CLIENT, *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=120,
    )


# Forked copies are the Linux default; spare processes are the macOS default.
@pytest.fixture(params=["0", "1"], ids=["forked-copies", "spare-processes"])
def warm_env(request, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENTBRICKS_CONFIG_HOME", str(tmp_path / "config"))
    env = {
        **os.environ,
        "AGENTBRICKS_CONFIG_HOME": str(tmp_path / "config"),
        warm.ENABLE_ENV: "1",
        warm._SPARE_PROCESSES_ENV: request.param,
        "AGENTBRICKS_DISABLE_TELEMETRY": "1",
        "AGENTBRICKS_DISABLE_AGENT_HINT": "1",
        warm._LOG_ENV: str(tmp_path / "warm.log"),
    }
    env.pop(warm._CHILD_ENV, None)
    yield env
    subprocess.run(
        [sys.executable, "-c", "from databricks_agentbricks.cli import warm; warm.stop_server()"],
        env=env,
        timeout=60,
    )


def test_eval_command_runs_in_the_warm_server_with_the_callers_cwd_and_streams(
    warm_env: dict[str, str], tmp_path: pathlib.Path
):
    project = tmp_path / "project"
    project.mkdir()
    (project / "eval.jsonl").write_text('{"inputs": {"question": "hi"}}\n', encoding="utf-8")

    first = _client(warm_env, project, "-o", "json", "eval", "validate", "--data", "eval.jsonl")
    assert first.stdout.strip() == "COLD None", first.stderr
    server = pathlib.Path(warm._socket_path())
    deadline = time.monotonic() + 90
    while not server.exists() and time.monotonic() < deadline:
        time.sleep(0.2)
    log = pathlib.Path(warm_env[warm._LOG_ENV])
    assert server.exists(), log.read_text() if log.exists() else "no server log"
    assert server.parent.stat().st_mode & 0o777 == 0o700
    assert server.stat().st_mode & 0o777 == 0o600

    valid = _client(warm_env, project, "-o", "json", "eval", "validate", "--data", "eval.jsonl")
    lines = valid.stdout.strip().splitlines()
    assert lines[-1] == "WARM 0", valid.stdout + valid.stderr
    assert json.loads("\n".join(lines[:-1])) == {
        "valid": True,
        "record_count": 1,
        "data": "eval.jsonl",
    }

    missing = _client(warm_env, project, "eval", "validate", "--data", "missing.jsonl")
    assert missing.stdout.strip().splitlines()[-1] == "WARM 2"
    assert "missing.jsonl" in missing.stderr


def test_server_socket_is_keyed_on_the_interpreter(monkeypatch: pytest.MonkeyPatch):
    # A server started from another environment must never run this caller's commands.
    key = warm._code_key()
    monkeypatch.setattr(sys, "executable", sys.executable + "-other")

    assert warm._code_key() != key


def test_macos_uses_spare_processes_and_linux_forks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(warm._SPARE_PROCESSES_ENV, raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    assert warm._uses_spare_processes()
    monkeypatch.setattr(sys, "platform", "linux")
    assert not warm._uses_spare_processes()
    monkeypatch.setenv(warm._SPARE_PROCESSES_ENV, "1")
    assert warm._uses_spare_processes()


def test_a_command_process_that_dies_is_reported_not_silent(monkeypatch: pytest.MonkeyPatch):
    client, server = socket.socketpair()
    errors = io.StringIO()
    monkeypatch.setattr(sys, "stderr", errors)
    # The process sends its pid, then dies before it sends an exit code.
    server.sendall(b'{"pid": 4321}\n')
    server.close()
    monkeypatch.setattr(socket, "send_fds", lambda *args, **kwargs: None)

    assert warm._run_remote(client, ["eval", "validate"]) == 1
    assert "pid 4321" in errors.getvalue()
    assert f"{warm.ENABLE_ENV}=0" in errors.getvalue()
    client.close()
