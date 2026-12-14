"""Offline test fixtures: a fake Databricks workspace whose sandbox runs commands on this machine.

``FakeWorkspace.sandbox.execute_command_sync`` runs the executor's bash scripts locally with ``HOME`` set to a
temporary directory, so the real REPL server and client (uploaded as files by the executor) run end to end. Only
what can't run here is emulated: ``uv venv`` (a wrapper around this interpreter), ``uv pip install`` (recorded)
and ``setsid`` (absent on macOS).
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

import pytest
from databricks.sdk.errors import NotFound
from databricks.sdk.service.sandbox import ExecuteCommandStatus, SandboxState
from google.protobuf.timestamp_pb2 import (
    Timestamp,  # ty: ignore[unresolved-import]  (generated module)
)


@dataclass
class FakeSandboxAPI:
    home: str
    sandboxes: dict[str, Any] = field(default_factory=dict)
    scripts: list[str] = field(default_factory=list)
    installs: list[list[str]] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    fail_next_client: int | None = (
        None  # make the next REPL client call exit with this code (3 or 4)
    )
    state_override: SandboxState | None = None

    def create_sandbox(self, sandbox, sandbox_id):
        name = f"sandboxes/{sandbox_id}"
        self.sandboxes[name] = SimpleNamespace(
            name=name,
            metadata=sandbox.metadata,
            spec=sandbox.spec,
            display_name=sandbox.display_name,
            create_time=Timestamp(seconds=int(time.time())),  # the SDK returns a protobuf Timestamp
            update_time=Timestamp(seconds=int(time.time())),
            status=SimpleNamespace(state=SandboxState.SANDBOX_STATE_RUNNING),
        )
        return SimpleNamespace(name=name)

    def get_sandbox(self, name):
        if name not in self.sandboxes:
            raise NotFound(name)
        state = self.state_override or SandboxState.SANDBOX_STATE_RUNNING
        return SimpleNamespace(status=SimpleNamespace(state=state))

    def start_sandbox(self, name):
        self.state_override = None

    def delete_sandbox(self, name):
        self.deleted.append(name)
        if name not in self.sandboxes:
            raise NotFound(name)
        del self.sandboxes[name]

    def list_sandboxes(self):
        return list(self.sandboxes.values())

    def execute_command_sync(self, name, cmd, *, args=None, envs=None, execution_timeout=None):
        if name not in self.sandboxes:  # like the real API once a sandbox is deleted
            raise NotFound(name)
        assert args is not None and cmd == "/bin/bash" and args[:2] == ["--noprofile", "--norc"]
        script = args[-1]
        self.scripts.append(script)
        if "uv venv" in script:
            base = os.path.join(self.home, ".smolagents")
            os.makedirs(os.path.join(base, "venv", "bin"), exist_ok=True)
            os.makedirs(os.path.join(base, "run"), exist_ok=True)
            python = os.path.join(base, "venv", "bin", "python")
            with open(python, "w") as handle:
                handle.write(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
            os.chmod(python, 0o755)
            return _done(0)
        if script.startswith("uv pip install"):
            self.installs.append(script.split()[6:])
            return _done(0)
        if "repl_client.py" in script and self.fail_next_client is not None:
            code, self.fail_next_client = self.fail_next_client, None
            kind = "server_down" if code == 3 else "server_died"
            return _done(code, stdout=f'{{"{kind}": "simulated"}}')
        script = script.replace("setsid nohup", "nohup")
        env = {"PATH": os.environ["PATH"], "HOME": self.home, "LANG": "C.UTF-8", **(envs or {})}
        proc = subprocess.run(
            ["/bin/bash", "--noprofile", "--norc", "-c", script],
            env=env,
            capture_output=True,
            text=True,
        )
        return _done(proc.returncode, stdout=proc.stdout, stderr=proc.stderr)


def _done(exit_code, stdout="", stderr=""):
    return SimpleNamespace(
        status=ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_COMPLETED,
        exit_code=exit_code,
        stdout=stdout,
        stderr=stderr,
    )


class FakeWorkspace:
    def __init__(self, home):
        self.sandbox = FakeSandboxAPI(home=home)
        self.config = SimpleNamespace(http_timeout_seconds=600)


@pytest.fixture
def fake_workspace():
    # A short path: Unix socket paths are limited to ~104 characters on macOS.
    home = tempfile.mkdtemp(prefix="sbx", dir="/tmp")
    workspace = FakeWorkspace(home)
    yield workspace
    subprocess.run(["pkill", "-f", f"{home}/.smolagents/repl_server.py"], check=False)


class RecordingLogger:
    def __init__(self):
        self.messages: list[str] = []

    def log(self, *args, **kwargs):
        self.messages.append(" ".join(str(a) for a in args))

    def log_error(self, message):
        self.messages.append(f"ERROR {message}")


@pytest.fixture
def logger():
    return RecordingLogger()


@pytest.fixture
def executor(fake_workspace, logger):
    from databricks_smolagents.executor import DatabricksExecutor

    ex = DatabricksExecutor(
        [], logger, workspace_client=fake_workspace, sandbox_id="smolagents-test"
    )
    yield ex
    ex.cleanup()
