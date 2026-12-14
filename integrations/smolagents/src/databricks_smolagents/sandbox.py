"""Databricks Sandbox helpers: sandbox CRUD and command execution over the released ``databricks-sdk`` API.

Facts these rely on:

- ``execute_command_sync`` is direct exec (no shell), so commands run through ``/bin/bash --noprofile --norc -c``
  (never a login shell: code in the sandbox can write start-up files in the persistent home). Variable data
  travels in ``envs``, never in the script text.
- The SDK's HTTP client times out after 60 s and retries a timed-out request by sending it again, so a command
  that may run longer goes through a copy of the client with a longer HTTP timeout.
- A process daemonized with ``setsid nohup ... &`` outlives the RPC that started it.
"""

from __future__ import annotations

import base64
import os
import re
import shlex
import time
from typing import Any

from databricks.sdk.errors import NotFound
from databricks.sdk.service.sandbox import (
    ComputeSpec,
    EnvironmentSpec,
    ExecuteCommandStatus,
    ExecuteCommandSyncResponse,
    Sandbox,
    SandboxMetadata,
    SandboxSpec,
    SandboxState,
)
from google.protobuf.duration_pb2 import (
    Duration,  # ty: ignore[unresolved-import]  (generated module)
)

__all__ = [
    "SandboxCommandError",
    "SandboxState",
    "create",
    "delete_quietly",
    "ensure_running",
    "run",
    "start_detached",
    "tags_of",
    "upload_text",
    "wait_for_state",
]

_SHELL = "/bin/bash"
_SHELL_ARGS = ("--noprofile", "--norc", "-c")
#: Variables a detached process keeps from the exec environment (it starts under ``env -i``).
DETACHED_ENV_ALLOWLIST = (
    "HOME",
    "PATH",
    "LANG",
    "LC_ALL",
    "TZ",
    "USER",
    "LOGNAME",
    "SHELL",
    "DATABRICKS_CONFIG_FILE",  # the sandbox's built-in credential
    "DATABRICKS_TOKEN_CACHE_FILE",
)
# Under the kernel's 128 KiB per-variable limit, and a multiple of 4 so each base64 chunk decodes alone.
UPLOAD_B64_CHUNK = 120 * 1024
_HTTP_MARGIN_S = 60
_LONG_CLIENTS_ATTR = "_smolagents_long_timeout_clients"


class SandboxCommandError(RuntimeError):
    """A command run in the sandbox did not complete with exit code 0."""


def tags_of(sandbox: Any) -> dict[str, str]:
    """A sandbox's custom tags as a dict (empty when it has no metadata or tags)."""
    return dict(getattr(getattr(sandbox, "metadata", None), "custom_tags", None) or {})


def state_of(w: Any, name: str) -> SandboxState | None:
    sandbox = w.sandbox.get_sandbox(name)
    return sandbox.status.state if sandbox.status else None


def wait_for_state(
    w: Any,
    name: str,
    target: SandboxState,
    *,
    timeout_s: float = 300,
    poll_s: float = 2,
    fail_if_stopped: bool = False,
) -> None:
    """Poll until ``name`` reaches ``target``. With ``fail_if_stopped``, a new sandbox that stops (failed to
    provision) raises at once instead of waiting out the timeout."""
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = state_of(w, name)
        if last == target:
            return
        if fail_if_stopped and last == SandboxState.SANDBOX_STATE_STOPPED:
            raise SandboxCommandError(f"{name} stopped while provisioning (it failed to start)")
        time.sleep(poll_s)
    raise TimeoutError(f"{name} did not reach {target} within {timeout_s}s (last={last})")


def create(
    w: Any,
    sandbox_id: str,
    *,
    inactivity_timeout_s: int | None,
    image_uri: str | None,
    display_name: str | None = None,
    tags: dict[str, str] | None = None,
) -> str:
    """Create a sandbox and return its resource name (``sandboxes/<id>``); provisioning is asynchronous."""
    compute = (
        ComputeSpec(inactivity_timeout=Duration(seconds=inactivity_timeout_s))
        if inactivity_timeout_s is not None
        else None
    )
    environment = EnvironmentSpec(image_uri=image_uri) if image_uri else None
    created = w.sandbox.create_sandbox(
        Sandbox(
            spec=SandboxSpec(compute=compute, environment=environment),
            display_name=display_name,
            metadata=SandboxMetadata(custom_tags=tags) if tags else None,
        ),
        sandbox_id=sandbox_id,
    )
    if not created.name:
        raise SandboxCommandError(f"create_sandbox returned no name for {sandbox_id}")
    return created.name


def ensure_running(w: Any, name: str, *, timeout_s: float = 300) -> None:
    """Start a stopped (or stopping) sandbox and wait for RUNNING."""
    state = state_of(w, name)
    if state == SandboxState.SANDBOX_STATE_RUNNING:
        return
    if state == SandboxState.SANDBOX_STATE_STOPPING:
        wait_for_state(w, name, SandboxState.SANDBOX_STATE_STOPPED, timeout_s=timeout_s)
        state = SandboxState.SANDBOX_STATE_STOPPED
    if state == SandboxState.SANDBOX_STATE_STOPPED:
        w.sandbox.start_sandbox(name)
    wait_for_state(w, name, SandboxState.SANDBOX_STATE_RUNNING, timeout_s=timeout_s)


def delete_quietly(w: Any, name: str) -> None:
    try:
        w.sandbox.delete_sandbox(name)
    except NotFound:
        pass


def _client_for(w: Any, timeout_s: int) -> Any:
    """``w``, or a cached copy whose HTTP timeout outlasts a command that may run ``timeout_s`` seconds."""
    current = getattr(w.config, "http_timeout_seconds", None)
    current = current if isinstance(current, (int, float)) and current > 0 else 60
    if timeout_s + _HTTP_MARGIN_S <= current:
        return w
    needed = int(timeout_s + _HTTP_MARGIN_S)
    by_timeout: dict[int, Any] = getattr(w, _LONG_CLIENTS_ATTR, None) or {}
    if not by_timeout:
        try:
            setattr(w, _LONG_CLIENTS_ATTR, by_timeout)
        except AttributeError:
            pass
    if needed not in by_timeout:
        from databricks.sdk import WorkspaceClient

        cfg = w.config.copy()  # shares the credential provider and client settings
        # Config.copy() shares its private `_inner` dict; copy it so the caller's timeout never changes.
        inner = getattr(cfg, "_inner", None)
        if not isinstance(inner, dict):
            from databricks.sdk.version import __version__ as sdk_version

            raise RuntimeError(
                f"databricks-sdk {sdk_version}: Config has no `_inner` dict, so a long-timeout copy of the client "
                "can't be made safely; pin databricks-sdk to a tested version"
            )
        cfg._inner = dict(inner)
        cfg.http_timeout_seconds = needed
        if w.config.http_timeout_seconds == needed:
            raise RuntimeError(
                "could not copy the client config without changing the caller's timeout"
            )
        by_timeout[needed] = WorkspaceClient(config=cfg)
    return by_timeout[needed]


def run(
    w: Any,
    name: str,
    script: str,
    *,
    envs: dict[str, str] | None = None,
    timeout_s: int = 120,
    check: bool = True,
) -> ExecuteCommandSyncResponse:
    """Run ``script`` with bash (no profile/rc files) in the sandbox and wait for it."""
    response = _client_for(w, timeout_s).sandbox.execute_command_sync(
        name,
        _SHELL,
        args=[*_SHELL_ARGS, script],
        envs=envs,
        execution_timeout=Duration(seconds=timeout_s),
    )
    completed = response.status == ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_COMPLETED
    if check and (not completed or response.exit_code != 0):
        raise SandboxCommandError(
            f"command failed in {name} (status={response.status}, exit={response.exit_code}): "
            f"{(response.stderr or response.stdout or '').strip()[-2000:]}"
        )
    return response


def upload_text(w: Any, name: str, path: str, content: str, *, mode: str = "644") -> None:
    """Write a file into the sandbox via chunked base64 over ``execute_command_sync``.

    The content goes to a fresh temporary file created with ``mktemp`` (it never follows a planted symlink)
    under a private umask, and is renamed into place, so readers never see a partial file.
    """
    if not re.fullmatch(r"[0-7]{3,4}", mode):
        raise ValueError(f"mode must be an octal file mode like 600, not {mode!r}")
    encoded = base64.b64encode(content.encode()).decode("ascii")
    pieces = [
        encoded[i : i + UPLOAD_B64_CHUNK] for i in range(0, len(encoded), UPLOAD_B64_CHUNK)
    ] or [""]
    start = (
        'set -e -o pipefail; umask 077; mkdir -p "$(dirname "$DBX_PATH")"; '
        't=$(mktemp "$DBX_PATH.XXXXXXXX"); printf %s "$DBX_B64" | base64 -d >> "$t"; '
    )
    finish = f'chmod {mode} "$t"; mv -f "$t" "$DBX_PATH"'
    if len(pieces) == 1:
        run(w, name, start + finish, envs={"DBX_PATH": path, "DBX_B64": pieces[0]})
        return
    tmp = (
        run(w, name, start + 'echo "$t"', envs={"DBX_PATH": path, "DBX_B64": pieces[0]}).stdout
        or ""
    ).strip()
    if not tmp.startswith(path + "."):
        raise SandboxCommandError(f"unexpected temporary file {tmp!r} for {path}")
    for piece in pieces[1:]:
        run(
            w,
            name,
            'set -e -o pipefail; [ -f "$t" ] && [ ! -L "$t" ]; printf %s "$DBX_B64" | base64 -d >> "$t"',
            envs={"t": tmp, "DBX_B64": piece},
        )
    run(
        w,
        name,
        f'set -e; [ -f "$t" ] && [ ! -L "$t" ]; {finish}',
        envs={"t": tmp, "DBX_PATH": path},
    )


def start_detached(
    w: Any, name: str, command: str, *, log_path: str, pid_path: str, envs: dict[str, str]
) -> int:
    """Daemonize ``command`` so the RPC returns while it keeps running; return its pid.

    The process starts under ``env -i`` with only ``DETACHED_ENV_ALLOWLIST`` plus ``envs``, so nothing planted in
    the sandbox (PYTHONPATH, LD_PRELOAD) reaches it.
    """
    for key in envs:
        if not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", key
        ):  # names go into the `env -i` command line
            raise ValueError(f"invalid environment variable name {key!r}")
    keep = [*DETACHED_ENV_ALLOWLIST, *envs]
    env_args = " ".join(f'${{{k}+"{k}=${{{k}}}"}}' for k in keep)
    log_dir = shlex.quote(os.path.dirname(log_path))
    script = (
        f"mkdir -p {log_dir}; "
        f"setsid nohup env -i {env_args} "
        f"/bin/bash --noprofile --norc -c {shlex.quote(command)} "
        f"</dev/null >{shlex.quote(log_path)} 2>&1 & "
        f"pid=$!; echo $pid > {shlex.quote(pid_path)}; echo pid=$pid"
    )
    out = run(w, name, script, envs=envs).stdout or ""
    for token in out.split():
        if token.startswith("pid="):
            return int(token.split("=", 1)[1])
    raise SandboxCommandError(f"could not read pid from {out!r}")
