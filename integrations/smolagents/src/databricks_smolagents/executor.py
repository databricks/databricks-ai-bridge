"""``DatabricksExecutor``: run smolagents ``CodeAgent`` code in a Databricks Sandbox.

Databricks Sandbox is a serverless microVM per agent. The executor creates one, starts a persistent Python REPL
inside it (so variables, imports and tool definitions survive across agent steps, as in a Jupyter kernel) and
sends each code action to it with ``execute_command_sync``.

Identity: the sandbox belongs to whoever creates it. With OAuth M2M that is the service principal; with U2M or a
forwarded user token it is the user. Code in the sandbox (including tools, which smolagents ships into the
sandbox) reaches Databricks with the sandbox's built-in credential for that same identity, so no host credential
is ever sent into the sandbox.
"""

from __future__ import annotations

import base64
import json
import shlex
import sys
import time
import types
import uuid
from io import BytesIO
from typing import Any

import PIL.Image
from smolagents.local_python_executor import CodeOutput
from smolagents.monitoring import LogLevel
from smolagents.remote_executors import RemotePythonExecutor
from smolagents.tools import Tool
from smolagents.utils import AgentError, truncate_content

try:
    from databricks_smolagents import sandbox as sb
except ImportError as e:  # databricks-sdk sandbox API or protobuf missing
    raise ImportError(
        "DatabricksExecutor needs the sandbox extra: pip install 'databricks-smolagents[sandbox]'"
    ) from e
from databricks.sdk.errors import NotFound

from databricks_smolagents import _tracing
from databricks_smolagents._repl import REPL_CLIENT_SOURCE, REPL_SERVER_SOURCE
from databricks_smolagents.telemetry import default_workspace_client, tag_workspace_client

__all__ = ["DatabricksExecutor", "ExecutorUnavailableError", "cleanup_sandboxes"]

#: Tag on every sandbox this executor creates (used by ``cleanup_sandboxes``).
CREATED_BY_TAG = "created_by"
CREATED_BY_VALUE = "smolagents"

# Import names whose PyPI distribution has a different name.
_DISTRIBUTION_NAMES = {
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "yaml": "pyyaml",
    "bs4": "beautifulsoup4",
    "dateutil": "python-dateutil",
    "Bio": "biopython",
    "skimage": "scikit-image",
    "docx": "python-docx",
    "pptx": "python-pptx",
    "fitz": "pymupdf",
    "databricks": "databricks-sdk",  # `databricks` on PyPI is an unrelated package
}


class ExecutorUnavailableError(BaseException):
    """The Databricks Sandbox can't be reached or restarted, so the agent run stops.

    It derives from ``BaseException`` (like smolagents' own ``FinalAnswerException``) because ``CodeAgent`` turns
    every ``Exception`` from an executor into a step error and keeps calling the model. Catch it around
    ``agent.run()``.
    """


class _ReplDown(Exception):
    """The sandbox REPL is not running (``during``: it died while running the code)."""

    def __init__(self, during: bool, detail: str = "", timed_out: bool = False):
        super().__init__(detail)
        self.during = during
        self.timed_out = timed_out


_DISTRIBUTION_NAMES_REVERSED = {package: module for module, package in _DISTRIBUTION_NAMES.items()}


def _packages_for(imports: list[str]) -> list[str]:
    """PyPI packages to install for authorized imports: top-level names only, stdlib and ``*`` dropped."""
    stdlib = getattr(sys, "stdlib_module_names", frozenset())
    packages: list[str] = []
    for name in imports:
        top = name.split(".", 1)[0].strip()
        if not top or top == "*" or top in stdlib or top == "smolagents":
            continue
        package = _DISTRIBUTION_NAMES.get(top, top)
        if package not in packages:
            packages.append(package)
    return packages


class DatabricksExecutor(RemotePythonExecutor):
    """
    Remote Python code executor in a [Databricks Sandbox](https://docs.databricks.com/) (serverless microVM).

    Args:
        additional_imports (`list[str]`): Additional Python packages to install (import names; standard-library
            modules, submodules and `"*"` are ignored).
        logger (`Logger`): Logger to use for output and errors.
        allow_pickle (`bool`, default `False`): Whether to allow pickle serialization for objects that cannot be
            safely serialized to JSON. **Security Warning:** pickle deserialization can execute arbitrary code.
        workspace_client (`databricks.sdk.WorkspaceClient`, *optional*): Client used to create and drive the
            sandbox. Defaults to `WorkspaceClient()` with the SDK's unified auth (`DATABRICKS_HOST` with OAuth M2M
            `DATABRICKS_CLIENT_ID`/`DATABRICKS_CLIENT_SECRET`, `DATABRICKS_CONFIG_PROFILE`, ...).
        sandbox_id (`str`, *optional*): ID for the new sandbox (lowercase letters, digits and hyphens). Defaults to
            a random `smolagents-...` ID.
        image_uri (`str`, *optional*): Custom sandbox image. Defaults to the workspace's default image.
        inactivity_timeout (`int`, default `600`): Seconds without exec calls after which the platform stops the
            sandbox.
        execution_timeout (`int`, default `120`): Maximum seconds a single code action may run.
        startup_timeout (`int`, default `300`): Maximum seconds to wait for the sandbox and the REPL to start.
        tags (`dict[str, str]`, *optional*): Extra custom tags for the sandbox.
        keep_sandbox (`bool`, default `False`): Keep the sandbox when `cleanup()` is called (it still auto-stops
            after `inactivity_timeout`).
        max_output_chars (`int`, default `50000`): Characters of printed output returned per code action (the
            local executor's default); longer output is truncated in the middle.

    Raises:
        ExecutorUnavailableError: during a run, when the sandbox can't be reached or restarted. It stops the run.
    """

    def __init__(
        self,
        additional_imports: list[str],
        logger,
        allow_pickle: bool = False,
        workspace_client: Any | None = None,
        sandbox_id: str | None = None,
        image_uri: str | None = None,
        inactivity_timeout: int = 600,
        execution_timeout: int = 120,
        startup_timeout: int = 300,
        tags: dict[str, str] | None = None,
        keep_sandbox: bool = False,
        max_output_chars: int = 50_000,
    ):
        super().__init__(additional_imports, logger, allow_pickle)
        self.max_output_chars = int(max_output_chars)
        self.workspace_client = tag_workspace_client(workspace_client or default_workspace_client())
        self.execution_timeout = int(execution_timeout)
        self.startup_timeout = int(startup_timeout)
        self.keep_sandbox = keep_sandbox
        self.sandbox_id = sandbox_id or f"smolagents-{uuid.uuid4().hex[:16]}"
        self.sandbox_name: str | None = None
        # The latest tool definitions and variables, replayed if the REPL restarts.
        self._bootstrap: dict[str, list[str]] = {"tools": [], "variables": []}
        self._recording: str | None = None
        self._home: str | None = None
        # Kept so a sandbox deleted while this executor was idle can be replaced with the same settings.
        self._additional_imports = list(additional_imports)
        self._inactivity_timeout = int(inactivity_timeout)
        self._image_uri = image_uri
        self._tags = {CREATED_BY_TAG: CREATED_BY_VALUE, **(tags or {})}

        try:
            started = time.monotonic()
            self._create_sandbox()
            self.logger.log(
                f"Databricks Sandbox {self.sandbox_name} is running ({time.monotonic() - started:.1f}s)",
                level=LogLevel.INFO,
            )
        except Exception as e:
            self.keep_sandbox = False  # nobody holds a handle to a sandbox that failed to start
            self.cleanup()
            raise RuntimeError(f"Failed to start the Databricks Sandbox executor: {e}") from e

    # -- REPL lifecycle ----------------------------------------------------------------------------------
    def _create_sandbox(self) -> None:
        """Create the sandbox, wait until it runs, start the REPL and install the packages."""
        self.logger.log(f"Creating Databricks Sandbox {self.sandbox_id}...", level=LogLevel.INFO)
        self.sandbox_name = sb.create(
            self.workspace_client,
            self.sandbox_id,
            inactivity_timeout_s=self._inactivity_timeout,
            image_uri=self._image_uri,
            display_name="smolagents code executor",
            tags={**self._tags, "smolagents_sandbox_id": self.sandbox_id},
        )
        sb.wait_for_state(
            self.workspace_client,
            self._name,
            sb.SandboxState.SANDBOX_STATE_RUNNING,
            timeout_s=self.startup_timeout,
            fail_if_stopped=True,
        )
        self._home = None
        self._start_repl()
        self.installed_packages = self.install_packages(self._additional_imports)

    @property
    def _name(self) -> str:
        if not self.sandbox_name:
            raise RuntimeError("The Databricks Sandbox executor was cleaned up")
        return self.sandbox_name

    def _paths(self) -> dict[str, str]:
        home = self._home or "/home/sandbox-agent"
        base = f"{home}/.smolagents"
        return {
            "base": base,
            "venv_python": f"{base}/venv/bin/python",
            "server": f"{base}/repl_server.py",
            "client": f"{base}/repl_client.py",
            "socket": f"{base}/run/repl.sock",
            "ready": f"{base}/run/ready",
            "pid": f"{base}/run/repl.pid",
            "log": f"{base}/run/repl.log",
            "code": f"{base}/run/code.py",
        }

    def _start_repl(self) -> None:
        w, name = self.workspace_client, self._name
        if self._home is None:
            self._home = (
                sb.run(w, name, 'printf %s "$HOME"').stdout or ""
            ).strip() or "/home/sandbox-agent"
        paths = self._paths()
        # The image has uv but no pip; the venv sees its preinstalled packages and installs new ones without root.
        sb.run(
            w,
            name,
            f"set -e; mkdir -p -m 700 {shlex.quote(paths['base'])} {shlex.quote(paths['base'] + '/run')}; "
            f"[ -x {shlex.quote(paths['venv_python'])} ] || "
            f"uv venv --quiet --system-site-packages --python /usr/bin/python3 {shlex.quote(paths['base'] + '/venv')}",
            timeout_s=self.startup_timeout,
        )
        sb.upload_text(w, name, paths["server"], REPL_SERVER_SOURCE, mode="600")
        sb.upload_text(w, name, paths["client"], REPL_CLIENT_SOURCE, mode="600")
        # Stop a previous REPL (for example one stuck in native code) before starting a new one.
        sb.run(
            w,
            name,
            f"p=$(cat {shlex.quote(paths['pid'])} 2>/dev/null); "
            f'if [ -n "$p" ] && ps -p "$p" -o command= 2>/dev/null | grep -qF -- {shlex.quote(paths["server"])}; '
            'then kill -9 "$p" 2>/dev/null; fi; '
            f"rm -f {shlex.quote(paths['ready'])} {shlex.quote(paths['socket'])}",
            check=False,
        )
        command = " ".join(
            shlex.quote(part)
            for part in [
                paths["venv_python"],
                "-I",
                "-u",
                paths["server"],
                paths["socket"],
                paths["ready"],
            ]
        )
        sb.start_detached(w, name, command, log_path=paths["log"], pid_path=paths["pid"], envs={})
        deadline = time.monotonic() + self.startup_timeout
        while time.monotonic() < deadline:
            out = sb.run(
                w,
                name,
                f"[ -e {shlex.quote(paths['ready'])} ] && echo READY || "
                f"(kill -0 $(cat {shlex.quote(paths['pid'])}) 2>/dev/null && echo WAITING || echo DEAD)",
                check=False,
            ).stdout
            state = (out or "").strip()
            if state == "READY":
                return
            if state == "DEAD":
                log = sb.run(w, name, f"tail -n 40 {shlex.quote(paths['log'])}", check=False).stdout
                raise RuntimeError(f"the sandbox REPL exited during start-up:\n{log}")
            time.sleep(0.5)
        raise TimeoutError(f"the sandbox REPL did not start within {self.startup_timeout}s")

    # -- code execution ----------------------------------------------------------------------------------
    def _send(self, code: str) -> dict[str, Any]:
        """Run ``code`` in the REPL; return its JSON reply. Raises ``_ReplDown`` if the REPL is gone."""
        paths = self._paths()
        envs = {
            "DBX_TIMEOUT": str(self.execution_timeout),
            "DBX_MAX_LOGS": str(self.max_output_chars),
        }
        encoded = base64.b64encode(code.encode("utf-8")).decode("ascii")
        script = " ".join(
            shlex.quote(part)
            for part in [paths["venv_python"], "-I", paths["client"], paths["socket"]]
        )
        try:
            if len(encoded) <= sb.UPLOAD_B64_CHUNK:
                envs["DBX_CODE_B64"] = encoded
            else:  # too large for one environment variable: stage it as a file (the client deletes it)
                sb.upload_text(self.workspace_client, self._name, paths["code"], code, mode="600")
                envs["DBX_CODE_FILE"] = paths["code"]
            response = sb.run(
                self.workspace_client,
                self._name,
                script,
                envs=envs,
                timeout_s=self.execution_timeout + 30,
                check=False,
            )
        except Exception as error:
            # The platform stops an idle sandbox (inactivity_timeout); its processes are gone after a restart.
            try:
                state = sb.state_of(self.workspace_client, self._name)
            except (
                NotFound
            ) as gone:  # deleted while idle (e.g. by cleanup_sandboxes): recovery replaces it
                raise _ReplDown(during=False, detail="sandbox was deleted") from gone
            except Exception as state_error:
                raise ExecutorUnavailableError(
                    f"Databricks Sandbox {self._name} is unavailable: {type(error).__name__}: {str(error)[:500]}"
                ) from state_error
            if state in (
                sb.SandboxState.SANDBOX_STATE_STOPPED,
                sb.SandboxState.SANDBOX_STATE_STOPPING,
            ):
                raise _ReplDown(during=False, detail=f"sandbox was {state.value}") from error
            raise ExecutorUnavailableError(
                f"Databricks Sandbox {self._name} is unavailable: {type(error).__name__}: {str(error)[:500]}"
            ) from error
        completed = response.status == sb.ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_COMPLETED
        stdout = (response.stdout or "").strip()
        if response.status == sb.ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_TIMED_OUT:
            raise _ReplDown(
                during=True, detail="code ran past the execution timeout", timed_out=True
            )
        if completed and response.exit_code in (3, 4) and stdout.startswith('{"server_'):
            raise _ReplDown(during=response.exit_code == 4, detail=stdout)
        if not completed or response.exit_code != 0:
            raise ExecutorUnavailableError(
                f"Databricks Sandbox command failed (status={response.status}, exit={response.exit_code}): "
                f"{(response.stderr or stdout)[-2000:]}"
            )
        if getattr(response, "truncated", False):
            raise AgentError(
                "The code ran, but its result was too large to return from the sandbox. Return or print a smaller "
                "value (for example a summary or the first rows), or save large results to a file.",
                self.logger,
            )
        try:
            reply = json.loads(stdout)
        except ValueError as error:
            raise ExecutorUnavailableError(
                f"Databricks Sandbox {self._name} returned an unreadable reply: {stdout[:200]!r}"
            ) from error
        if isinstance(reply, dict) and "server_error" in reply:
            # The REPL itself failed while handling this action; the code may not have run, and its state is intact.
            raise AgentError(
                "The sandbox's Python process hit an internal error while handling this code, so it may not have "
                "run (this was not caused by the code). Variables from earlier steps are still available; run it "
                f"again. Detail: {str(reply['server_error'])[-300:]}",
                self.logger,
            )
        return reply

    def _recover(self) -> bool:
        """Start the sandbox if it stopped (or replace it if it was deleted), restart the REPL and restore tools
        and variables. Returns whether the sandbox was replaced, so files written earlier are gone too."""
        self.logger.log("The sandbox Python process is gone; restarting it.", level=LogLevel.INFO)
        replaced = False
        try:
            sb.ensure_running(self.workspace_client, self._name, timeout_s=self.startup_timeout)
            self._start_repl()
        except NotFound:
            # Deleted while this executor was idle, for example by cleanup_sandboxes() in another process.
            self.logger.log(
                f"Databricks Sandbox {self.sandbox_name} no longer exists; creating a new one.",
                level=LogLevel.INFO,
            )
            self.sandbox_id = f"smolagents-{uuid.uuid4().hex[:16]}"
            self._create_sandbox()
            replaced = True
        for code in [*self._bootstrap["tools"], *self._bootstrap["variables"]]:
            error = self._send(code).get("error")
            if error:
                raise RuntimeError(
                    f"restoring tools and variables failed: {error.get('name')}: {error.get('value')}"
                )
        return replaced

    def _run(self, code: str) -> dict[str, Any]:
        try:
            return self._send(code)
        except _ReplDown as down:
            try:
                replaced = self._recover()
            except ExecutorUnavailableError:
                raise
            except Exception as error:
                raise ExecutorUnavailableError(
                    f"Databricks Sandbox {self._name} could not be restarted: {type(error).__name__}: {str(error)[:500]}"
                ) from error
            if down.during:
                what = (
                    f"ran past the {self.execution_timeout}s execution timeout"
                    if down.timed_out
                    else "made the Python process in the sandbox exit"
                )
                raise AgentError(
                    f"This code {what}, so the process was restarted: variables and imports defined earlier are "
                    "lost (tools are still available). Re-create what you need.",
                    self.logger,
                ) from down
        lost = (
            "variables and files from earlier steps are lost"
            if replaced
            else "variables defined in earlier steps are lost"
        )
        restarted = (
            "the sandbox was replaced (the old one was deleted)"
            if replaced
            else "the sandbox Python process was restarted"
        )
        # The REPL was gone before this action ran (e.g. the idle sandbox was stopped): run it on the fresh one.
        try:
            reply = self._send(code)
        except _ReplDown as again:
            raise ExecutorUnavailableError(
                f"Databricks Sandbox {self._name} stopped again right after a restart: {again}"
            ) from again
        note = f"[Note: {restarted}; {lost}.]\n"
        reply["logs"] = note + (reply.get("logs") or "")
        return reply

    def _run_code(self, code: str) -> CodeOutput:
        """
        Execute Python code in the Databricks Sandbox and return the result.

        Args:
            code (`str`): Python code to execute.

        Returns:
            `CodeOutput`: Code output containing the result, logs, and whether it is the final answer.
        """
        if not self.sandbox_name:
            raise RuntimeError("The Databricks Sandbox executor was cleaned up")
        reply = self._run(code)
        if self._recording:
            self._bootstrap[self._recording].append(code)
        logs = truncate_content(reply.get("logs") or "", max_length=self.max_output_chars)
        error = reply.get("error")
        if error:
            if error.get("name") == RemotePythonExecutor.FINAL_ANSWER_EXCEPTION:
                final_answer = self._deserialize_final_answer(
                    error.get("value", ""), self.allow_pickle
                )
                return CodeOutput(output=final_answer, logs=logs, is_final_answer=True)
            raise AgentError(
                f"{logs}\nExecuting code yielded an error:\n{error.get('name')}\n{error.get('value')}\n"
                f"{error.get('traceback', '')}",
                self.logger,
            )
        result = reply.get("result") or {}
        if result.get("type") == "image":
            image = PIL.Image.open(BytesIO(base64.b64decode(result["data"])))
            return CodeOutput(output=image, logs=logs, is_final_answer=False)
        if result.get("type") == "text":
            return CodeOutput(output=result.get("data"), logs=logs, is_final_answer=False)
        return CodeOutput(output=None, logs=logs, is_final_answer=False)

    def run_code_raise_errors(self, code: str) -> CodeOutput:
        """
        Execute Python code in the Databricks Sandbox and return the result.

        Args:
            code (`str`): Python code to execute.

        Returns:
            `CodeOutput`: Code output containing the result, logs, and whether it is the final answer.
        """
        with _tracing.span("DatabricksSandbox.run_code", "TOOL", {"code": code}) as live:
            output = self._run_code(code)
            live.set_outputs(
                {
                    "logs": output.logs,
                    "output": repr(output.output)[:2000],
                    "is_final_answer": output.is_final_answer,
                }
            )
            return output

    def _patch_final_answer_with_exception(self, final_answer_tool):
        """The base behaviour, made safe to repeat and free of side effects on the tool class.

        - ``CodeAgent.run()`` sends the tools on every run. Patching an already patched ``final_answer`` again breaks
          it in the sandbox (``NameError: allow_pickle_setting``, smolagents #2873), so the tool's original class is
          restored first.
        - Some smolagents versions set ``__source__`` on the tool class's own ``forward`` function (shared by every
          instance in the process), after which an agent saved in that process no longer reloads. When that happens,
          the patched class gets its own copy of the function and the original is restored.
        """
        unpatched = getattr(type(final_answer_tool), "_unpatched_class", None)
        if unpatched is not None:
            final_answer_tool.__class__ = unpatched
        original_class = type(final_answer_tool)
        original = final_answer_tool.forward.__func__
        sentinel = object()
        previous = original.__dict__.get("__source__", sentinel)
        super()._patch_final_answer_with_exception(final_answer_tool)
        patched_class = type(final_answer_tool)
        patched_class._unpatched_class = (
            original_class  # a class is callable, so it is never serialized as source
        )
        if original.__dict__.get("__source__", sentinel) is previous:
            return  # this smolagents version leaves the original function alone
        copy = types.FunctionType(
            original.__code__,
            original.__globals__,
            "_forward",
            original.__defaults__,
            original.__closure__,
        )
        copy.__dict__.update(
            original.__dict__
        )  # includes the `def _forward(` source the base just set
        copy.__kwdefaults__, copy.__doc__ = original.__kwdefaults__, original.__doc__
        copy.__annotations__ = dict(getattr(original, "__annotations__", {}))
        patched_class._forward = copy
        if previous is sentinel:
            original.__dict__.pop("__source__", None)
        else:
            original.__source__ = previous

    def send_tools(self, tools: dict[str, Tool]):
        self._record("tools", super().send_tools, tools)

    def send_variables(self, variables: dict[str, Any]):
        self._record("variables", super().send_variables, variables)

    def _record(self, kind: str, send: Any, payload: dict[str, Any]) -> None:
        # CodeAgent.run() sends tools and variables on every run: keep only the latest set for replay.
        self._bootstrap[kind] = []
        self._recording = kind
        try:
            send(payload)
        finally:
            self._recording = None

    def install_packages(self, additional_imports: list[str]) -> list[str]:
        packages = _packages_for(additional_imports)
        if not packages:
            return []
        paths = self._paths()
        python = shlex.quote(paths["venv_python"])
        # Skip what the image already has (numpy, pandas, PIL... are preinstalled): check the import names.
        by_import = {
            _DISTRIBUTION_NAMES_REVERSED.get(package, package).replace("-", "_"): package
            for package in packages
        }
        check = (
            "import importlib.util, json, sys; "
            "print(json.dumps([m for m in sys.argv[1:] if importlib.util.find_spec(m) is None]))"
        )
        response = sb.run(
            self.workspace_client,
            self._name,
            f"{python} -I -c {shlex.quote(check)} " + " ".join(shlex.quote(m) for m in by_import),
            check=False,
        )
        try:
            missing = [by_import[m] for m in json.loads((response.stdout or "").strip())]
        except (ValueError, KeyError, TypeError):
            missing = packages
        if missing:
            self.logger.log(
                f"Installing packages in the sandbox: {', '.join(missing)}", level=LogLevel.INFO
            )
            response = sb.run(
                self.workspace_client,
                self._name,
                f"uv pip install --quiet --python {python} "
                + " ".join(shlex.quote(p) for p in missing),
                timeout_s=max(self.startup_timeout, 300),
                check=False,
            )
            if response.exit_code != 0:
                raise RuntimeError(
                    f"Could not install {missing} in the sandbox: {(response.stderr or response.stdout or '')[-2000:]}"
                )
        return packages

    # -- cleanup -------------------------------------------------------------------------------------------
    def cleanup(self):
        """Delete the sandbox (unless `keep_sandbox=True`). Safe to call more than once; retries a failed delete."""
        name = self.sandbox_name
        if not name:
            return
        if self.keep_sandbox:
            self.sandbox_name = None
            self.logger.log(f"Keeping Databricks Sandbox {name}", level=LogLevel.INFO)
            return
        try:
            self.logger.log(f"Deleting Databricks Sandbox {name}...", level=LogLevel.INFO)
            sb.delete_quietly(self.workspace_client, name)
            self.sandbox_name = None
        except Exception as e:  # keep the name so a later cleanup() can try again
            self.logger.log_error(f"Error deleting Databricks Sandbox {name}: {e}")

    def delete(self):
        """Alias of `cleanup()` (other smolagents executors expose both)."""
        self.cleanup()


def _epoch_s(value: Any) -> float | None:
    """A protobuf ``Timestamp`` (what the SDK returns) or ``datetime`` in epoch seconds, or None."""
    if value is None:
        return None
    if hasattr(value, "seconds") and hasattr(value, "nanos"):
        return value.seconds + value.nanos / 1e9 if value.seconds else None
    if hasattr(value, "timestamp"):
        return value.timestamp()
    return None


def cleanup_sandboxes(
    workspace_client: Any, *, older_than_s: float = 3600, dry_run: bool = False
) -> list[str]:
    """Delete sandboxes this executor created (tag ``created_by=smolagents``) and return their names.

    Use it to remove sandboxes leaked by processes that exited without ``cleanup()``; a leaked sandbox stops by
    itself after its ``inactivity_timeout``. Only sandboxes the caller can see are considered. By default only
    stopped sandboxes whose last change (create, start or stop) is more than ``older_than_s`` seconds ago are
    deleted; running sandboxes are kept.

    A stopped sandbox isn't necessarily abandoned: an idle executor's sandbox stops after ``inactivity_timeout`` and
    may be wanted again. If cleanup deletes it, that executor creates a new sandbox on its next action and tells the
    model that variables and files from earlier steps are lost.

    ``older_than_s=0`` deletes every tagged sandbox, running or not. Don't use it where other agents share the same
    identity (for example one service principal for several apps).
    """
    deleted: list[str] = []
    now = time.time()
    for sandbox in workspace_client.sandbox.list_sandboxes():
        if sb.tags_of(sandbox).get(CREATED_BY_TAG) != CREATED_BY_VALUE or not sandbox.name:
            continue
        if older_than_s > 0:
            state = getattr(getattr(sandbox, "status", None), "state", None)
            changed_s = _epoch_s(getattr(sandbox, "update_time", None)) or _epoch_s(
                getattr(sandbox, "create_time", None)
            )
            if state != sb.SandboxState.SANDBOX_STATE_STOPPED or changed_s is None:
                continue
            if now - changed_s < older_than_s:
                continue
        if not dry_run:
            sb.delete_quietly(workspace_client, sandbox.name)
        deleted.append(sandbox.name)
    return deleted
