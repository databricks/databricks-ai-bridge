"""Warm mode: run `agentbricks eval` commands in a process that has already loaded the CLI.

A cold `agentbricks eval` command spends about 2.5 s importing the CLI, MLflow and the Databricks
SDK before doing any work, and most eval commands do well under a second of work. With
`AGENTBRICKS_WARM=1`, the first eval command starts a per-user server in the background, and later
eval commands connect to it over a private Unix socket. Each command runs in its own process, so
commands never share state, with the caller's terminal, arguments, working directory and
environment. The project code being evaluated is imported fresh for each command.

On Linux the server imports everything once and forks a copy per command. macOS does not support
forking a process that has used system frameworks, such as the proxy lookup every HTTPS request
makes, and the copy can crash on its first request. There the server instead keeps `_SPARES`
freshly started processes that have imported everything, and hands each command to one of them.

The exit code goes back to the caller as soon as the command finishes, before telemetry is uploaded.

The server listens in a 0700 directory, keys its socket on the installed code, and exits after
`_IDLE_TIMEOUT_S` without a command or `_MAX_LIFETIME_S` in total. Any failure to reach it runs the
command the normal way. POSIX only.

This module is imported on every invocation, so it imports only the standard library at module load.
"""

from __future__ import annotations

import hashlib
import json
import os
import signal
import socket
import struct
import sys
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from subprocess import Popen

ENABLE_ENV = "AGENTBRICKS_WARM"
_CHILD_ENV = "AGENTBRICKS_WARM_CHILD"
# Optional file for the server's stderr, to debug a server that does not start.
_LOG_ENV = "AGENTBRICKS_WARM_LOG"
# "1" runs commands in spare processes and "0" in forked copies; the default depends on the OS.
_SPARE_PROCESSES_ENV = "AGENTBRICKS_WARM_SPARE_PROCESSES"
_SPARES = 2
# How long a command waits for a spare process to finish loading before it runs the normal way.
_SPARE_WAIT_S = 30
_IDLE_TIMEOUT_S = 15 * 60
_MAX_LIFETIME_S = 2 * 60 * 60
_STARTING_GRACE_S = 30
_HEADER = struct.Struct("!I")
_ROOT_OPTIONS_WITH_VALUE = {"-p", "--profile", "-o", "--output"}
_ROOT_EXITING_OPTIONS = {"-h", "--help", "--version"}
_PRELOAD = (
    "databricks_agentbricks.cli.app",
    "databricks_agentbricks.cli.eval",
    "mlflow",
    "mlflow.genai",
    "mlflow.genai.evaluation.harness",
    "databricks.agents",
)


def _enabled() -> bool:
    value = os.environ.get(ENABLE_ENV, "").strip().lower()
    return value not in {"", "0", "false", "no", "off"} and os.environ.get(_CHILD_ENV) is None


def _is_eval_command(argv: list[str]) -> bool:
    """Whether `argv` (without the program name) runs an `agentbricks eval` command or root help."""
    index = 0
    while index < len(argv):
        arg = argv[index]
        if arg in _ROOT_EXITING_OPTIONS:
            return True
        if arg in _ROOT_OPTIONS_WITH_VALUE:
            index += 2
            continue
        if arg.startswith(("--profile=", "--output=")) or (
            arg[:2] in ("-p", "-o") and len(arg) > 2
        ):
            index += 1
            continue
        return arg == "eval"
    return False


def _runtime_dir() -> str:
    base = os.environ.get("AGENTBRICKS_CONFIG_HOME") or os.path.join(
        os.path.expanduser("~"), ".agentbricks"
    )
    return os.path.join(base, "run")


def _code_key() -> str:
    """Identify the installed code: a server started from other code must not serve this caller."""
    digest = hashlib.sha256(sys.executable.encode())
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    roots = [package_root, os.path.join(os.path.dirname(package_root), "databricks_agentkit")]
    for root in roots:
        for directory, _dirs, files in os.walk(root):
            for name in sorted(files):
                if name.endswith(".py"):
                    path = os.path.join(directory, name)
                    try:
                        digest.update(f"{path}:{os.stat(path).st_mtime_ns}".encode())
                    except OSError:
                        pass
    for module_dir in _site_package_dirs():
        try:
            digest.update(f"{module_dir}:{os.stat(module_dir).st_mtime_ns}".encode())
        except OSError:
            pass
    return digest.hexdigest()[:24]


def _site_package_dirs() -> list[str]:
    package_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    return [package_root, *[p for p in sys.path if p.endswith("site-packages")]]


# AF_UNIX paths are limited to 104 bytes on macOS and 108 on Linux, including the terminator.
_MAX_SOCKET_PATH = 100


def _socket_path() -> str:
    name = f"eval-{_code_key()}.sock"
    path = os.path.join(_runtime_dir(), name)
    if len(path.encode()) <= _MAX_SOCKET_PATH:
        return path
    return os.path.join(f"/tmp/agentbricks-{os.getuid()}", name)


def _private_dir(directory: str) -> bool:
    """Create `directory` as 0700, and confirm this user owns it and no one else can enter it."""
    os.makedirs(directory, mode=0o700, exist_ok=True)
    status = os.lstat(directory)
    if status.st_uid != os.getuid() or not os.path.isdir(directory) or os.path.islink(directory):
        return False
    if status.st_mode & 0o077:
        os.chmod(directory, 0o700)
    return True


def try_run(argv: list[str]) -> int | None:
    """Run the command through the warm server and return its exit code, or None to run it here."""
    if os.name != "posix" or not _enabled() or not _is_eval_command(argv):
        return None
    path = _socket_path()
    connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        connection.connect(path)
    except OSError:
        connection.close()
        _start_server(path)
        return None
    try:
        return _run_remote(connection, argv)
    except OSError:
        return None
    finally:
        connection.close()


def _run_remote(connection: socket.socket, argv: list[str]) -> int | None:
    request = json.dumps(
        {
            "argv": [sys.argv[0], *argv],
            "cwd": os.getcwd(),
            "env": dict(os.environ),
            "umask": _current_umask(),
        }
    ).encode()
    socket.send_fds(connection, [_HEADER.pack(len(request)) + request], [0, 1, 2])
    reader = connection.makefile("rb")
    started = reader.readline()
    if not started:
        return None
    child = json.loads(started).get("pid")
    previous = {}

    def forward(signum, _frame):
        try:
            os.kill(child, signum)
        except OSError:
            pass

    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        previous[signum] = signal.signal(signum, forward)
    try:
        finished = reader.readline()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    if not finished:
        # The process running the command died before reporting, for example from a signal.
        sys.stderr.write(
            f"error: The warm-mode process running this command (pid {child}) exited before it "
            "finished.\n"
            f"Run the command again with {ENABLE_ENV}=0 to run it directly, and set "
            f"{_LOG_ENV}=<file> to keep warm-mode errors.\n"
        )
        return 1
    return int(json.loads(finished).get("exit", 1))


def _current_umask() -> int:
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def _start_server(path: str) -> None:
    import subprocess

    runtime = os.path.dirname(path)
    try:
        if not _private_dir(runtime):
            return
        marker = path + ".starting"
        try:
            if time.time() - os.stat(marker).st_mtime < _STARTING_GRACE_S:
                return
            os.unlink(marker)
        except FileNotFoundError:
            pass
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except OSError:
        return
    environment = dict(os.environ)
    # macOS aborts a forked child that initializes Objective-C classes unless this is set at start.
    environment["OBJC_DISABLE_INITIALIZE_FORK_SAFETY"] = "YES"
    environment.pop(_CHILD_ENV, None)
    log = os.environ.get(_LOG_ENV)
    try:
        errors = open(log, "ab") if log else subprocess.DEVNULL
    except OSError:
        errors = subprocess.DEVNULL
    try:
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                "from databricks_agentbricks.cli.warm import serve; serve()",
                path,
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=errors,
            start_new_session=True,
            close_fds=True,
            env=environment,
        )
    except OSError:
        try:
            os.unlink(marker)
        except OSError:
            pass


def _uses_spare_processes() -> bool:
    value = os.environ.get(_SPARE_PROCESSES_ENV)
    if value in {"0", "1"}:
        return value == "1"
    return sys.platform == "darwin"


def _prepare_process() -> None:
    """Load what every eval command needs, as a server or spare process."""
    # `python -c` puts the working directory first on sys.path; a console script puts its own
    # directory there. Match the console script so commands never import from the server's cwd.
    sys.path[0] = os.path.dirname(sys.executable)
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import importlib

    for name in _PRELOAD:
        try:
            importlib.import_module(name)
        except Exception:  # Optional extras, such as databricks-agents, may be missing.
            pass
    try:
        from databricks_agentbricks.cli import eval as eval_cli

        for group in ("traces", "scorers", "datasets"):
            eval_cli._mlflow_cli_group(group)
        from databricks_agentbricks.clients import sdk_session_cache

        sdk_session_cache.install()
    except Exception:
        pass


def serve() -> None:
    """Server entry point: listen, and run each command in a forked copy or a spare process."""
    path = sys.argv[1]
    spares = _Spares() if _uses_spare_processes() else None
    if spares is None:
        _prepare_process()
    else:
        sys.path[0] = os.path.dirname(sys.executable)
        spares.fill()

    if not _private_dir(os.path.dirname(path)):
        return
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    # Bind under a short name, then rename into place so callers never see a half-ready socket.
    temporary = os.path.join(os.path.dirname(path), f".{os.getpid()}.tmp")
    mask = os.umask(0o177)
    try:
        listener.bind(temporary)
    finally:
        os.umask(mask)
    os.replace(temporary, path)
    identity = os.stat(path).st_ino
    _write_private(path + ".pid", str(os.getpid()))
    signal.signal(signal.SIGTERM, _stop_listening)
    listener.listen(16)
    listener.settimeout(_IDLE_TIMEOUT_S)
    try:
        os.unlink(path + ".starting")
    except OSError:
        pass
    started = time.monotonic()
    try:
        while time.monotonic() - started < _MAX_LIFETIME_S:
            if spares is None:
                _reap_children()
            else:
                spares.fill()
            try:
                connection, _address = listener.accept()
            except socket.timeout:
                break
            except (InterruptedError, _StopServing):
                if _stopping:
                    break
                continue
            if not _same_user(connection):
                connection.close()
                continue
            if spares is not None:
                # With no spare ready in time, closing the connection makes the caller run the
                # command itself.
                spares.hand_off(connection)
                connection.close()
                continue
            child = os.fork()
            if child == 0:
                listener.close()
                _run_child(connection)
            connection.close()
    finally:
        if spares is not None:
            spares.close()
        try:
            if os.stat(path).st_ino == identity:
                os.unlink(path)
                os.unlink(path + ".pid")
        except OSError:
            pass


class _Spares:
    """Freshly started processes that have loaded the CLI and each wait to run one command."""

    def __init__(self) -> None:
        self._loading: list[tuple[Popen, socket.socket]] = []
        self._ready: list[tuple[Popen, socket.socket]] = []
        self._running: list[Popen] = []

    def fill(self) -> None:
        self._running = [process for process in self._running if process.poll() is None]
        self._collect(timeout=0)
        while len(self._loading) + len(self._ready) < _SPARES:
            self._loading.append(self._start())

    def hand_off(self, connection: socket.socket) -> bool:
        deadline = time.monotonic() + _SPARE_WAIT_S
        while True:
            self._collect(timeout=0)
            while self._ready:
                process, control = self._ready.pop(0)
                try:
                    socket.send_fds(control, [b"C"], [connection.fileno()])
                except OSError:
                    _discard(process, control)
                    continue
                control.close()
                self._running.append(process)
                self.fill()
                return True
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            if not self._loading:
                self.fill()
            self._collect(timeout=min(remaining, 1.0))

    def close(self) -> None:
        for process, control in self._loading + self._ready:
            _discard(process, control)
        self._loading, self._ready = [], []

    def _start(self) -> tuple[Popen, socket.socket]:
        import subprocess

        parent, child = socket.socketpair()
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-c",
                    "from databricks_agentbricks.cli.warm import spare; spare()",
                    str(child.fileno()),
                ],
                pass_fds=[child.fileno()],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
            )
        finally:
            child.close()
        return process, parent

    def _collect(self, timeout: float) -> None:
        """Move spares that finished loading to ready, and drop any that exited."""
        import select

        waiting = self._loading + self._ready
        if not waiting:
            return
        readable, _, _ = select.select([control for _process, control in waiting], [], [], timeout)
        for entry in waiting:
            process, control = entry
            if control not in readable:
                continue
            try:
                signal_byte = control.recv(1)
            except OSError:
                signal_byte = b""
            if entry in self._loading:
                self._loading.remove(entry)
            else:
                self._ready.remove(entry)
            if signal_byte == b"R":
                self._ready.append(entry)
            else:
                _discard(process, control)


def _discard(process: Popen, control: socket.socket) -> None:
    control.close()
    try:
        process.terminate()
        process.wait(timeout=5)
    except Exception:
        pass


def spare() -> None:
    """Spare process entry point: load the CLI, say so, then run the one command handed over."""
    control = socket.socket(fileno=int(sys.argv[1]))
    _prepare_process()
    try:
        control.sendall(b"R")
        _message, fds, _flags, _address = socket.recv_fds(control, 1, 1)
    except OSError:
        os._exit(0)
    control.close()
    if not fds:
        os._exit(0)
    _run_child(socket.socket(fileno=fds[0]))


class _StopServing(Exception):
    pass


_stopping = False


def _stop_listening(_signum, _frame) -> None:
    global _stopping
    _stopping = True
    raise _StopServing()


def stop_server() -> bool:
    """Stop the warm server for the installed code, if one is running. Returns whether one was."""
    try:
        with open(_socket_path() + ".pid", encoding="utf-8") as source:
            pid = int(source.read().strip())
        os.kill(pid, signal.SIGTERM)
    except (OSError, ValueError):
        return False
    return True


def _write_private(path: str, text: str) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(descriptor, "w", encoding="utf-8") as output:
        output.write(text)


def _reap_children() -> None:
    while True:
        try:
            pid, _status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def _same_user(connection: socket.socket) -> bool:
    option = getattr(socket, "SO_PEERCRED", None)
    if option is None:
        return True  # The 0700 runtime directory is the boundary on platforms without peer creds.
    credentials = connection.getsockopt(socket.SOL_SOCKET, option, struct.calcsize("3i"))
    _pid, uid, _gid = struct.unpack("3i", credentials)
    return uid == os.getuid()


def _receive_request(connection: socket.socket) -> tuple[dict, list[int]]:
    data, fds, _flags, _address = socket.recv_fds(connection, 1 << 16, 3)
    while len(data) < _HEADER.size:
        chunk = connection.recv(1 << 16)
        if not chunk:
            raise ConnectionError("incomplete request")
        data += chunk
    (length,) = _HEADER.unpack_from(data)
    body = data[_HEADER.size :]
    while len(body) < length:
        chunk = connection.recv(1 << 16)
        if not chunk:
            raise ConnectionError("incomplete request")
        body += chunk
    return json.loads(body[:length]), list(fds)


def _exit_code(code: object) -> int:
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    sys.stderr.write(f"{code}\n")
    return 1


def _run_child(connection: socket.socket) -> None:
    code = 1
    try:
        request, fds = _receive_request(connection)
        if len(fds) != 3:
            raise ConnectionError("expected the caller's stdin, stdout and stderr")
        for target, fd in zip((0, 1, 2), fds, strict=True):
            os.dup2(fd, target)
            os.close(fd)
        connection.sendall(json.dumps({"pid": os.getpid()}).encode() + b"\n")
        os.chdir(request["cwd"])
        os.umask(int(request["umask"]))
        os.environ.clear()
        os.environ.update(request["env"])
        os.environ[_CHILD_ENV] = "1"
        sys.argv = list(request["argv"])
        _reopen_stdio()
        signal.signal(signal.SIGINT, signal.default_int_handler)
        for signum in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(signum, signal.SIG_DFL)

        from databricks_agentbricks.cli.app import main
        from databricks_agentbricks.presentation import render
        from databricks_agentbricks.telemetry import background

        render.reset_consoles()
        background.defer()
        try:
            main()
            code = 0
        except SystemExit as exit_:
            code = _exit_code(exit_.code)
        except KeyboardInterrupt:
            code = 130
        _finish_like_interpreter_exit()
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        connection.sendall(json.dumps({"exit": code}).encode() + b"\n")
        connection.close()
        # The caller has its result; release its terminal, then upload telemetry.
        null = os.open(os.devnull, os.O_RDWR)
        for target in (0, 1, 2):
            os.dup2(null, target)
        background.flush()
    except BaseException:
        try:
            import traceback

            traceback.print_exc()
        except Exception:
            pass
    finally:
        os._exit(0)


def _reopen_stdio() -> None:
    """Wrap the caller's descriptors as a fresh interpreter would: line-buffered on a terminal."""
    encoding = "utf-8"
    sys.stdin = open(0, "r", encoding=encoding, closefd=False)
    sys.stdout = open(1, "w", encoding=encoding, buffering=1 if os.isatty(1) else -1, closefd=False)
    sys.stderr = open(
        2, "w", encoding=encoding, buffering=1, errors="backslashreplace", closefd=False
    )
    sys.__stdin__, sys.__stdout__, sys.__stderr__ = sys.stdin, sys.stdout, sys.stderr


def _finish_like_interpreter_exit() -> None:
    """Wait for non-daemon threads and run exit handlers, as interpreter shutdown would."""
    import atexit
    import threading

    shutdown = getattr(threading, "_shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            pass
    try:
        atexit._run_exitfuncs()
    except Exception:
        pass
