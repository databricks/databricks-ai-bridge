"""Source of the persistent Python REPL that runs inside a Databricks Sandbox.

Databricks Sandbox exposes command execution (``execute_command_sync``), not a Jupyter kernel, so the executor
keeps agent state alive with a small daemon: ``REPL_SERVER_SOURCE`` runs detached in the sandbox and executes
code in one persistent namespace, and ``REPL_CLIENT_SOURCE`` is run once per agent step to hand it the code
over a private Unix socket and print the JSON reply. Both are plain stdlib Python so they run on any sandbox
image, and they are uploaded as files, so nothing here is executed on the host.

Reply format (one JSON object):
    {"logs": str, "result": {"type": "none" | "text" | "image", "data": ...} | None,
     "error": {"name": str, "value": str, "traceback": str} | None}
"""

from __future__ import annotations

REPL_SERVER_SOURCE = r"""
import ast
import base64
import contextlib
import importlib
import io
import json
import os
import signal
import socket
import struct
import sys
import time
import traceback

MAX_LOG_CHARS = 1_000_000
MAX_TEXT_CHARS = 200_000

sock_path, ready_path = sys.argv[1], sys.argv[2]
namespace = {"__name__": "__main__", "__builtins__": __builtins__}


def recv_exact(conn, size):
    chunks = []
    while size:
        chunk = conn.recv(min(size, 1 << 20))
        if not chunk:
            raise ConnectionError("client closed the connection")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


def recv_msg(conn):
    (size,) = struct.unpack(">Q", recv_exact(conn, 8))
    return json.loads(recv_exact(conn, size).decode("utf-8"))


def send_msg(conn, obj):
    data = json.dumps(obj).encode("utf-8")
    conn.sendall(struct.pack(">Q", len(data)) + data)


def truncate(text, limit):
    if len(text) <= limit:
        return text
    return text[: limit // 2] + "\n...[output truncated]...\n" + text[-limit // 2 :]


def encode_result(value):
    if value is None:
        return {"type": "none", "data": None}
    try:
        import PIL.Image

        if isinstance(value, PIL.Image.Image):
            buffer = io.BytesIO()
            value.save(buffer, format="PNG")
            return {"type": "image", "data": base64.b64encode(buffer.getvalue()).decode("ascii")}
    except ImportError:
        pass
    try:
        text = repr(value)
    except Exception as error:
        text = f"<unrepresentable {type(value).__name__}: {error}>"
    return {"type": "text", "data": truncate(text, MAX_TEXT_CHARS)}


# Keeps the first and last `limit // 2` characters written, so a print loop can't fill the REPL's memory.
class BoundedOutput(io.TextIOBase):

    def __init__(self, limit):
        self.half = max(1, limit // 2)
        self.head, self.tail, self.dropped = [], "", 0
        self.head_size = 0

    def writable(self):
        return True

    def write(self, text):
        written = len(text)
        if self.head_size < self.half:
            take = text[: self.half - self.head_size]
            self.head.append(take)
            self.head_size += len(take)
            text = text[len(take) :]
        if text:
            self.tail += text
            if len(self.tail) > 2 * self.half:  # trim in batches so repeated small writes stay cheap
                self.dropped += len(self.tail) - self.half
                self.tail = self.tail[-self.half :]
        return written

    def getvalue(self):
        head = "".join(self.head)
        if not self.dropped:
            return head + self.tail
        return head + "\n...[output truncated]...\n" + self.tail[-self.half :]


# A BaseException, so model code's `except Exception:` can't swallow it (like smolagents' FinalAnswerException).
class ExecutionTimeout(BaseException):
    pass


def on_alarm(signum, frame):
    signal.alarm(2)  # fire again if the code catches this anyway (a bare `except:`), until the action ends
    raise ExecutionTimeout("code execution timed out")


def execute(code, timeout, max_logs=None):
    limit = min(MAX_LOG_CHARS, int(max_logs)) if max_logs else MAX_LOG_CHARS
    output = BoundedOutput(limit)
    result, error = None, None
    importlib.invalidate_caches()  # packages may have been installed since the last call
    signal.signal(signal.SIGALRM, on_alarm)
    if timeout:
        signal.alarm(int(timeout))
        # When this code action must end, so tools that wait (Genie One) can share its time and finish first.
        os.environ["DATABRICKS_SMOLAGENTS_STEP_DEADLINE"] = str(time.time() + int(timeout))
    else:
        os.environ.pop("DATABRICKS_SMOLAGENTS_STEP_DEADLINE", None)
    try:
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
            tree = ast.parse(code, mode="exec")
            last = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last = ast.Expression(tree.body.pop().value)
            exec(compile(tree, "<code>", "exec"), namespace)
            if last is not None:
                value = eval(compile(last, "<code>", "eval"), namespace)
                result = encode_result(value)
    except BaseException as exc:  # SystemExit, KeyboardInterrupt and FinalAnswerException included
        signal.alarm(0)  # the re-armed timeout must not fire while the error is reported
        name = type(exc).__name__
        value = exc.value if name == "FinalAnswerException" and hasattr(exc, "value") else str(exc)
        error = {"name": name, "value": str(value), "traceback": "".join(traceback.format_exception(exc))}
    finally:
        signal.alarm(0)
    # Cap the reply here too, so a large print can't exceed what the sandbox API returns in one response.
    return {"logs": truncate(output.getvalue(), limit), "result": result, "error": error}


def main():
    os.makedirs(os.path.dirname(sock_path), mode=0o700, exist_ok=True)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(sock_path)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    old_umask = os.umask(0o177)
    try:
        server.bind(sock_path)
    finally:
        os.umask(old_umask)
    server.listen(1)
    with open(ready_path, "w") as ready:
        ready.write(str(os.getpid()))
    while True:
        conn, _ = server.accept()
        with conn:
            try:
                request = recv_msg(conn)
                if request.get("op") == "ping":
                    send_msg(conn, {"ok": True, "pid": os.getpid()})
                    continue
                send_msg(conn, execute(request["code"], request.get("timeout"), request.get("max_logs")))
            except Exception:
                # Reply instead of closing silently, so the executor doesn't blame the model's code for it.
                detail = traceback.format_exc()
                print(detail, file=sys.stderr)
                with contextlib.suppress(Exception):
                    send_msg(conn, {"server_error": detail[-2000:]})


main()
"""

REPL_CLIENT_SOURCE = r"""
import base64
import json
import os
import socket
import struct
import sys

sock_path = sys.argv[1]
if os.environ.get("DBX_CODE_FILE"):
    path = os.environ["DBX_CODE_FILE"]
    with open(path, encoding="utf-8") as handle:
        code = handle.read()
    os.unlink(path)
else:
    code = base64.b64decode(os.environ.get("DBX_CODE_B64", "")).decode("utf-8")
request = {
    "op": os.environ.get("DBX_OP", "exec"),
    "code": code,
    "timeout": int(os.environ.get("DBX_TIMEOUT", "0")),
    "max_logs": int(os.environ.get("DBX_MAX_LOGS", "0")),
}


def recv_exact(conn, size):
    chunks = []
    while size:
        chunk = conn.recv(min(size, 1 << 20))
        if not chunk:
            raise ConnectionError("REPL server closed the connection")
        chunks.append(chunk)
        size -= len(chunk)
    return b"".join(chunks)


conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
try:
    conn.connect(sock_path)
except OSError as error:  # the REPL is not running: the code did not run
    print(json.dumps({"server_down": str(error)}))
    sys.exit(3)
try:
    data = json.dumps(request).encode("utf-8")
    conn.sendall(struct.pack(">Q", len(data)) + data)
    (size,) = struct.unpack(">Q", recv_exact(conn, 8))
    reply = recv_exact(conn, size).decode("utf-8")
except OSError as error:  # the REPL died while running the code
    print(json.dumps({"server_died": str(error)}))
    sys.exit(4)
sys.stdout.write(reply)
"""
