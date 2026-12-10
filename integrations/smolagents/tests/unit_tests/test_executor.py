import time
from types import SimpleNamespace

import PIL.Image
import pytest
from databricks.sdk.service.sandbox import SandboxState
from smolagents.default_tools import FinalAnswerTool
from smolagents.utils import AgentError

from databricks_smolagents import DatabricksSandboxExecutor, cleanup_sandboxes
from databricks_smolagents import sandbox as sb
from databricks_smolagents.executor import CREATED_BY_TAG, DatabricksExecutor, _packages_for


@pytest.fixture
def executor(fake_workspace, logger):
    ex = DatabricksExecutor(
        [], logger, workspace_client=fake_workspace, sandbox_id="smolagents-test"
    )
    yield ex
    ex.cleanup()


class TestPackagesFor:
    def test_maps_import_names_and_drops_stdlib(self):
        assert _packages_for(
            ["math", "numpy.linalg", "PIL", "sklearn", "*", "os.path", "numpy", "smolagents"]
        ) == [
            "numpy",
            "pillow",
            "scikit-learn",
        ]


class TestLifecycle:
    def test_creates_tagged_sandbox_and_starts_repl(self, executor, fake_workspace):
        sandbox = fake_workspace.sandbox.sandboxes["sandboxes/smolagents-test"]
        assert sandbox.metadata.custom_tags[CREATED_BY_TAG] == "smolagents"
        assert sandbox.metadata.custom_tags["smolagents_sandbox_id"] == "smolagents-test"
        assert sandbox.spec.compute.inactivity_timeout.seconds == 600
        assert any("nohup env -i" in script for script in fake_workspace.sandbox.scripts)

    def test_never_uses_a_login_shell_or_host_credentials(self, executor, fake_workspace):
        for script in fake_workspace.sandbox.scripts:
            assert "DATABRICKS_TOKEN=" not in script and "client_secret" not in script

    def test_cleanup_deletes_once(self, executor, fake_workspace):
        executor.cleanup()
        executor.cleanup()
        assert fake_workspace.sandbox.deleted == ["sandboxes/smolagents-test"]
        with pytest.raises(RuntimeError, match="cleaned up"):
            executor("1")

    def test_keep_sandbox(self, fake_workspace, logger):
        ex = DatabricksExecutor(
            [],
            logger,
            workspace_client=fake_workspace,
            sandbox_id="smolagents-keep",
            keep_sandbox=True,
        )
        ex.cleanup()
        assert fake_workspace.sandbox.deleted == []

    def test_failed_start_deletes_the_sandbox(self, fake_workspace, logger, monkeypatch):
        monkeypatch.setattr(
            DatabricksExecutor, "_start_repl", lambda self: (_ for _ in ()).throw(OSError("boom"))
        )
        with pytest.raises(RuntimeError, match="Failed to start"):
            DatabricksExecutor(
                [], logger, workspace_client=fake_workspace, sandbox_id="smolagents-fail"
            )
        assert fake_workspace.sandbox.deleted == ["sandboxes/smolagents-fail"]

    def test_installs_only_missing_packages(self, fake_workspace, logger):
        ex = DatabricksExecutor(
            ["json", "pytest", "surely_not_installed_pkg"],
            logger,
            workspace_client=fake_workspace,
            sandbox_id="smolagents-pkg",
        )
        try:
            assert fake_workspace.sandbox.installs == [["surely_not_installed_pkg"]]
            assert ex.installed_packages == ["pytest", "surely_not_installed_pkg"]
        finally:
            ex.cleanup()


class TestExecution:
    def test_state_persists_and_last_expression_is_returned(self, executor):
        out = executor("x = 20\nprint('hello')\nx + 1")
        assert (out.output, out.logs, out.is_final_answer) == ("21", "hello\n", False)
        assert executor("x * 2").output == "40"

    def test_statement_returns_none(self, executor):
        assert executor("y = 1").output is None

    def test_error_raises_agent_error_with_traceback(self, executor):
        with pytest.raises(AgentError, match="ZeroDivisionError"):
            executor("print('before')\n1/0")

    def test_final_answer_round_trip(self, executor):
        executor.send_tools({"final_answer": FinalAnswerTool()})
        out = executor("final_answer({'a': (1, 2), 'b': None})")
        assert out.is_final_answer and out.output == {"a": (1, 2), "b": None}

    def test_variables(self, executor):
        executor.send_variables({"data": [1, 2, 3]})
        assert executor("sum(data)").output == "6"

    def test_image_result(self, executor):
        out = executor("import PIL.Image\nPIL.Image.new('RGB', (4, 3))")
        assert isinstance(out.output, PIL.Image.Image) and out.output.size == (4, 3)

    def test_large_code_is_staged_as_a_file(self, executor, monkeypatch):
        monkeypatch.setattr(sb, "UPLOAD_B64_CHUNK", 64)
        out = executor("s = '" + "a" * 500 + "'\nlen(s)")
        assert out.output == "500"

    def test_timeout(self, fake_workspace, logger):
        ex = DatabricksExecutor(
            [],
            logger,
            workspace_client=fake_workspace,
            sandbox_id="smolagents-to",
            execution_timeout=1,
        )
        try:
            with pytest.raises(AgentError, match="ExecutionTimeout"):
                ex("import time\ntime.sleep(5)")
            assert ex("1 + 1").output == "2"
        finally:
            ex.cleanup()


class TestRecovery:
    def test_repl_died_during_code_restores_tools_and_reports(self, executor, fake_workspace):
        executor.send_tools({"final_answer": FinalAnswerTool()})
        executor("x = 1")
        fake_workspace.sandbox.fail_next_client = 4
        with pytest.raises(AgentError, match="made the Python process in the sandbox exit"):
            executor("import os\nos._exit(1)")
        assert executor("final_answer('still here')").output == "still here"

    def test_repl_gone_before_code_runs_it_on_a_fresh_repl(self, executor, fake_workspace):
        fake_workspace.sandbox.fail_next_client = 3
        out = executor("1 + 2")
        assert out.output == "3" and "restarted" in out.logs

    def test_stopped_sandbox_is_restarted(self, executor, fake_workspace, monkeypatch):
        calls = {"n": 0}
        original = fake_workspace.sandbox.execute_command_sync

        def flaky(name, cmd, **kwargs):
            if "repl_client.py" in kwargs["args"][-1] and calls["n"] == 0:
                calls["n"] += 1
                fake_workspace.sandbox.state_override = SandboxState.SANDBOX_STATE_STOPPED
                raise RuntimeError("sandbox is not running")
            return original(name, cmd, **kwargs)

        monkeypatch.setattr(fake_workspace.sandbox, "execute_command_sync", flaky)
        out = executor("40 + 2")
        assert out.output == "42" and "restarted" in out.logs


class TestPackageFrontDoor:
    def test_imports_and_logger_are_optional(self, fake_workspace):
        ex = DatabricksSandboxExecutor(
            workspace_client=fake_workspace, sandbox_id="smolagents-front"
        )
        try:
            assert ex.workspace_client is fake_workspace and ex("2 ** 5").output == "32"
        finally:
            ex.cleanup()


def test_cleanup_sandboxes_only_touches_ours(fake_workspace):
    api = fake_workspace.sandbox
    sb.create(
        fake_workspace,
        "ours",
        inactivity_timeout_s=None,
        image_uri=None,
        tags={CREATED_BY_TAG: "smolagents"},
    )
    sb.create(
        fake_workspace,
        "theirs",
        inactivity_timeout_s=None,
        image_uri=None,
        tags={"owner": "someone"},
    )
    assert cleanup_sandboxes(fake_workspace, older_than_s=0, dry_run=True) == ["sandboxes/ours"]
    assert api.deleted == []
    assert cleanup_sandboxes(fake_workspace, older_than_s=0) == ["sandboxes/ours"]
    assert list(api.sandboxes) == ["sandboxes/theirs"]


def test_cleanup_sandboxes_deletes_only_long_stopped_ones(fake_workspace):
    api = fake_workspace.sandbox
    for sandbox_id in ("running-old", "stopped-old", "stopped-recently", "stopped-undated"):
        sb.create(
            fake_workspace,
            sandbox_id,
            inactivity_timeout_s=None,
            image_uri=None,
            tags={CREATED_BY_TAG: "smolagents"},
        )
    boxes = api.sandboxes
    for name in ("stopped-old", "stopped-recently", "stopped-undated"):
        boxes[f"sandboxes/{name}"].status.state = SandboxState.SANDBOX_STATE_STOPPED
    for name in ("running-old", "stopped-old"):
        boxes[f"sandboxes/{name}"].update_time.seconds -= 7200
        boxes[f"sandboxes/{name}"].create_time.seconds -= 7200
    boxes["sandboxes/stopped-undated"].update_time = None
    boxes["sandboxes/stopped-undated"].create_time = None
    # A running agent's sandbox is kept however old it is; so is one that stopped while idle a moment ago.
    assert cleanup_sandboxes(fake_workspace) == ["sandboxes/stopped-old"]
    assert sorted(boxes) == [
        "sandboxes/running-old",
        "sandboxes/stopped-recently",
        "sandboxes/stopped-undated",
    ]


def test_replay_keeps_only_the_latest_tools_and_variables(executor):
    for run in range(3):  # CodeAgent.run() sends tools and variables on every run
        executor.send_tools({"final_answer": FinalAnswerTool()})
        executor.send_variables({"run": run})
    replay = executor._bootstrap["tools"] + executor._bootstrap["variables"]
    executor.send_tools({"final_answer": FinalAnswerTool()})
    executor.send_variables({"run": 2})
    assert len(executor._bootstrap["tools"] + executor._bootstrap["variables"]) == len(replay)


def test_unreachable_sandbox_stops_the_run(executor, monkeypatch):
    from databricks_smolagents.executor import ExecutorUnavailableError

    def down(*args, **kwargs):
        raise ConnectionError("network is unreachable")

    monkeypatch.setattr(executor.workspace_client.sandbox, "execute_command_sync", down)
    monkeypatch.setattr(executor.workspace_client.sandbox, "get_sandbox", down)
    with pytest.raises(ExecutorUnavailableError, match="unavailable"):
        executor("1 + 1")


def test_final_answer_patch_does_not_leak_into_the_tool_class(executor, tmp_path):
    from smolagents import CodeAgent

    executor.send_tools({"final_answer": FinalAnswerTool()})
    assert executor("final_answer(5)").output == 5
    assert "__source__" not in FinalAnswerTool.forward.__dict__
    agent = CodeAgent(
        tools=[], model=type("M", (), {"to_dict": lambda self: {}, "model_id": "m"})()
    )
    agent.save(tmp_path)
    assert "def forward(self, answer" in (tmp_path / "tools" / "final_answer.py").read_text()


def test_same_agent_tools_sent_again_on_every_run(executor):
    # CodeAgent.run() sends the tools on every run; re-patching must not break final_answer (smolagents #2873).
    tool = FinalAnswerTool()
    for run in (1, 2, 3):
        executor.send_tools({"final_answer": tool})
        out = executor(f"final_answer({run})")
        assert out.is_final_answer and out.output == run


def test_databricks_imports_map_to_the_sdk_package():
    assert _packages_for(["databricks.sdk", "databricks"]) == ["databricks-sdk"]


class TestHardening:
    def test_long_logs_are_capped(self, fake_workspace, logger):
        ex = DatabricksExecutor(
            [],
            logger,
            workspace_client=fake_workspace,
            sandbox_id="smolagents-cap",
            max_output_chars=100,
        )
        try:
            out = ex("print('x' * 5000)")
            assert len(out.logs) < 400 and "truncated" in out.logs
        finally:
            ex.cleanup()

    def test_unavailable_is_not_a_step_error(self):
        from databricks_smolagents import ExecutorUnavailableError

        assert issubclass(ExecutorUnavailableError, BaseException)
        assert not issubclass(ExecutorUnavailableError, Exception)

    def test_unreachable_sandbox_stops_the_run(self, executor, fake_workspace, monkeypatch):
        from databricks_smolagents import ExecutorUnavailableError

        def broken(name, cmd, **kwargs):
            raise ConnectionError("workspace unreachable")

        monkeypatch.setattr(fake_workspace.sandbox, "execute_command_sync", broken)
        with pytest.raises(ExecutorUnavailableError, match="unavailable"):
            executor("1 + 1")

    def test_failed_restart_stops_the_run(self, executor, fake_workspace, monkeypatch):
        from databricks_smolagents import ExecutorUnavailableError

        fake_workspace.sandbox.fail_next_client = 4
        monkeypatch.setattr(
            sb, "ensure_running", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("no capacity"))
        )
        with pytest.raises(ExecutorUnavailableError, match="could not be restarted"):
            executor("x = 1")

    def test_timed_out_command_restarts_the_repl(self, executor, fake_workspace, monkeypatch):
        from types import SimpleNamespace

        from databricks.sdk.service.sandbox import ExecuteCommandStatus

        original = fake_workspace.sandbox.execute_command_sync
        calls = {"n": 0}

        def hung(name, cmd, **kwargs):
            if "repl_client.py" in kwargs["args"][-1] and calls["n"] == 0:
                calls["n"] += 1
                return SimpleNamespace(
                    status=ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_TIMED_OUT,
                    exit_code=None,
                    stdout="",
                    stderr="",
                )
            return original(name, cmd, **kwargs)

        monkeypatch.setattr(fake_workspace.sandbox, "execute_command_sync", hung)
        with pytest.raises(AgentError, match="execution timeout"):
            executor("import time\ntime.sleep(999)")
        assert executor("2 + 2").output == "4"


def _reply(stdout, *, truncated=False):
    from databricks.sdk.service.sandbox import ExecuteCommandStatus

    return SimpleNamespace(
        status=ExecuteCommandStatus.EXECUTE_COMMAND_STATUS_COMPLETED,
        exit_code=0,
        stdout=stdout,
        stderr="",
        truncated=truncated,
    )


def test_a_reply_cut_off_by_the_sandbox_api_is_a_step_error(executor, monkeypatch):
    monkeypatch.setattr(sb, "run", lambda *a, **k: _reply('{"logs": "aaa', truncated=True))
    with pytest.raises(AgentError, match="too large"):
        executor("print('x' * 10**8)")


def test_an_unreadable_reply_stops_the_run(executor, monkeypatch):
    from databricks_smolagents.executor import ExecutorUnavailableError

    monkeypatch.setattr(sb, "run", lambda *a, **k: _reply("not json"))
    with pytest.raises(ExecutorUnavailableError, match="unreadable"):
        executor("1 + 1")


def test_printed_output_is_capped_in_the_sandbox(fake_workspace, logger):
    ex = DatabricksExecutor(
        [],
        logger,
        workspace_client=fake_workspace,
        sandbox_id="smolagents-cap",
        max_output_chars=1000,
    )
    try:
        seen = []
        run = sb.run

        def recording(*args, **kwargs):
            response = run(*args, **kwargs)
            seen.append(len(response.stdout or ""))
            return response

        sb_run = pytest.MonkeyPatch()
        sb_run.setattr(sb, "run", recording)
        try:
            out = ex("print('x' * 200_000)")
        finally:
            sb_run.undo()
        assert len(out.logs) <= 1100 and max(seen) < 5000  # capped before it leaves the sandbox
    finally:
        ex.cleanup()


def test_a_failed_restore_after_restart_stops_the_run(executor, monkeypatch):
    from databricks_smolagents.executor import ExecutorUnavailableError

    executor.send_tools({"final_answer": FinalAnswerTool()})
    executor._bootstrap["tools"].append("raise ValueError('broken tool')")
    monkeypatch.setattr(executor, "_send", _fail_once_then(executor._send, during=False))
    with pytest.raises(ExecutorUnavailableError, match="restoring tools"):
        executor("1 + 1")


def _fail_once_then(send, *, during):
    from databricks_smolagents.executor import _ReplDown

    calls = {"n": 0}

    def flaky(code):
        calls["n"] += 1
        if calls["n"] == 1:
            raise _ReplDown(during=during, detail="gone")
        return send(code)

    return flaky


def test_a_sandbox_that_fails_to_start_is_deleted_even_with_keep_sandbox(
    fake_workspace, logger, monkeypatch
):
    monkeypatch.setattr(
        sb, "wait_for_state", lambda *a, **k: (_ for _ in ()).throw(TimeoutError("slow"))
    )
    with pytest.raises(RuntimeError, match="Failed to start"):
        DatabricksExecutor(
            [],
            logger,
            workspace_client=fake_workspace,
            sandbox_id="smolagents-kept",
            keep_sandbox=True,
        )
    assert fake_workspace.sandbox.deleted == ["sandboxes/smolagents-kept"]


def test_a_failed_delete_can_be_retried(executor, monkeypatch):
    attempts = []

    def flaky_delete(w, name):
        attempts.append(name)
        if len(attempts) == 1:
            raise ConnectionError("temporary")

    monkeypatch.setattr(sb, "delete_quietly", flaky_delete)
    executor.cleanup()
    assert executor.sandbox_name  # kept, so the delete can be retried
    executor.cleanup()
    assert len(attempts) == 2 and executor.sandbox_name is None


def test_repl_capture_stays_bounded():
    import ast

    from databricks_smolagents._repl import REPL_SERVER_SOURCE

    tree = ast.parse(REPL_SERVER_SOURCE)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "BoundedOutput")
    namespace: dict = {}
    module = ast.fix_missing_locations(
        ast.Module(body=[ast.Import(names=[ast.alias("io")]), cls], type_ignores=[])
    )
    exec(compile(module, "<repl>", "exec"), namespace)
    out = namespace["BoundedOutput"](1000)
    for i in range(200_000):  # ~1.3 MB of prints
        out.write(f"line {i}\n")
    assert (
        out.head_size <= 500 and len(out.tail) <= 1000
    )  # memory stays bounded, not the full output
    value = out.getvalue()
    assert (
        value.startswith("line 0\n")
        and value.endswith("line 199999\n")
        and "[output truncated]" in value
    )


def test_the_repl_tells_tools_when_the_step_ends(executor):
    import time

    before = time.time()
    out = executor("import os; float(os.environ['DATABRICKS_SMOLAGENTS_STEP_DEADLINE'])")
    deadline = float(out.output)
    assert (
        before + executor.execution_timeout - 5
        <= deadline
        <= time.time() + executor.execution_timeout
    )


def test_code_cannot_swallow_the_step_timeout(fake_workspace, logger):
    ex = DatabricksExecutor(
        [],
        logger,
        workspace_client=fake_workspace,
        sandbox_id="smolagents-swallow",
        execution_timeout=1,
    )
    try:
        ex("kept = 41")
        swallowing = (
            "import time\n"
            "try:\n    time.sleep(10)\nexcept Exception:\n    pass\n"  # `except Exception` doesn't catch it
        )
        with pytest.raises(AgentError, match="ExecutionTimeout"):
            ex(swallowing)
        bare = "import time\ntry:\n    time.sleep(10)\nexcept:\n    pass\ntime.sleep(10)\n"
        started = time.monotonic()
        with pytest.raises(AgentError, match="ExecutionTimeout"):
            ex(bare)  # a bare `except:` catches the first alarm; the re-armed one ends the action
        assert time.monotonic() - started < 6
        assert (
            ex("kept + 1").output == "42"
        )  # one action timed out; the REPL and its variables survived
    finally:
        ex.cleanup()


def test_a_repl_server_error_is_not_blamed_on_the_code(executor):
    import json as _json
    import socket
    import struct

    executor("kept = 1")
    conn = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conn.connect(executor._paths()["socket"])
    data = _json.dumps(
        {"op": "exec"}
    ).encode()  # no "code": the server fails before running anything
    conn.sendall(struct.pack(">Q", len(data)) + data)
    (size,) = struct.unpack(">Q", conn.recv(8))
    reply = _json.loads(conn.recv(size))
    conn.close()
    assert "server_error" in reply and "KeyError" in reply["server_error"]
    assert executor("kept").output == "1"  # the REPL kept running


def test_a_server_error_reply_is_reported_accurately(executor, monkeypatch):
    monkeypatch.setattr(sb, "run", lambda *a, **k: _reply('{"server_error": "Traceback: boom"}'))
    with pytest.raises(AgentError, match="internal error") as info:
        executor("1 + 1")
    assert "made the Python process" not in str(info.value)


def test_a_deleted_idle_sandbox_is_replaced(executor, fake_workspace):
    executor.send_tools({"final_answer": FinalAnswerTool()})
    old = executor.sandbox_name
    del fake_workspace.sandbox.sandboxes[old]  # e.g. cleanup_sandboxes() in another process
    out = executor("40 + 2")
    assert out.output == "42" and "replaced" in out.logs and "files" in out.logs
    assert (
        executor.sandbox_name != old and executor.sandbox_name in fake_workspace.sandbox.sandboxes
    )
    tags = fake_workspace.sandbox.sandboxes[executor.sandbox_name].metadata.custom_tags
    assert (
        tags[CREATED_BY_TAG] == "smolagents"
        and tags["smolagents_sandbox_id"] == executor.sandbox_id
    )
    assert executor("final_answer(5)").output == 5  # tools were restored on the new sandbox


@pytest.mark.parametrize("name", ["1ABC", "A-B", "\u00c9T\u00c9", "A B", ""])
def test_detached_env_names_must_be_shell_names(fake_workspace, name):
    with pytest.raises(ValueError, match="invalid environment variable name"):
        sb.start_detached(
            fake_workspace,
            "sandboxes/x",
            "true",
            log_path="/tmp/l",
            pid_path="/tmp/p",
            envs={name: "v"},
        )
