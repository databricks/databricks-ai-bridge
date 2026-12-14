import asyncio
import contextlib
import sys
from types import SimpleNamespace

import httpx
import pytest
from smolagents.tools import get_tools_definition_code

from databricks_smolagents import GenieOneToolkit
from databricks_smolagents.genie_one import genie_one_url
from databricks_smolagents.telemetry import USER_AGENT_PRODUCT

pytest.importorskip("mcp")

HOST = "https://dbc-1.cloud.databricks.com"


class FakeWorkspace:
    def __init__(self):
        self.tokens = 0
        self.config = SimpleNamespace(host=HOST, authenticate=self._authenticate)

    def _authenticate(self):
        self.tokens += 1
        return {"Authorization": f"Bearer t{self.tokens}"}

    def get_workspace_id(self):
        return 42


class TaskGroupError(Exception):
    """Like the exception group anyio raises (Python 3.10 has no built-in ExceptionGroup)."""

    def __init__(self, *errors):
        super().__init__("unhandled errors in a TaskGroup")
        self.exceptions = list(errors)


def result(structured=None, text=None, is_error=False):
    content = [SimpleNamespace(type="text", text=text)] if text is not None else []
    return SimpleNamespace(structuredContent=structured, content=content, isError=is_error)


class FakeMcp:
    """Replaces mcp's streamable-HTTP client and ClientSession with a scripted server."""

    def __init__(self, replies):
        self.replies = replies  # tool name -> list of results (the last one repeats)
        self.calls = []
        self.requests = []
        self.connect_error = None
        self.delay = 0.0

    def install(self, monkeypatch):
        import mcp
        import mcp.client.streamable_http as transport

        fake = self

        @contextlib.asynccontextmanager
        async def streamable_http_client(url, http_client=None, **kwargs):
            if fake.connect_error is not None:
                raise fake.connect_error
            request = httpx.Request("POST", url)
            assert http_client is not None and http_client.auth is not None
            next(http_client.auth.auth_flow(request))  # what httpx does for every request
            fake.requests.append(request)
            yield object(), object(), None

        class ClientSession:
            def __init__(self, read, write):
                pass

            async def __aenter__(self):
                return self

            async def __aexit__(self, *exc):
                return False

            async def initialize(self):
                return None

            async def call_tool(self, name, arguments):
                fake.calls.append((name, dict(arguments)))
                await asyncio.sleep(fake.delay)
                queue = fake.replies[name]
                reply = queue.pop(0) if len(queue) > 1 else queue[0]
                if isinstance(reply, BaseException):
                    raise reply
                return reply

        monkeypatch.setattr(transport, "streamable_http_client", streamable_http_client)
        monkeypatch.setattr(mcp, "ClientSession", ClientSession)
        return self


def toolkit(**settings):
    return GenieOneToolkit(workspace_client=FakeWorkspace(), poll_interval_s=0, **settings)


def tools_by_name(kit):
    return {tool.name: tool for tool in kit.get_tools()}


ASK = result({"conversation_id": "c1", "response_id": "r1", "status": "in_progress"})
DONE = result(
    {
        "conversation_id": "c1",
        "response_id": "r1",
        "status": "completed",
        "final_answer": "There are **21,932 trips**.",
        "deep_link": f"{HOST}/one/chat/threads/c1",
        "query_items": [
            {"item_id": "pub_1_output", "sql": "SELECT COUNT(*) FROM samples.nyctaxi.trips"}
        ],
    }
)
RUNNING = result({"conversation_id": "c1", "response_id": "r1", "status": "in_progress"})


def test_url_and_tools_without_network_at_construction():
    workspace = FakeWorkspace()
    kit = GenieOneToolkit(workspace_client=workspace)
    assert workspace.tokens == 0
    assert (
        genie_one_url(workspace) == f"{HOST}/ai-gateway/mcp-services/system.ai.genie_one_mcp?o=42"
    )
    tools = tools_by_name(kit)
    assert set(tools) == {"genie_ask_and_wait", "genie_get_query_result"}
    config = tools["genie_ask_and_wait"].mcp_config
    assert config["server_url"].endswith("?o=42") and config["user_agent"].startswith(
        f"{USER_AGENT_PRODUCT}/"
    )


def test_settings_are_validated():
    with pytest.raises(TypeError, match="Unknown settings"):
        GenieOneToolkit(workspace_client=FakeWorkspace(), retries=3)
    assert toolkit(timeout_s=12).get_tools()[0].mcp_config["timeout_s"] == 12


def test_ask_and_wait_polls_until_completed(monkeypatch):
    fake = FakeMcp({"genie_ask": [ASK], "genie_poll_response": [RUNNING, DONE]}).install(
        monkeypatch
    )
    answer = tools_by_name(toolkit())["genie_ask_and_wait"](
        question="How many trips?", conversation_id="c0"
    )
    assert answer["status"] == "completed" and "21,932" in answer["final_answer"]
    assert answer["query_items"] == [
        {"item_id": "pub_1_output", "sql": "SELECT COUNT(*) FROM samples.nyctaxi.trips"}
    ]
    assert (answer["conversation_id"], answer["response_id"]) == ("c1", "r1")
    assert fake.calls[0] == ("genie_ask", {"question": "How many trips?", "conversation_id": "c0"})
    assert [name for name, _ in fake.calls].count("genie_poll_response") == 2


def test_timeout_cancels_by_conversation(monkeypatch):
    fake = FakeMcp(
        {
            "genie_ask": [ASK],
            "genie_poll_response": [RUNNING],
            "genie_cancel_response": [result({})],
        }
    )
    fake.install(monkeypatch)
    answer = tools_by_name(toolkit(timeout_s=0.05))["genie_ask_and_wait"](question="slow")
    assert answer["status"] == "timed_out_after_0s"
    assert fake.calls[-1] == ("genie_cancel_response", {"conversation_id": "c1"})


def test_failed_status_is_returned_not_raised(monkeypatch):
    failed = result({"conversation_id": "c1", "response_id": "r1", "status": "failed"})
    FakeMcp({"genie_ask": [ASK], "genie_poll_response": [failed]}).install(monkeypatch)
    assert tools_by_name(toolkit())["genie_ask_and_wait"](question="q")["status"] == "failed"


def test_answer_and_rows_are_capped(monkeypatch):
    long_answer = result({**DONE.structuredContent, "final_answer": "x" * 50})
    rows = result(
        {"columns": [{"name": "n"}], "rows": [[i] for i in range(10)], "total_row_count": 10}
    )
    FakeMcp(
        {"genie_ask": [ASK], "genie_poll_response": [long_answer], "genie_get_query_result": [rows]}
    ).install(monkeypatch)
    tools = tools_by_name(toolkit(max_answer_chars=20, max_rows=3))
    assert tools["genie_ask_and_wait"](question="q")["final_answer"].endswith("...[truncated]")
    out = tools["genie_get_query_result"](
        conversation_id="c1", response_id="r1", item_id="pub_1_output"
    )
    assert (
        out["rows"] == [[0], [1], [2]] and out["truncated"] is True and out["total_row_count"] == 10
    )


def test_text_payloads_are_parsed(monkeypatch):
    FakeMcp(
        {
            "genie_ask": [
                result(text='{"conversation_id": "c1", "response_id": "r1", "status": "completed"}')
            ]
        }
    ).install(monkeypatch)
    assert tools_by_name(toolkit())["genie_ask_and_wait"](question="q")["status"] == "completed"


def test_tool_errors_surface(monkeypatch):
    FakeMcp({"genie_ask": [result(text="space not found", is_error=True)]}).install(monkeypatch)
    with pytest.raises(RuntimeError, match="MCP tool error: space not found"):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="q")


@pytest.mark.parametrize(
    "status, message", [(403, "Not allowed to use Genie One"), (404, "not found")]
)
def test_http_errors_are_explained(monkeypatch, status, message):
    fake = FakeMcp({}).install(monkeypatch)
    request = httpx.Request("POST", HOST)
    error = httpx.HTTPStatusError(
        "boom", request=request, response=httpx.Response(status, request=request)
    )
    fake.connect_error = TaskGroupError(error)
    with pytest.raises(RuntimeError, match=message):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="q")


def test_fresh_token_and_user_agent_per_session(monkeypatch):
    fake = FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    ask = tools_by_name(toolkit())["genie_ask_and_wait"]
    ask(question="a")
    ask(question="b")
    assert [r.headers["Authorization"] for r in fake.requests] == ["Bearer t1", "Bearer t2"]
    assert fake.requests[0].headers["User-Agent"].startswith(f"{USER_AGENT_PRODUCT}/")


def test_works_inside_a_running_event_loop(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    ask = tools_by_name(toolkit())["genie_ask_and_wait"]

    async def notebook_cell():
        return ask(question="q")  # a sync tool called while a loop is running

    assert asyncio.run(notebook_cell())["status"] == "completed"


def test_missing_mcp_package_explains_the_extra(monkeypatch):
    monkeypatch.setitem(sys.modules, "mcp", None)
    with pytest.raises(RuntimeError, match=r"databricks-smolagents\[mcp\]"):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="q")


def test_shipped_tools_use_the_sandbox_credential(monkeypatch):
    fake = FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    sandbox_workspace = FakeWorkspace()
    import databricks.sdk

    monkeypatch.setattr(databricks.sdk, "WorkspaceClient", lambda **kwargs: sandbox_workspace)
    tools = tools_by_name(toolkit())
    code = get_tools_definition_code(
        tools
    )  # what RemotePythonExecutor.send_tools() runs in the sandbox
    assert "_workspace_client" not in code.split("def _mcp_open")[0]
    namespace: dict = {}
    exec(code, namespace)
    shipped = namespace["genie_ask_and_wait"]
    assert not hasattr(shipped, "_workspace_client")
    assert shipped(question="q")["status"] == "completed"
    assert (
        sandbox_workspace.tokens == 1 and fake.requests[-1].headers["Authorization"] == "Bearer t1"
    )


def test_mcp_calls_become_spans_when_tracing_is_active(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    spans = []

    class Span:
        def __init__(self, name):
            self.name, self.inputs, self.outputs = name, None, None

        def __enter__(self):
            spans.append(self)
            return self

        def __exit__(self, *exc):
            return False

        def set_inputs(self, value):
            self.inputs = value

        def set_outputs(self, value):
            self.outputs = value

    fake_mlflow = SimpleNamespace(
        get_current_active_span=lambda: object(), start_span=lambda name, span_type: Span(name)
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    tools_by_name(toolkit())["genie_ask_and_wait"](question="q")
    assert [s.name for s in spans] == ["Genie One.genie_ask"]
    assert spans[0].inputs == {"question": "q"} and spans[0].outputs["status"] == "completed"


def test_no_spans_without_an_active_trace(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    started = []
    fake_mlflow = SimpleNamespace(
        get_current_active_span=lambda: None, start_span=lambda **kw: started.append(kw)
    )
    monkeypatch.setitem(sys.modules, "mlflow", fake_mlflow)
    assert tools_by_name(toolkit())["genie_ask_and_wait"](question="q")["status"] == "completed"
    assert started == []


def test_each_call_closes_its_event_loop(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    loops = []
    new_event_loop = asyncio.new_event_loop

    def recording():
        loops.append(new_event_loop())
        return loops[-1]

    monkeypatch.setattr(asyncio, "new_event_loop", recording)
    ask = tools_by_name(toolkit())["genie_ask_and_wait"]
    for question in ("a", "b", "c"):
        ask(question=question)
    assert len(loops) == 3 and all(loop.is_closed() for loop in loops)


def test_a_stalled_request_times_out(monkeypatch):
    fake = FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    fake.delay = 5
    ask = tools_by_name(toolkit(call_timeout_s=0.2))["genie_ask_and_wait"]
    with pytest.raises(RuntimeError, match="did not answer genie_ask within 0.2s"):
        ask(question="slow")


def test_an_ask_without_ids_is_reported_not_timed_out(monkeypatch):
    FakeMcp({"genie_ask": [result({"status": "in_progress"})]}).install(monkeypatch)
    answer = tools_by_name(toolkit())["genie_ask_and_wait"](question="a")
    assert answer["status"].startswith("failed:") and "conversation_id" in answer["status"]


def test_a_connection_that_never_opens_times_out(monkeypatch):
    import mcp.client.streamable_http as transport

    closed = []

    @contextlib.asynccontextmanager
    async def never_opens(url, http_client=None, **kwargs):
        try:
            await asyncio.sleep(5)
            yield object(), object(), None
        finally:
            closed.append(True)  # the transport's own cleanup

    FakeMcp({}).install(monkeypatch)
    monkeypatch.setattr(transport, "streamable_http_client", never_opens)
    kit = GenieOneToolkit(workspace_client=FakeWorkspace())
    tool = tools_by_name(kit)["genie_ask_and_wait"]
    tool.mcp_config["connect_timeout_s"] = 0.2
    with pytest.raises(RuntimeError, match="Could not connect to Genie One within 0.2s"):
        tool(question="a")
    assert closed == [True]  # the transport closed before the loop stopped


def test_a_failed_poll_cancels_the_started_question(monkeypatch):
    fake = FakeMcp(
        {
            "genie_ask": [ASK],
            "genie_poll_response": [RuntimeError("poll broke")],
            "genie_cancel_response": [result({"status": "cancelled"})],
        }
    ).install(monkeypatch)
    with pytest.raises(RuntimeError, match="poll broke"):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="a")
    assert ("genie_cancel_response", {"conversation_id": "c1"}) in fake.calls


def test_ctrl_c_during_a_call_stays_an_interrupt(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    real = asyncio.run_coroutine_threadsafe

    class Interrupted:
        def __init__(self, future):
            self.future = future

        def result(self, timeout=None):
            raise KeyboardInterrupt

        def cancel(self):
            return self.future.cancel()

    def interrupting(coro, loop):
        future = real(coro, loop)
        return Interrupted(future) if "call_tool" in getattr(coro, "__qualname__", "") else future

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", interrupting)
    with pytest.raises(KeyboardInterrupt):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="a")


def test_in_the_sandbox_the_wait_ends_before_the_step_does(monkeypatch):
    import time

    FakeMcp(
        {
            "genie_ask": [ASK],
            "genie_poll_response": [RUNNING],
            "genie_cancel_response": [result({})],
        }
    ).install(monkeypatch)
    monkeypatch.setenv(
        "DATABRICKS_SMOLAGENTS_STEP_DEADLINE", str(time.time() + 21)
    )  # set by the sandbox REPL
    started = time.monotonic()
    answer = tools_by_name(toolkit(timeout_s=300))["genie_ask_and_wait"](question="a")
    assert (
        answer["status"] == "timed_out_after_5s"
    )  # 21 s left minus the 15 s margin, not the 300 s default
    assert time.monotonic() - started < 7


def test_calls_in_one_step_share_its_time(monkeypatch):
    import time

    FakeMcp(
        {
            "genie_ask": [ASK],
            "genie_poll_response": [RUNNING],
            "genie_cancel_response": [result({})],
        }
    ).install(monkeypatch)
    monkeypatch.setenv("DATABRICKS_SMOLAGENTS_STEP_DEADLINE", str(time.time() + 22))
    ask = tools_by_name(toolkit(timeout_s=300))["genie_ask_and_wait"]
    first = ask(question="a")  # uses the ~6 s the step can spare
    second = ask(question="b")  # nothing left: returns at once without asking
    assert first["status"].startswith("timed_out_after_")
    assert second["status"].startswith("timed_out: not enough time left")


def test_a_slow_request_cannot_stretch_the_wait(monkeypatch):
    import time

    fake = FakeMcp(
        {
            "genie_ask": [ASK],
            "genie_poll_response": [RUNNING],
            "genie_cancel_response": [result({})],
        }
    )
    fake.install(monkeypatch)
    fake.delay = 30  # every request hangs far past the deadline
    started = time.monotonic()
    answer = tools_by_name(toolkit(timeout_s=2))["genie_ask_and_wait"](question="a")
    elapsed = time.monotonic() - started
    assert answer["status"] == "timed_out_after_2s"
    assert elapsed < 2 + 10 + 10 + 3  # the wait, plus the bounded cancel and close


def test_the_step_timeout_reaches_the_sandbox_unchanged(monkeypatch):
    FakeMcp({"genie_ask": [DONE]}).install(monkeypatch)
    real = asyncio.run_coroutine_threadsafe

    class ExecutionTimeout(
        Exception
    ):  # what the sandbox REPL raises when a code action runs out of time
        pass

    class Alarmed:
        def __init__(self, future):
            self.future = future

        def result(self, timeout=None):
            raise ExecutionTimeout("code execution timed out")

        def cancel(self):
            return self.future.cancel()

    def alarmed(coro, loop):
        future = real(coro, loop)
        return Alarmed(future) if "call_tool" in getattr(coro, "__qualname__", "") else future

    monkeypatch.setattr(asyncio, "run_coroutine_threadsafe", alarmed)
    with pytest.raises(ExecutionTimeout):
        tools_by_name(toolkit())["genie_ask_and_wait"](question="a")


def test_query_results_also_respect_the_step_deadline(monkeypatch):
    import time

    fake = FakeMcp({"genie_get_query_result": [result({"columns": ["n"], "rows": [[1]]})]}).install(
        monkeypatch
    )
    tool = tools_by_name(toolkit())["genie_get_query_result"]
    monkeypatch.setenv(
        "DATABRICKS_SMOLAGENTS_STEP_DEADLINE", str(time.time() + 10)
    )  # under 15 s left
    out = tool(conversation_id="c1", response_id="r1", item_id="i1")
    assert out["statement_state"].startswith("not_fetched") and fake.calls == []
    monkeypatch.setenv("DATABRICKS_SMOLAGENTS_STEP_DEADLINE", str(time.time() + 25))
    fake.delay = 30  # a hung request must end within the ~10 s the step can spare
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="did not answer"):
        tool(conversation_id="c1", response_id="r1", item_id="i1")
    assert time.monotonic() - started < 10 + 10 + 3
