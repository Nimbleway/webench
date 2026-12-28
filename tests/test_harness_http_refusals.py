"""A hosted server that refuses at the HTTP level: the status has to reach the call's log and the stored answer, or a
server that throttles our key looks like a server that failed."""

import asyncio
import json
import sys
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import anyio
import pytest
from mcp import StdioServerParameters
from mcp.client.client import Client
from mcp.types import CallToolResult, TextContent

from tests.harness_fakes import claude_stream, codex_stream
from webench.agent.wire import AnswerLine, Hello, Job
from webench.harness.answer import ProcessResult
from webench.harness.arms import HarnessArm
from webench.harness.launch import Programs
from webench.harness.session import HarnessPlan, HarnessSession
from webench.harness.settings import load_harness_settings
from webench.models import Harness

ROOT = Path(__file__).parents[1]
KEY = "-".join(("exa", "secret", "9c41d7e2b5"))
PRICES = '{"provider": "exa", "tools": {"web_search_exa": {"usd": 0.007}}}'
SEARCH = {"name": "web_search_exa", "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}}


class Refusal:
    """What the server answers to one JSON-RPC method instead of serving it."""

    def __init__(self, status: int, body: str, content_type: str = "text/plain") -> None:
        self.status = status
        self.body = body
        self.content_type = content_type


RESULTS: dict[str, dict[str, Any]] = {
    "initialize": {
        "protocolVersion": "2025-06-18",
        "capabilities": {"tools": {}},
        "serverInfo": {"name": "hosted", "version": "1"},
    },
    "tools/list": {"tools": [SEARCH]},
    "tools/call": {"content": [{"type": "text", "text": "a page"}]},
}


@contextmanager
def hosted(refusals: Mapping[str, Refusal]) -> Iterator[str]:
    """The address of an MCP server on this computer that refuses the methods in ``refusals``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            method = message["method"]
            if (refusal := refusals.get(method)) is not None:
                self._send(refusal.status, refusal.body, refusal.content_type)
            elif "id" not in message:
                self._send(202, "", "text/plain")
            else:
                known = (
                    {"result": RESULTS[method]} if method in RESULTS else {"error": {"code": -32601, "message": "?"}}
                )
                self._send(200, json.dumps({"jsonrpc": "2.0", "id": message["id"], **known}), "application/json")

        def do_GET(self) -> None:
            self._send(405, "", "text/plain")

        def _send(self, status: int, body: str, content_type: str) -> None:
            data = body.encode()
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/mcp"
    finally:
        server.shutdown()
        thread.join()
        server.server_close()


def proxy_in_front_of(url: str, log: Path) -> StdioServerParameters:
    flags = ["--upstream-url", url, "--bearer-env", "EXA_API_KEY", "--price", "hosted", "--hosted-prices", PRICES]
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "webench.harness.proxy", *flags, "--log", str(log)],
        env={"EXA_API_KEY": KEY},
        cwd=str(ROOT),
    )


async def called(url: str, log: Path) -> tuple[dict[str, Any], CallToolResult]:
    """The last line the proxy logs for one search, and what the agent gets."""
    with anyio.fail_after(60):
        async with Client(proxy_in_front_of(url, log)) as client:
            result = await client.call_tool("web_search_exa", {"query": "q"})
    return json.loads(log.read_text().splitlines()[-1]), result


JSON_ERROR = '{"jsonrpc": "2.0", "id": null, "error": {"code": -32000, "message": "Slow down"}}'


@pytest.mark.parametrize(
    ("refusal", "said"),
    [
        (Refusal(429, ""), "HTTP 429"),
        (Refusal(429, "Too many requests, please slow down"), "HTTP 429: Too many requests, please slow down"),
        (Refusal(402, '{"error": "no credits left"}', "application/json"), 'HTTP 402: {"error": "no credits left"}'),
        (Refusal(429, JSON_ERROR, "application/json"), "HTTP 429: Slow down"),
        (Refusal(503, "<h1>Unavailable</h1>", "text/html"), "HTTP 503: <h1>Unavailable</h1>"),
    ],
    ids=["bare", "text", "json", "json-rpc", "html"],
)
async def test_a_call_refused_by_status_is_logged_with_the_status_and_what_the_server_said(
    refusal: Refusal, said: str, tmp_path: Path
) -> None:
    with hosted({"tools/call": refusal}) as url:
        record, result = await called(url, tmp_path / "calls.jsonl")

    assert record["error"] == f"MCPError: {said}"
    assert result.is_error is True
    assert [block.text for block in result.content if isinstance(block, TextContent)] == [record["error"]]


async def test_a_key_the_refusal_repeats_is_not_logged(tmp_path: Path) -> None:
    with hosted({"tools/call": Refusal(401, f"unknown key {KEY}")}) as url:
        record, _ = await called(url, tmp_path / "calls.jsonl")

    assert record["error"].startswith("MCPError: HTTP 401: unknown key ")
    assert KEY not in json.dumps(record)


async def test_a_served_call_and_an_unknown_method_are_left_as_they_were(tmp_path: Path) -> None:
    with hosted({}) as url:
        record, result = await called(url, tmp_path / "calls.jsonl")

    assert record["error"] is None
    assert result.is_error is not True


@pytest.mark.parametrize("method", ["initialize", "tools/list"])
async def test_a_server_that_refuses_to_start_leaves_the_reason_beside_the_log(method: str, tmp_path: Path) -> None:
    log = tmp_path / "calls.jsonl"

    with hosted({method: Refusal(429, f"Too many requests for {KEY}")}) as url:
        params = proxy_in_front_of(url, log)
        with pytest.raises(Exception), anyio.fail_after(60):  # noqa: B017 -- the client's words for it don't matter
            async with Client(params):
                pass

    assert not log.exists()
    reason = (tmp_path / "calls.failed").read_text()
    assert "HTTP 429: Too many requests for " in reason
    assert KEY not in reason


async def answer_of_a_run_that_leaves(files: Mapping[str, str], harness: Harness, scratch: Path) -> AnswerLine:
    """What the session makes of a run that answered from memory and left ``files`` in its home."""

    async def run(*_: Any, cwd: Path, **__: Any) -> ProcessResult:
        for name, text in files.items():
            (cwd / name).write_text(text)
        lines = claude_stream("exa", "Lima.") if harness == "claude-code" else codex_stream("Lima.")
        return ProcessResult(lines=lines, timed_out=False, exit_code=0, seconds=2.0)

    plan = HarnessPlan(
        model="claude-opus-5-5",
        arm=HarnessArm(harness=harness, server="exa-mcp"),
        settings=load_harness_settings(ROOT / "harness_configs.toml"),
        programs=Programs(proxy=("proxy",), webrouter_mcp=("wr",), nimble_only=("no",)),
        budgets={},
        keys={"EXA_API_KEY": KEY},
        server_key_names=["EXA_API_KEY"],
        hello=Hello(webrouter="0.19.0", router="0.3.0"),
        inherited={},
    )
    session = HarnessSession(plan, run, scratch)
    job = Job(
        prompt_id="q1",
        text="Capital of Peru?",
        model=plan.model,
        budget_usd=1.0,
        price_in_per_m=3.0,
        price_out_per_m=15.0,
        max_calls=20,
        max_turns=10,
    )
    await session.send(job)
    async with asyncio.timeout(10.0):
        await session.receive()
        line = await session.receive()
    assert isinstance(line, AnswerLine)
    return line


@pytest.mark.parametrize("harness", ["claude-code", "codex"])
async def test_the_stored_answer_says_why_its_server_never_started(harness: Harness, tmp_path: Path) -> None:
    files = {"calls.failed": "MCPError: HTTP 429: Too many requests"}

    line = await answer_of_a_run_that_leaves(files, harness, tmp_path)

    assert line.ok is False
    assert line.error == "server failed: exa (MCPError: HTTP 429: Too many requests)"


async def test_a_server_that_started_at_the_second_try_did_not_fail(tmp_path: Path) -> None:
    files = {"calls.failed": "MCPError: HTTP 429", "calls.jsonl": ""}

    line = await answer_of_a_run_that_leaves(files, "claude-code", tmp_path)

    assert line.error is None
