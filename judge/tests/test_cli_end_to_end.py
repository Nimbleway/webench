"""``web-evals score`` end to end, as a user runs it: a subprocess over a two-line JSONL, with its model (Valar) and its
evidence provider (Exa) pointed at a stub on localhost through their base-URL variables. No keys, no internet."""

import json
import os
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from fakes import valar_stream

GLM = "valar:zai-org/GLM-5.3"  # the model, named: there is no default
SOURCE = "https://source.example/capitals"
PAGE = "Paris is the capital of France."

# One reply fits every single-call prompt: the requirements and completeness stages read their keys, the dimension
# prompts read ``score`` and ``text`` (each stage's shape allows extra keys).
STAGE_REPLY = {
    "set_question": False,
    "requirements": [{"id": 1, "requirement": "Name the capital of France", "critical": True}],
    "checks": [{"id": 1, "status": "covered", "answer_value": "Paris"}],
    "score": 8,
    "text": "stub rationale",
}
VERIFICATION = {
    "claims": [{"claim": "Paris is the capital of France", "verdict": "supported", "requirement_id": 1,
                "evidence_url": SOURCE}],
    "citation_checks": [{"url": SOURCE, "claim": "Paris is the capital of France", "supports": True}],
    "summary": "The answer's one claim is supported by its source.",
}  # fmt: skip


def _valar_reply(body: dict[str, Any]) -> list[dict[str, Any]]:
    """Content blocks for one Messages request: the verifier searches and reads its source once, then reports;
    every other call gets ``STAGE_REPLY``."""
    if not body.get("tools"):
        return [{"type": "text", "text": json.dumps(STAGE_REPLY)}]
    answered = any(
        isinstance(block, dict) and block.get("type") == "tool_result"
        for message in body["messages"]
        for block in message["content"]
    )
    if answered:
        return [{"type": "text", "text": json.dumps(VERIFICATION)}]
    return [
        {"type": "tool_use", "id": "s1", "name": "web_search", "input": {"query": "capital of France"}},
        {"type": "tool_use", "id": "f1", "name": "fetch_page", "input": {"url": SOURCE}},
    ]


class _Stub(BaseHTTPRequestHandler):
    """Valar's ``/v1/messages`` and Exa's ``/search`` and ``/contents``, on one localhost port."""

    hits: list[str]

    def do_POST(self) -> None:  # noqa: N802 — the name http.server dispatches to
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.hits.append(self.path)
        if self.path == "/v1/messages":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            blocks = _valar_reply(body)
            stop = "tool_use" if blocks[-1]["type"] == "tool_use" else "end_turn"
            payload = {"content": blocks, "stop_reason": stop, "usage": {"input_tokens": 10, "output_tokens": 5}}
            self.wfile.write(("\n".join(valar_stream(payload)) + "\n").encode())
            return
        if self.path == "/search":
            reply: dict[str, Any] = {"results": [{"title": "Capitals", "url": SOURCE, "text": PAGE}]}
        elif self.path == "/contents":
            reply = {"results": [{"url": SOURCE, "text": PAGE}]}
        else:
            self.send_error(404)
            return
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format: str, *args: Any) -> None:
        pass


@pytest.fixture
def stub() -> Iterator[tuple[str, list[str]]]:
    hits: list[str] = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), type("Stub", (_Stub,), {"hits": hits}))
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", hits
    finally:
        server.shutdown()
        server.server_close()


def test_score_runs_end_to_end_against_stubs(stub: tuple[str, list[str]], tmp_path: Path) -> None:
    url, hits = stub
    answers = tmp_path / "answers.jsonl"
    schema = {"type": "object", "properties": {"capital": {"type": "string"}}, "required": ["capital"]}
    lines = [
        {"id": "plain", "question": "What is the capital of France?", "answer": "Paris [1]",
         "citations": [{"url": SOURCE, "title": "Capitals"}]},
        {"id": "schema", "question": "What is the capital of France?", "answer": '{"capital": "Paris"}',
         "citations": [{"url": SOURCE}], "output_schema": schema},
    ]  # fmt: skip
    answers.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    env = {
        **os.environ,  # conftest has already removed any real key or host from it
        "VALAR_API_KEY": "stub",
        "VALAR_BASE_URL": url,
        "EXA_API_KEY": "stub",
        "EXA_BASE_URL": url,
        # Anything bound beyond localhost goes to a closed port and fails, so a missed seam can't reach the internet.
        "HTTP_PROXY": "http://127.0.0.1:9",
        "HTTPS_PROXY": "http://127.0.0.1:9",
        "ALL_PROXY": "http://127.0.0.1:9",
        "NO_PROXY": "127.0.0.1,localhost",
    }
    run = subprocess.run(
        [sys.executable, "-m", "web_evals", "score", str(answers), "--model", GLM, "--evidence", "exa"],
        env=env, capture_output=True, text=True, encoding="utf-8", timeout=120,
    )  # fmt: skip
    assert run.returncode == 0, run.stderr
    records = [json.loads(line) for line in run.stdout.splitlines()]
    assert [r["id"] for r in records] == ["plain", "schema"]
    for record in records:
        assert record["error"] is None
        assert record["evidence"]["evidence_provider"] == "exa"
        judgement = record["judgement"]
        assert judgement["overall"] is not None
        assert judgement["settings"]["hosts"] == {"valar": url, "exa": url}
        scored = {name: d["score"] for name, d in judgement["dimensions"].items() if d["status"] == "scored"}
        assert scored and all(1 <= score <= 10 for score in scored.values())
    assert records[0]["judgement"]["dimensions"]["schema_compliance"]["status"] == "not_applicable"
    assert records[1]["judgement"]["dimensions"]["schema_compliance"]["status"] == "scored"
    assert {"/v1/messages", "/search", "/contents"} <= set(hits)
