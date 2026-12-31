"""Reply parsing, spend accounting and the single call; retry tests count requests at a local HTTP server."""

import asyncio
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

import anthropic
import openai
import pytest

from question_generation.llm import LLM, Spend, parse_json


def test_parse_json_ignores_surrounding_text() -> None:
    assert parse_json('Sure! {"query": "q", "skip": false} trailing {"x": 1}') == {"query": "q", "skip": False}


def test_parse_json_without_object() -> None:
    with pytest.raises(ValueError, match="no JSON"):
        parse_json("no braces here")


def test_spend_prices_per_million_tokens() -> None:
    spend = Spend()
    spend.add("claude-sonnet-5-5", 1_000_000, 100_000, "write")
    spend.add("gpt-6.1-terra", 2_000_000, 0, "noweb")
    assert spend.usd == {"write": pytest.approx(3.0), "noweb": pytest.approx(2.0)}
    assert spend.total() == pytest.approx(5.0)


def test_a_long_prompt_costs_more_on_the_small_model_only() -> None:
    spend = Spend()
    for model in ("claude-haiku-5-5", "claude-sonnet-5-5"):
        spend.add(model, 100_000, 0, f"{model} short")
        spend.add(model, 200_000, 0, f"{model} long")
    assert [round(usd, 2) for usd in spend.usd.values()] == [0.01, 0.10, 0.20, 0.40]


def test_ask_once_makes_one_call_and_raises_its_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    llm = LLM(Spend(), concurrency=1)
    calls: list[str] = []

    async def down(model: str, prompt: str, stage: str, max_tokens: int) -> str:
        calls.append(model)
        raise RuntimeError("API down")

    llm.single_calls["anthropic"] = down
    with pytest.raises(RuntimeError, match="API down"):
        asyncio.run(llm.ask_once("anthropic", "claude-sonnet-5-5", "prompt", "fit"))
    assert calls == ["claude-sonnet-5-5"]


FAMILIES = [("anthropic", "claude-sonnet-5-5", "/v1/messages"), ("openai", "gpt-6.1-sol", "/v1/responses")]


@pytest.fixture
def failing_api(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[LLM, list[str]]]:
    requests: list[str] = []

    class Outage(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            body = b'{"error": {"message": "invented outage"}}'
            requests.append(self.path)
            self.send_response(500)
            self.send_header("content-type", "application/json")
            self.send_header("retry-after-ms", "1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with HTTPServer(("127.0.0.1", 0), Outage) as server:
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        url = f"http://127.0.0.1:{server.server_port}"
        claude = anthropic.AsyncAnthropic(base_url=url, api_key="test-key")
        gpt = openai.AsyncOpenAI(base_url=f"{url}/v1", api_key="test-key")
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        worker.start()
        try:
            yield LLM(Spend(), concurrency=1, anthropic_client=claude, openai_client=gpt), requests
        finally:
            server.shutdown()
            worker.join()
            asyncio.run(claude.close())
            asyncio.run(gpt.close())


@pytest.mark.parametrize(("family", "model", "path"), FAMILIES)
def test_ask_once_sends_one_request_when_the_api_fails(
    failing_api: tuple[LLM, list[str]], family: str, model: str, path: str
) -> None:
    llm, requests = failing_api
    with pytest.raises(Exception, match="invented outage"):
        asyncio.run(llm.ask_once(family, model, "prompt", "fit"))
    assert requests == [path]


@pytest.mark.parametrize(("family", "model", "path"), FAMILIES)
def test_the_build_call_keeps_the_clients_own_retries(
    failing_api: tuple[LLM, list[str]], family: str, model: str, path: str
) -> None:
    llm, requests = failing_api

    async def call() -> str:
        return await llm.calls[family](model, "prompt", "write", 100)

    with pytest.raises(Exception, match="invented outage"):
        asyncio.run(call())
    assert requests == [path] * 3
