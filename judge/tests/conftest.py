import os

# Before anything imports LiteLLM: never let it load a developer's .env into the tests.
os.environ.setdefault("LITELLM_MODE", "PRODUCTION")
# And never fetch its model price list from the network.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import json  # noqa: E402
import socket  # noqa: E402
import threading  # noqa: E402
from collections.abc import Callable  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import httpx  # noqa: E402
import pytest  # noqa: E402
import requests  # noqa: E402
from web_router import WebRouter  # noqa: E402

from fakes import (  # noqa: E402
    FakeHTTP,
    FakeLiteLLM,
    FakeModel,
    FakeTools,
    Golden,
    JudgeFakes,
    RouterEvidence,
    ShipVersion,
    check_golden,
)
from web_evals.clients import common as client_common  # noqa: E402
from web_evals.clients.evidence.web_tools import WebRouterEvidence  # noqa: E402
from web_evals.clients.models import catalog  # noqa: E402
from web_evals.clients.models.bedrock_client import BedrockClient  # noqa: E402
from web_evals.clients.models.litellm_client import LiteLLMClient  # noqa: E402
from web_evals.clients.models.payloads import ConverseReply  # noqa: E402
from web_evals.clients.models.valar_client import ValarClient  # noqa: E402
from web_evals.harness import costs  # noqa: E402
from web_evals.scoring import judge_version  # noqa: E402
from web_evals.scoring.evidence import fact_check  # noqa: E402

_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--regen-golden", action="store_true", help="rewrite tests/golden/ from today's rendering")


@pytest.fixture
def golden(request: pytest.FixtureRequest) -> Golden:
    """Compare a value with its golden file (``fakes.check_golden``), or rewrite the file under ``--regen-golden``."""
    regen = bool(request.config.getoption("--regen-golden"))
    return lambda name, value, message: check_golden(name, value, message, regen=regen)


def _live(request: pytest.FixtureRequest) -> bool:
    """Whether the test is marked ``live`` (``test_live.py``, deselected unless asked for with ``-m live``): the one
    kind of test that calls real APIs with the shell's keys."""
    return request.node.get_closest_marker("live") is not None


@pytest.fixture(autouse=True)
def no_network(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail loudly on any connection or lookup beyond localhost, so a broken guard can't make a live call; a test
    marked ``live`` alone is let through."""
    if _live(request):
        return

    def refuse(target: object) -> RuntimeError:
        return RuntimeError(f"tests must not reach the network: {target!r}")

    def guard(connect: Any) -> Any:
        def guarded(sock: socket.socket, address: Any) -> Any:
            if isinstance(address, tuple) and address[0] not in _LOCAL_HOSTS:
                raise refuse(address)
            return connect(sock, address)

        return guarded

    real_getaddrinfo = socket.getaddrinfo

    def getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
        if host is not None and (host.decode() if isinstance(host, bytes) else host) not in _LOCAL_HOSTS:
            raise refuse(host)
        return real_getaddrinfo(host, *args, **kwargs)

    monkeypatch.setattr(socket.socket, "connect", guard(socket.socket.connect))
    monkeypatch.setattr(socket.socket, "connect_ex", guard(socket.socket.connect_ex))
    monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)


# Settings a developer's shell may carry that change what a test runs: keys, hosts, windows, thinking, AWS.
_LOCAL_SETTINGS = (
    "VALAR_API_KEY", "VALAR_BASE_URL", "WEB_EVALS_VALAR_WINDOW", "NIMBLE_API_KEY", "NIMBLE_BASE_URL", "EXA_API_KEY",
    "EXA_BASE_URL", "PARALLEL_API_KEY", "PARALLEL_BASE_URL", "JUDGE_API_BASE", "JUDGE_API_KEY",
    "WEB_EVALS_REASONING_EFFORT", "WEB_EVALS_MAX_THINKING_TOKENS", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_PROFILE",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "OPENAI_API_KEY", "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY", "WEB_EVALS_OPENROUTER_PROVIDERS", "AWS_ENDPOINT_URL", "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
    "OLLAMA_API_BASE",
)  # fmt: skip


@pytest.fixture(autouse=True)
def no_local_credentials(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test starts from no keys and no AWS config, whatever the developer's shell or ~/.aws holds; but a test
    marked ``live``, which runs on them."""
    if _live(request):
        return
    for name in _LOCAL_SETTINGS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", os.devnull)
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", os.devnull)
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")


@pytest.fixture
def backoff_waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Every retry wait (model calls, web calls, evidence retries) recorded instead of slept."""
    waits: list[float] = []
    for module in (client_common, fact_check):
        monkeypatch.setattr(module, "_sleep", waits.append)
    return waits


@pytest.fixture
def no_backoff(backoff_waits: list[float]) -> None:
    """Retries without their backoff sleeps."""


@pytest.fixture
def fake_judge(monkeypatch: pytest.MonkeyPatch, no_backoff: None) -> JudgeFakes:
    """Every model call a ``Judge`` makes goes to one ``FakeModel``, and every web call of an evidence provider to one
    ``FakeTools``; with every key set, as a configured run has them. The clients are made as in a real run (a key
    still has to be there), only their calls are faked; tools passed to ``gather_evidence`` are used as they are."""
    fakes = JudgeFakes(model=FakeModel(), web=FakeTools())
    for key in ("VALAR_API_KEY", "NIMBLE_API_KEY", "EXA_API_KEY", "PARALLEL_API_KEY"):
        monkeypatch.setenv(key, "test-key")

    def converse(client: Any, request: dict[str, Any], *, after_timeout: bool = False) -> ConverseReply:
        fakes.model.clients.append((threading.current_thread().name, client))
        return fakes.model.converse(request)

    for cls in (ValarClient, LiteLLMClient, BedrockClient):
        monkeypatch.setattr(cls, "converse", converse)

    def search(tools: WebRouterEvidence, query: str, **options: Any) -> str:
        fakes.web_calls.append((tools.provider, id(tools)))
        return fakes.web.search(query, **options)

    def fetch(tools: WebRouterEvidence, url: str, **options: Any) -> str:
        fakes.web_calls.append((tools.provider, id(tools)))
        return fakes.web.fetch(url, **options)

    monkeypatch.setattr(WebRouterEvidence, "search", search)
    monkeypatch.setattr(WebRouterEvidence, "fetch", fetch)
    return fakes


@pytest.fixture
def no_list_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    """No list prices: neither the judge's shipped model prices nor WebRouter's web-call prices, so only a prices file
    prices anything (the reference model and providers, unpriced, stand for any model or provider with no price)."""
    monkeypatch.setattr(costs, "_list_prices", dict)
    monkeypatch.setattr(costs.web_router_prices, "estimate", lambda *args, **kwargs: None)


@pytest.fixture
def ship_version(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ShipVersion:
    """``ship_version(name, change=None)`` ships ``name`` beside the real versions: a copy of web-evals-v1.0 (under
    that name, changed by ``change``)."""

    def ship(name: str, change: Callable[[dict[str, Any]], Any] | None = None) -> None:
        shipped = tmp_path / "versions"
        shipped.mkdir(exist_ok=True)
        for path in judge_version.VERSIONS_DIR.glob("*.json"):
            (shipped / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
        data = json.loads((shipped / "web-evals-v1.0.json").read_text(encoding="utf-8"))
        if change:
            change(data)
        data["version"] = name
        (shipped / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setattr(judge_version, "VERSIONS_DIR", shipped)

    return ship


@pytest.fixture
def router_evidence(monkeypatch: pytest.MonkeyPatch) -> RouterEvidence:
    """``router_evidence(provider, handler)``: ``WebRouterEvidence`` for ``provider`` whose WebRouter searches are
    answered by ``handler`` (an ``httpx.Request`` to an ``httpx.Response``)."""

    def make(provider: str, handler: Callable[[Any], Any]) -> WebRouterEvidence:
        monkeypatch.setenv(
            {"nimble": "NIMBLE_API_KEY", "exa": "EXA_API_KEY", "parallel": "PARALLEL_API_KEY"}[provider], "k"
        )
        if provider == "nimble":
            # The Nimble SDK builds its own httpx clients, so its transport is replaced underneath them.
            monkeypatch.setattr(httpx.HTTPTransport, "handle_request", lambda self, request: handler(request))
            options: dict[str, Any] = {"api_key": "k", "max_retries": 0}
        else:
            options = {"api_key": "k", "transport": httpx.MockTransport(handler)}
        return WebRouterEvidence(provider, router=WebRouter(provider, provider_config={provider: options}))

    return make


@pytest.fixture
def http(monkeypatch: pytest.MonkeyPatch) -> FakeHTTP:
    """Every ``requests`` post (Valar's model calls, the page readers') goes to one ``FakeHTTP``."""
    fake = FakeHTTP()
    monkeypatch.setattr(requests.Session, "post", lambda session, url, **kwargs: fake.post(session, url, **kwargs))
    return fake


@pytest.fixture
def fake_litellm(monkeypatch: pytest.MonkeyPatch) -> FakeLiteLLM:
    """Every LiteLLM completion goes to one ``FakeLiteLLM``."""
    fake = FakeLiteLLM()
    module = catalog.import_litellm()
    monkeypatch.setattr(module, "completion", fake.completion)
    monkeypatch.setattr(module, "stream_chunk_builder", fake.stream_chunk_builder)
    return fake
