"""What tests share: record builders, a clock, a sleeper and an answer writer.

Defaults give an ok, scored research response. Vendor configs are named ``vendor.tool@tier`` and keyed by their real
hash under ``WRITER``, as ``webench run`` keys them.
"""

import itertools
from collections.abc import Iterable, Sequence
from datetime import UTC, datetime, timedelta
from typing import Any

from webench.agent import prompt as agent_prompt
from webench.answer_writer import WrittenAnswer
from webench.config import VendorConfig
from webench.hashing import agent_config_hash, vendor_config_hash
from webench.models import (
    AgentConfig,
    AnswerWriterConfig,
    CostSource,
    ErrorKind,
    Prompt,
    Response,
    ResponseStatus,
    RunManifest,
    Side,
    Split,
    Step,
    Tool,
    Verdict,
    VerdictStatus,
    Vertical,
)
from webench.store.folder import manifest_entries
from webench.vendors.errors import VendorFailure

T0 = datetime(2026, 11, 24, 12, 0, tzinfo=UTC)
SCORER = "web-evals-v1.0@1.0.0"
WRITER = AnswerWriterConfig(
    vendor="anthropic", model="claude-sonnet-5-5", prompt="answer_writer.v1.txt", prompt_sha256="0" * 64, temperature=1
)
_response_ids = itertools.count(1)


def config(name: str, **params: Any) -> VendorConfig:
    """``config("exa.search@high", max_results=10)``."""
    head, tier = name.split("@")
    vendor, tool = head.split(".")
    return VendorConfig.model_validate({"vendor": vendor, "tool": tool, "tier": tier, "params": params})


def config_hash(name: str) -> str:
    """The real hash of the named vendor config (no params) under ``WRITER``."""
    return vendor_config_hash(config(name), WRITER)


def manifest(*names: str, run_hash: str = "0123456789abcdef") -> RunManifest:
    """A run.json with the named vendor configs."""
    return RunManifest(
        run_hash=run_hash,
        suite="s",
        files=[],
        answer_writer=WRITER,
        vendor_configs=manifest_entries([config(name) for name in names], WRITER),
        versions={"webench": "0.1.0", "webrouter": "0.14.0"},
        created_at=T0,
    )


def prompt(
    prompt_id: str = "q1", vertical: Tool = "research", split: Split = "test", *, text: str = "", **extra: Any
) -> Prompt:
    """A prompt whose text is ``prompt <id>`` unless given."""
    fields = {"id": prompt_id, "tool": vertical, "query": text or f"prompt {prompt_id}", "split": split}
    return Prompt.model_validate({**fields, **extra})


def prompts(n: int, vertical: Vertical = "search") -> list[Prompt]:
    """``q1..qn`` for search, ``r1..rn`` for research."""
    prefix = "q" if vertical == "search" else "r"
    return [prompt(f"{prefix}{i}", vertical) for i in range(1, n + 1)]


def response(
    prompt_id: str,
    vendor_config: str = "exa.research@high",
    *,
    status: ResponseStatus = "ok",
    vendor_s: float = 1.0,
    cost: float | None = 0.01,
    cost_source: CostSource | None = "reported",
    writer_s: float | None = None,
    writer_cost: float | None = None,
    response_id: str | None = None,
    error_kind: ErrorKind | None = None,
    error: str | None = None,
) -> Response:
    """An ok response has a vendor step (and an answer writer step with ``writer_s``); a failed one its error."""
    failed = status in ("vendor_error", "our_error")
    steps = [Step(kind="vendor", latency_s=vendor_s, cost_usd=cost, cost_source=cost_source)]
    if writer_s is not None:
        steps.append(Step(kind="answer_writer", latency_s=writer_s, cost_usd=writer_cost, cost_source="estimated"))
    return Response(
        response_id=response_id or f"r{next(_response_ids)}",
        prompt_id=prompt_id,
        vendor_config=vendor_config,
        vendor_config_hash=config_hash(vendor_config),
        started_at=T0,
        status=status,
        attempts=1,
        text="An answer." if status == "ok" else None,
        error_kind=error_kind,
        error=error or (f"{status}: boom" if failed else None),
        steps=steps if status == "ok" else [],
    )


def agent_config(model: str = "claude-sonnet-5-5", side: Side | None = "base", **over: Any) -> AgentConfig:
    """``<model>@<side>`` at $0.36 a question; the base side is a pinned release, the candidate a commit."""
    fields = {
        "name": f"{model}@{side}",
        "model": model,
        "side": side,
        "budget_usd": 0.36,
        "price_in_per_m": 2.0,
        "price_out_per_m": 10.0,
        "webrouter": "webrouter[all]==0.18.0" if side == "base" else "git:0123abc",
        "router": "data-driven",
        "release": "0.1.3" if side == "base" else "0.2.0",
        "prompt_sha256": agent_prompt.prompt_sha256(),  # what this repo's worker says it runs
        "loop": agent_prompt.LOOP_VERSION,
    }
    return AgentConfig.model_validate({**fields, **over})


def model_turn(cost: float | None = 0.003, *, latency_s: float = 2.0) -> Step:
    return Step(kind="model_turn", latency_s=latency_s, cost_usd=cost, cost_source="estimated", tokens_in=800)


def web_call(
    method: str | None = "search",
    cost: float | None = 0.005,
    *,
    latency_s: float = 1.0,
    served_by: str | None = "search:parallel",
    router: str | None = "data-driven 0.1.3",
    request: str | None = None,
    error: str | None = None,
    wait_s: float | None = None,
) -> Step:
    """A web call the agent made; with ``error`` it failed and the answer went on."""
    return Step(
        kind="web_call",
        request=request,
        latency_s=latency_s,
        cost_usd=cost,
        cost_source="reported" if cost is not None else None,
        method=method,
        served_by=served_by,
        router=router,
        error=error,
        wait_s=wait_s,
    )


def agent_response(
    prompt_id: str, config: AgentConfig, *, steps: Sequence[Step] | None = None, status: ResponseStatus = "ok"
) -> Response:
    """An agent's answer: one web call between two model turns unless ``steps`` says otherwise. A failed one keeps
    its steps, since it still spent money."""
    failed = status in ("vendor_error", "our_error")
    return Response(
        response_id=f"r{next(_response_ids)}",
        prompt_id=prompt_id,
        vendor_config=config.name,
        vendor_config_hash=agent_config_hash(config),
        started_at=T0,
        status=status,
        attempts=1,
        text="An answer." if status == "ok" else None,
        error=f"{status}: boom" if failed else None,
        steps=list(steps) if steps is not None else [model_turn(), web_call(), model_turn()],
    )


def verdict(resp: Response, *, version: str = SCORER, status: VerdictStatus = "ok", **dims: float | None) -> Verdict:
    return Verdict(
        response_id=resp.response_id,
        prompt_id=resp.prompt_id,
        vendor_config_hash=resp.vendor_config_hash,
        scorer_version=version,
        status=status,
        dims=dims or {"coverage": 8.0},
        scored_at=T0,
    )


class FakeClock:
    """A second later on every read."""

    def __init__(self, start: datetime = T0) -> None:
        self.t = start

    def now(self) -> datetime:
        self.t += timedelta(seconds=1)
        return self.t


class FakeSleeper:
    """Records every requested sleep; never sleeps."""

    def __init__(self) -> None:
        self.sleeps: list[float] = []

    async def __call__(self, seconds: float) -> None:
        self.sleeps.append(seconds)


class FakeWriter:
    """An ``AnswerWriter`` stand-in: raises the scripted failures in order, then writes ``answer to <prompt id>``.
    ``calls`` holds the results text of every call."""

    def __init__(self, script: Iterable[VendorFailure] = ()) -> None:
        self.script = list(script)
        self.calls: list[str] = []

    async def write(self, prompt: Prompt, results_text: str) -> WrittenAnswer:
        self.calls.append(results_text)
        if self.script:
            raise self.script.pop(0)
        step = Step(kind="answer_writer", latency_s=1.5, cost_usd=0.01, cost_source="estimated")
        return WrittenAnswer(text=f"answer to {prompt.id}", step=step)
