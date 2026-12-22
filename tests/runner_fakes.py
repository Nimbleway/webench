"""Fakes for tests: scripted vendors and tools, an in-memory record sink that can crash after
N appends, and a raw index over what the sink saved. The clock, sleeper and answer writer are ``fixtures``'.

Every fake counts its calls. No network, no keys.
"""

import asyncio
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from tests.fixtures import WRITER, FakeClock, FakeSleeper, FakeWriter
from webench.config import VendorConfig
from webench.datasets import PromptFile, Suite
from webench.dry_run.ports import KeyStatus
from webench.models import AnswerWriterConfig, ErrorKind, Prompt, Response, Vertical
from webench.rules import Key, final_responses
from webench.runner.limits import Limits
from webench.runner.plan import PlannedCalls, Selection, planned_calls
from webench.runner.run import RunTally, run_calls
from webench.store import RunFolder
from webench.tools import ResponseDraft, ToolAdapter, vendor_step
from webench.vendors import SearchResult, VendorOutput
from webench.vendors.errors import ErrorClass, VendorFailure, VendorOutputFailure

SUITE = Suite(
    name="v2-search",
    files=[
        PromptFile(path="webrouter-v2/scale_s21.questions.jsonl", sha256="1" * 64, tools=["search"]),
        PromptFile(path="webrouter-v2/scale_r21.questions.jsonl", sha256="2" * 64, tools=["research"]),
    ],
)


class SimulatedCrash(Exception):
    """Raised by MemorySink to stand in for a process dying between two writes."""


def err(
    kind: ErrorKind, error_class: ErrorClass, status: int | None = None, retry_after: float | None = None
) -> VendorFailure:
    return VendorFailure(error_class, kind, status_code=status, retry_after=retry_after, message=f"{kind} ({status})")


def timeout() -> VendorFailure:
    return err("timeout", "retryable")


def rate_limit(retry_after: float | None = None) -> VendorFailure:
    return err("rate_limit", "retryable", 429, retry_after)


def out_of_credit() -> VendorFailure:
    return err("credit", "ours", 402)


def vendor_failure() -> VendorFailure:
    return err("target", "vendor", 400)


OK = VendorOutput(
    vendor="fake",
    tool="search",
    results=[SearchResult(title="A", url="https://a.example", content="ok")],
    cost_usd=0.01,
    cost_source="reported",
    latency_s=0.5,
)
Scripted = VendorOutput | VendorFailure


class FakeVendor:
    """Answers each call from ``script`` in order; once the script runs out, repeats ``then``. With ``gate`` set,
    every call waits for it, so a test can hold calls in flight."""

    def __init__(self, script: Iterable[Scripted] = (), then: Scripted = OK, gate: asyncio.Event | None = None) -> None:
        self.script = list(script)
        self.then = then
        self.gate = gate
        self.prompt_ids: list[str] = []
        self.in_flight = 0
        self.max_in_flight = 0

    @property
    def calls(self) -> int:
        return len(self.prompt_ids)

    async def next(self, prompt_id: str) -> VendorOutput:
        self.prompt_ids.append(prompt_id)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.gate is not None:
                await self.gate.wait()
            for _ in range(3):  # yield, so other calls overlap and concurrency limits are observable
                await asyncio.sleep(0)
            step = self.script.pop(0) if self.script else self.then
            if isinstance(step, VendorFailure):
                raise step
            return step
        finally:
            self.in_flight -= 1


class FakeTool:
    """A ``ToolAdapter``: search (vendor, then answer writer) or research (submit, then poll), over fake vendors keyed
    by vendor config name. Counts the calls in flight across all its vendors."""

    def __init__(self, name: Vertical, vendors: dict[str, FakeVendor], answer_writer: FakeWriter | None = None) -> None:
        self.name: Vertical = name
        self.submits_job = name == "research"
        self.vendors = vendors
        self.answer_writer = answer_writer or FakeWriter()
        self.polls = 0
        self.asked: list[Prompt] = []  # each prompt call() was given
        self.in_flight = 0
        self.max_in_flight = 0

    async def call(self, config: VendorConfig, prompt: Prompt) -> VendorOutput:
        self.asked.append(prompt)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            out = await self.vendors[config.name].next(prompt.id)
        finally:
            self.in_flight -= 1
        if self.submits_job:
            out = out.model_copy(update={"request_id": f"job-{prompt.id}-{len(self.vendors[config.name].prompt_ids)}"})
        return out

    async def poll(self, config: VendorConfig, submitted: VendorOutput) -> VendorOutput:
        self.polls += 1
        return VendorOutput(
            vendor=config.vendor,
            tool="research",
            response="researched",
            request_id="vendor-request",  # like WebRouter's result: the vendor's own id, not the job's
            cost_usd=0.1,
            cost_source="reported",
            latency_s=30,  # like WebRouter's result: the wait only, not the submit
        )

    async def response(self, output: VendorOutput, prompt: Prompt) -> ResponseDraft:
        if self.name != "search":
            return ResponseDraft(text=output.response or "", citations=output.citations, steps=[vendor_step(output)])
        if not output.results:
            raise VendorOutputFailure("vendor", "empty", message="no results")
        written = await self.answer_writer.write(prompt, "")
        return ResponseDraft(text=written.text, citations=[], steps=[vendor_step(output), written.step])

    def vendor_calls(self) -> int:
        return sum(v.calls for v in self.vendors.values())


class MemorySink:
    """responses.jsonl and raw/ in memory. After ``crash_after(n)``, the first n appends are stored and the next one
    raises SimulatedCrash without storing anything, like a process dying right after the n-th write."""

    def __init__(self) -> None:
        self.responses: list[Response] = []
        self.raw: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.appends = 0
        self.crash_at: int | None = None

    def crash_after(self, n: int) -> "MemorySink":
        self.crash_at = self.appends + n
        return self

    def _tick(self) -> None:
        if self.crash_at is not None and self.appends >= self.crash_at:
            self.crash_at = None
            raise SimulatedCrash(f"crashed after {self.appends} appends")
        self.appends += 1

    def append_response(self, response: Response) -> None:
        self._tick()
        self.responses.append(response)

    def append_raw(self, vendor_config_hash: str, response_id: str, payload: dict[str, Any]) -> None:
        self._tick()
        self.raw.setdefault(vendor_config_hash, []).append((response_id, payload))

    def finals(self) -> dict[Key, Response]:
        return final_responses(self.responses)

    def done(self) -> set[tuple[str, str]]:
        """(prompt_id, vendor_config name) of every vendor call with a final record."""
        return {(r.prompt_id, r.vendor_config) for r in self.finals().values() if r.status != "pending"}


class MemoryRawIndex:
    """Saved search results for vendor calls whose final record failed only at the answer writer."""

    def __init__(self, sink: MemorySink) -> None:
        self.sink = sink

    def saved(self, prompt_id: str, vendor_config_hash: str) -> VendorOutput | None:
        final = self.sink.finals().get((prompt_id, vendor_config_hash))
        if final is None or final.failed_step != "answer_writer":
            return None
        saved = (
            payload
            for response_id, payload in self.sink.raw.get(vendor_config_hash, [])
            if response_id == final.response_id
        )
        return next((VendorOutput.model_validate(payload) for payload in saved), None)


class FakeHistory:
    def __init__(
        self,
        costs: dict[str, float] | None = None,
        latencies: dict[str, float] | None = None,
        answer_writer: float | None = 0.002,
    ) -> None:
        self.costs = costs or {}
        self.latencies = latencies or {}
        self.answer_writer = answer_writer

    def mean_cost(self, vendor_config_hash: str) -> float | None:
        return self.costs.get(vendor_config_hash)

    def mean_latency(self, vendor_config_hash: str) -> float | None:
        return self.latencies.get(vendor_config_hash)

    def answer_writer_mean_cost(self) -> float | None:
        return self.answer_writer


class FakePrices:
    """List prices by (vendor, tool, tier), and one answer writer completion's token price (None: unknown)."""

    def __init__(
        self, prices: dict[tuple[str, str, str], float] | None = None, answer_writer: float | None = None
    ) -> None:
        self.prices = prices or {}
        self.answer_writer = answer_writer

    def price(self, config: VendorConfig) -> float | None:
        return self.prices.get((config.vendor, config.tool, config.tier))

    def answer_writer_price(self, answer_writer: AnswerWriterConfig) -> float | None:
        return self.answer_writer


class FakeKeys:
    """Key checks with no request at all; records which configs were checked."""

    def __init__(self, status: dict[str, KeyStatus] | None = None) -> None:
        self.status = status or {}
        self.checked: list[str] = []

    def check(self, config: VendorConfig) -> KeyStatus:
        self.checked.append(config.name)
        return self.status.get(config.vendor, "found, not checked")


def run_paths(tmp: Path) -> RunFolder:
    root = tmp / "runs" / "v2-search-01234567"
    root.mkdir(parents=True)
    return RunFolder(root)


def identity(text: str) -> str:
    return text


def plan_for(
    paths: RunFolder,
    prompts_: list[Prompt],
    configs: list[VendorConfig],
    sink: MemorySink,
    selection: Selection | None = None,
) -> PlannedCalls:
    """The plan for what ``sink`` holds, as `webench run` would make it."""
    return planned_calls(
        paths,
        prompts_,
        finals=sink.finals(),
        selection=selection or Selection(tool=configs[0].tool),
        configs=configs,
        raw_index=MemoryRawIndex(sink),
        answer_writer=WRITER,
    )


async def run_plan(
    plan_: PlannedCalls,
    tools: Mapping[Vertical, ToolAdapter],
    sink: MemorySink,
    limits: Limits | None = None,
    sleeper: FakeSleeper | None = None,
) -> RunTally:
    return await run_calls(
        plan_, tools, limits or Limits(), sink, clock=FakeClock(), sleeper=sleeper or FakeSleeper(), redact=identity
    )


def tool_map(*tools: FakeTool) -> dict[Vertical, ToolAdapter]:
    return {t.name: t for t in tools}
