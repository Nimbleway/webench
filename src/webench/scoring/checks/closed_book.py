"""Closed-book: a strong model answers a suite's prompts from memory, with no web access, and the judge scores those
answers like any other. A prompt it answers well (quality at least ``GOOD``) tests what models remember, not what a
web tool finds; the share per source is that source's memorisation rate.

The answers are a run folder of their own (``runs/v3/closed-book-<suite>-<hash>``, the model as its one vendor
config per tool), so ``judge`` and ``board`` read it as they read any run; the report is its
``checks/closed-book.json`` and ``.md``.
"""

import hashlib
import time
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Literal

from webench.hashing import canonical_json, sha256_hex
from webench.models import (
    AnswerWriterConfig,
    ManifestVendorConfig,
    Prompt,
    Record,
    Response,
    RunManifest,
    Step,
    SuiteFile,
    Vertical,
    asked,
)
from webench.ports import Clock
from webench.scoring.checks.common import call_all
from webench.scoring.checks.models import ModelClient
from webench.spend import SpendMeter
from webench.stats import wilson
from webench.store import RunFolder, append_jsonl

CHECK = "closed-book"
VENDOR = "closed-book"
DEFAULT_MODEL = "anthropic/claude-opus-5-5"
GOOD = 0.8  # "answers well": quality at or above this, on the 0-1 scale
MAX_TOKENS = 4000
UNKNOWN = "unknown"

PROMPT = """Answer the request below from your own knowledge only. You have no web access and cannot open pages or
links. Give the best answer you can; if you do not know something, say so rather than guess.

Request:
{query}"""


def source_of(prompt: Prompt) -> str:
    """Where a prompt came from: its data file's ``source_feed`` or ``source``, else its category, else unknown."""
    extra = prompt.model_extra or {}
    for key in ("source_feed", "source"):
        if isinstance(value := extra.get(key), str) and value:
            return value
    return prompt.category or UNKNOWN


def config_name(tool: Vertical) -> str:
    return f"{VENDOR}.{tool}@base"


def config_hash(model: str, tool: Vertical) -> str:
    return sha256_hex(canonical_json({"check": CHECK, "model": model, "tool": tool}))[:16]


def run_hash(suite_files: Sequence[SuiteFile], ids_file: SuiteFile | None, model: str, split: str) -> str:
    """Covers the suite's files and its ids file (as a run's hash does: the ids pick which prompts are asked), the
    model, the split and the prompt: the folder a closed-book run resumes."""
    body = {
        "files": sorted(f.sha256 for f in suite_files),
        "ids": ids_file.sha256 if ids_file else None,
        "model": model,
        "split": split,
        "prompt": PROMPT,
    }
    return sha256_hex(canonical_json(body))[:16]


def manifest(
    suite: str,
    suite_path: str | None,
    files: Sequence[SuiteFile],
    ids_file: SuiteFile | None,
    model: str,
    split: str,
    created_at: datetime,
) -> RunManifest:
    """run.json: the model stands as the answer writer and as one vendor config per tool."""
    vendor, _, name = model.partition("/")
    return RunManifest(
        run_hash=run_hash(files, ids_file, model, split),
        suite=suite,
        suite_path=suite_path,
        files=[SuiteFile(path=f.path, sha256=f.sha256) for f in files],
        answer_writer=AnswerWriterConfig(
            vendor=vendor,
            model=name,
            prompt=f"{CHECK}.prompt",
            prompt_sha256=hashlib.sha256(PROMPT.encode()).hexdigest(),
            temperature=None,  # ``LitellmClient.complete`` sends none
            max_tokens=MAX_TOKENS,
        ),
        vendor_configs={
            config_hash(model, tool): ManifestVendorConfig(
                name=config_name(tool), vendor=VENDOR, tool=tool, tier="base", params={"model": model}
            )
            for tool in ("search", "research")
        },
        versions={},
        created_at=created_at,
    )


def answer_all(
    folder: RunFolder,
    prompts: Sequence[Prompt],
    client: ModelClient,
    model: str,
    *,
    clock: Clock,
    workers: int,
    meter: SpendMeter,
    redact: Callable[[str], str] = str,
) -> str | None:
    """Ask the model each prompt, as of today, with no tool; each answer is appended to ``responses.jsonl`` as it
    finishes. Why it stopped early, else None. A failed call's error is kept through ``redact``: a model client's
    error can quote the key it was called with."""

    def one(prompt: Prompt) -> Response:
        started_at = clock.now()
        tool: Vertical = "research" if prompt.vertical == "research" else "search"
        common = {
            "response_id": f"{CHECK}-{prompt.id}-{started_at.strftime('%Y%m%dT%H%M%S%f')}",
            "prompt_id": prompt.id,
            "vendor_config": config_name(tool),
            "vendor_config_hash": config_hash(model, tool),
            "started_at": started_at,
            "attempts": 1,
        }
        began = time.monotonic()
        question = PROMPT.format(query=asked(prompt, started_at).asked_text())
        try:
            reply = client.complete(model, question, max_tokens=MAX_TOKENS)
        except Exception as error:  # this prompt's failure; the same command asks it again
            return Response(**common, status="our_error", error=redact(f"{type(error).__name__}: {error}")[:500])
        step = Step(
            kind="model_turn",
            latency_s=round(time.monotonic() - began, 3),
            cost_usd=reply.cost_usd,
            cost_source="reported" if reply.cost_usd is not None else None,
            model=model,
            tokens_in=reply.tokens_in,
            tokens_out=reply.tokens_out,
        )
        if not reply.text.strip():
            return Response(
                **common, status="our_error", error_kind="empty", error=f"{model} returned no text", steps=[step]
            )
        return Response(**common, status="ok", text=reply.text, steps=[step])

    return call_all(
        prompts,
        one,
        cost=lambda response: response.steps[0].cost_usd if response.steps else None,
        done=lambda response: append_jsonl(folder.responses, response),
        workers=workers,
        meter=meter,
    )


class Rate(Record):
    """Answered well out of judged, with the Wilson 95% interval."""

    n: int
    right: int
    rate: float
    low: float
    high: float


class ClosedBookReport(Record):
    check: Literal["closed-book"] = "closed-book"
    model: str
    good: float
    overall: Rate
    by_source: dict[str, Rate]
    by_tool: dict[str, Rate]
    memorised: list[str]  # prompt ids answered well with no web: candidates to leave out or report apart


def _rate(right: int, n: int) -> Rate:
    interval = wilson(right, n)
    return Rate(n=n, right=right, rate=interval.mean, low=interval.low, high=interval.high)


def closed_book_report(
    prompts: Sequence[Prompt], qualities: Mapping[str, float], *, model: str = "", good: float = GOOD
) -> ClosedBookReport:
    """Over the prompts with a judged answer: the share answered well, overall, per source and per tool."""
    judged = [prompt for prompt in prompts if prompt.id in qualities]
    if not judged:
        raise ValueError("no prompt has a judged closed-book answer yet")
    well = {prompt.id for prompt in judged if qualities[prompt.id] >= good}
    groups: dict[str, dict[str, list[str]]] = {"source": defaultdict(list), "tool": defaultdict(list)}
    for prompt in judged:
        groups["source"][source_of(prompt)].append(prompt.id)
        groups["tool"][prompt.vertical].append(prompt.id)

    def rates(by: Mapping[str, list[str]]) -> dict[str, Rate]:
        return {name: _rate(len(well & set(ids)), len(ids)) for name, ids in sorted(by.items())}

    return ClosedBookReport(
        model=model,
        good=good,
        overall=_rate(len(well), len(judged)),
        by_source=rates(groups["source"]),
        by_tool=rates(groups["tool"]),
        memorised=sorted(well),
    )


def _row(name: str, rate: Rate) -> str:
    return f"| {name} | {rate.n} | {rate.right} | {rate.rate:.0%} | {rate.low:.0%} to {rate.high:.0%} |"


def render(report: ClosedBookReport, scorer_version: str) -> str:
    return "\n".join(
        [
            "# Judge check: closed-book",
            "",
            f"{report.model} answered each prompt from memory, with no web access; {scorer_version} judged the "
            f"answers. Answered well is quality {report.good} or more: such a prompt tests what a model remembers, "
            "not what a web tool finds.",
            "",
            "| Source | Judged | Answered well | Rate | 95% interval |",
            "|---|---|---|---|---|",
            _row("all", report.overall),
            *(_row(name, rate) for name, rate in report.by_source.items()),
            "",
            "| Tool | Judged | Answered well | Rate | 95% interval |",
            "|---|---|---|---|---|",
            *(_row(name, rate) for name, rate in report.by_tool.items()),
            "",
            f"{len(report.memorised)} prompts answered well are listed in closed-book.json (`memorised`).",
            "",
        ]
    )
