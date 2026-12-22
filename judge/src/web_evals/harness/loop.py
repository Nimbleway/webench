"""A scoring run (``score``): each answer of a JSONL file through the judge, in input order, priced, capped, and saved
to a ``Sink``: a stream or a run directory (``store.RunDir``). ``cli`` parses the arguments and prints."""

from __future__ import annotations

import contextvars
import threading
import time
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Protocol, TextIO

from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.errors import JudgeNotConfigured, describe
from web_evals.harness.costs import Prices, answer_cost, scoring_cost, web_calls_by_tool
from web_evals.harness.records import AnswerRecord, Cost, Item, ScoreRecord
from web_evals.harness.summary import Summary, summarize
from web_evals.judge import Judge
from web_evals.observe import emit, events_to, step, tracing
from web_evals.types import Evidence, EvidenceTools, Judgement


@dataclass(frozen=True)
class Run:
    """How the scoring loop runs, beyond the judge."""

    pinned: str | None = None  # the evidence provider for every answer; None: the version's pick
    concurrency: int = 4
    prices: Prices = field(default_factory=Prices)
    max_cost_usd: float | None = None
    # Saved evidence by its key (``replay.saved_evidence``): an answer whose key is here is scored with it, not gathered
    # again. ``evidence_from`` names where it was saved, for the records.
    saved_evidence: Mapping[str, Evidence] = field(default_factory=dict)
    evidence_from: str | None = None
    repeats: int = 1  # judge calls per answer on the same evidence; the record's ``judgement`` is the first
    trace: bool = False  # keep every model and tool call of each answer (``Sink.save_trace``)
    progress: TextIO | None = None  # a line per finished answer
    total: int | None = None  # the input's answers, for the progress line


class Spend:
    """What a run has spent, to stop starting answers at ``max_cost_usd``. Checked before each answer starts:
    answers already running finish, so a run can end a little above the cap."""

    def __init__(self, cap: float | None) -> None:
        self.cap = cap
        self.spent = 0.0
        self.finished = 0
        self.unpriced = 0  # answers whose cost is unknown: ``spent`` leaves them out
        self.stopped = 0  # answers the cap kept from starting

    def add(self, result: ScoreRecord) -> None:
        if result.cost and result.cost.total_usd is not None:
            self.spent += result.cost.total_usd
            self.finished += 1
        elif result.cost is not None:
            self.unpriced += 1

    def allows(self, running: int) -> bool:
        if self.cap is None:
            return True
        per_answer = self.spent / self.finished if self.finished else 0.0
        return self.spent + running * per_answer < self.cap


def score_one(judge: Judge, item: Item, run: Run) -> ScoreRecord:
    """One answer's record. Any failure but a setup every answer would meet is this answer's error.

    Raises:
        JudgeNotConfigured: a key is missing or refused.
    """
    number, record = item
    base: dict[str, Any] = {"line": number, "judge_version": judge.version}
    if isinstance(record, str):
        return ScoreRecord(id=None, error=record, failure="invalid_line", seconds=0.0, **base)
    with events_to(line=number, id=record.id):
        emit("answer_start")
        return _score_answer(judge, record, run, base)


def _score_answer(judge: Judge, record: AnswerRecord, run: Run, base: dict[str, Any]) -> ScoreRecord:
    started = time.monotonic()
    evidence: Evidence | None = None
    reused = False
    try:
        evidence = run.saved_evidence.get(judge.evidence_key(record)) if run.saved_evidence else None
        if evidence is not None:
            reused = True
            base = {**base, "evidence_reused_from": run.evidence_from}
        else:
            # Tools per answer, like the default path: their HTTP sessions are not shared across threads.
            tools: EvidenceTools | None = WebRouterEvidence(run.pinned) if run.pinned else None
            evidence = judge.gather_evidence(record, tools)
        judgements = _judgements(judge, record, evidence, run.repeats)
    except JudgeNotConfigured:
        raise  # every answer would fail the same way: stop the run
    except Exception as exc:  # noqa: BLE001 — anything else is this answer's failure, not the run's
        # Evidence gathered before the failure is kept, with what it cost: a failed answer still spent it.
        return ScoreRecord(
            id=record.id,
            **base,
            evidence=evidence,
            cost=None if evidence is None else _cost(evidence, evidence, run.prices, reused=reused),
            seconds=round(time.monotonic() - started, 1),
            error=f"failed: {type(exc).__name__}: {describe(exc)}",
            failure="failed",
        )
    judgement, *repeats = judgements
    usage = [*judgement.usage, *(u for j in repeats for u in j.usage if u.role == "judge")]
    return ScoreRecord(
        id=record.id,
        **base,
        evidence=evidence,
        judgement=judgement,
        repeats=repeats,
        cost=_cost(evidence, judgement.model_copy(update={"usage": usage}), run.prices, reused=reused),
        seconds=round(time.monotonic() - started, 1),
    )


def _judgements(judge: Judge, record: AnswerRecord, evidence: Evidence, repeats: int) -> list[Judgement]:
    """The judge's scoring of ``evidence``, ``repeats`` times; each repeat past the first is its own step."""
    if repeats <= 1:
        return [judge.score(record, evidence)]
    judgements = []
    for n in range(1, repeats + 1):
        with step(f"repeat {n}"):
            judgements.append(judge.score(record, evidence))
    return judgements


def _cost(evidence: Evidence, spent: Evidence | Judgement, prices: Prices, *, reused: bool) -> Cost:
    """The cost of ``spent``'s usage (a judgement's includes its evidence's) and the evidence's web calls; for
    ``reused`` evidence, the scoring alone, so a summary never counts a fact-check twice."""
    if reused:
        return scoring_cost(spent.usage, evidence.evidence_provider, prices)
    return answer_cost(spent.usage, web_calls_by_tool(evidence.tool_calls), evidence.evidence_provider, prices)


def score_answers(
    judge: Judge,
    items: Iterable[Item],
    run: Run,
    spend: Spend,
    save_trace: Callable[[int, list[dict[str, Any]]], None] | None = None,
) -> Iterator[ScoreRecord]:
    """Each answer's record in input order, ``run.concurrency`` at a time, with at most two per worker read ahead.
    Stops starting answers once ``spend`` says the cap is reached (``spend.stopped`` counts the rest). With
    ``run.trace``, each answer's trace goes to ``save_trace`` (its input line and entries) as it finishes.

    Raises:
        JudgeNotConfigured: a key is missing or refused; no further answer starts, and those that finished are
            yielded first.
    """
    workers = max(1, run.concurrency)
    pending: deque[Future[ScoreRecord]] = deque()
    fatal = threading.Event()

    def done(result: ScoreRecord) -> ScoreRecord:
        spend.add(result)
        return result

    queue = iter(items)
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="web-evals") as pool:
        try:
            for item in queue:
                if not spend.allows(len(pending)):
                    spend.stopped = 1 + sum(1 for _ in queue)
                    break
                # A copy of this context per answer, so usage meters see its calls.
                pending.append(
                    pool.submit(
                        contextvars.copy_context().run, _score_unless_stopped, judge, item, run, fatal, save_trace
                    )
                )
                if len(pending) >= 2 * workers:
                    yield done(pending.popleft().result())
            while pending:
                yield done(pending.popleft().result())
        except GeneratorExit:  # the caller stopped reading: nothing more to hand it
            pool.shutdown(cancel_futures=True)
            raise
        except BaseException:
            pool.shutdown(cancel_futures=True)  # a fatal error starts no further answer; running ones finish
            # Answers that finished were paid for: hand them over, so a resume doesn't buy them again.
            yield from map(done, _finished(pending))
            raise


def _score_unless_stopped(
    judge: Judge,
    item: Item,
    run: Run,
    fatal: threading.Event,
    save_trace: Callable[[int, list[dict[str, Any]]], None] | None,
) -> ScoreRecord:
    """``item``'s record, its trace saved with ``run.trace``; sets ``fatal`` on a setup error, and starts nothing once
    it is set."""
    # Set by the worker that met the fatal error before it takes another answer, so an answer read ahead never
    # starts after it, whenever the caller gets to the error.
    if fatal.is_set():
        raise JudgeNotConfigured("not started: an earlier answer's setup error stopped the run")
    try:
        if not (run.trace and save_trace):
            return score_one(judge, item, run)
        with tracing() as trace:
            try:
                return score_one(judge, item, run)
            finally:
                save_trace(item[0], trace.entries)
    except JudgeNotConfigured:
        fatal.set()
        raise


def _finished(futures: Iterable[Future[ScoreRecord]]) -> Iterator[ScoreRecord]:
    """The records of ``futures`` that finished with one (not cancelled, not failed), in order."""
    return (f.result() for f in futures if not f.cancelled() and f.exception() is None)


class Sink(Protocol):
    """Where a run's records go: a stream (``StreamSink``) or a run directory (``store.RunDir``)."""

    def scored(self, line: int) -> bool:
        """Whether input ``line`` already has a record that needs no re-run (a resumed run skips it)."""
        ...

    def save(self, record: ScoreRecord) -> None: ...

    def event(self, event: dict[str, Any]) -> None:
        """One line of the run's event log (a stream keeps none)."""
        ...

    def save_trace(self, line: int, entries: list[dict[str, Any]]) -> None:
        """Input ``line``'s trace (``--trace``; a stream keeps none)."""
        ...

    def finish(self) -> tuple[list[ScoreRecord], Summary]:
        """Every record of the run and their summary, with its outputs written; called when the run stops too."""
        ...


class StreamSink:
    """One JSON line per answer on ``out``, as each finishes in order."""

    def __init__(self, out: TextIO) -> None:
        self.out = out
        self.records: list[ScoreRecord] = []

    def scored(self, line: int) -> bool:
        return False

    def event(self, event: dict[str, Any]) -> None:
        return None

    def save_trace(self, line: int, entries: list[dict[str, Any]]) -> None:
        return None

    def save(self, record: ScoreRecord) -> None:
        self.records.append(record)
        self.out.write(record.model_dump_json() + "\n")
        self.out.flush()

    def finish(self) -> tuple[list[ScoreRecord], Summary]:
        return self.records, summarize(self.records)


@dataclass(frozen=True)
class RunResult:
    records: list[ScoreRecord]  # every record the sink holds, a resumed run's earlier ones included
    spend: Spend
    skipped: int  # answers the sink had already scored
    summary: Summary
    reused: int = 0  # answers this run scored with saved evidence (``Run.saved_evidence``)


def score(judge: Judge, items: Iterable[Item], run: Run, sink: Sink) -> RunResult:
    """Score ``items`` into ``sink``, skipping the answers it already scored.

    Raises:
        JudgeNotConfigured: a key is missing or refused; the sink's outputs are still written.
    """
    skipped = 0

    def todo() -> Iterator[Item]:
        nonlocal skipped
        for item in items:
            if sink.scored(item[0]):
                skipped += 1
            else:
                yield item

    spend = Spend(run.max_cost_usd)
    reused = 0
    progress = Progress(run.progress, run.total)
    with events_to(sink.event):
        emit("run_start", repeats=run.repeats, concurrency=run.concurrency, trace=run.trace)
        try:
            for record in score_answers(judge, todo(), run, spend, sink.save_trace):
                reused += record.evidence_reused_from is not None
                sink.save(record)
                emit("answer_end", line=record.line, id=record.id, **_outcome(record))
                progress.done(record, skipped, spend)
        finally:
            records, summary = sink.finish()
            # ``spent_usd`` is this invocation's, as the cap counts it (``unpriced`` answers left out); a resumed run's
            # earlier answers are in ``run_total_usd``, the summary's total: None when an answer couldn't be priced.
            emit(
                "run_end",
                answers=len(records),
                skipped=skipped,
                not_started=spend.stopped,
                spent_usd=spend.spent,
                unpriced=spend.unpriced,
                run_total_usd=summary.cost.total_usd,
            )
    return RunResult(records, spend, skipped, summary, reused)


def _outcome(record: ScoreRecord) -> dict[str, Any]:
    """What ``answer_end`` says of a finished answer."""
    judgement = record.judgement
    return {
        "overall": judgement.overall if judgement else None,
        "error": record.error,
        "dimension_errors": sorted(n for n, d in judgement.dimensions.items() if d.status == "error")
        if judgement
        else [],
        "cost_usd": record.cost.total_usd if record.cost else None,
        "seconds": record.seconds,
    }


def _spent(spend: Spend) -> str:
    """What the run has spent, as the progress line says it: never $0 for answers whose price is unknown."""
    if not spend.finished:
        return "cost unknown" if spend.unpriced else "$0.0000 spent"
    said = f"${spend.spent:,.4f} spent (${spend.spent / spend.finished:,.4f}/answer)"
    return said + (f", {spend.unpriced} answer(s) unpriced" if spend.unpriced else "")


class Progress:
    """A line on ``out`` per finished answer: how far the run is, that answer's overall, the running mean and what
    the run has spent."""

    def __init__(self, out: TextIO | None, total: int | None) -> None:
        self.out, self.total = out, total
        self.finished = 0
        self.overalls: list[float] = []

    def done(self, record: ScoreRecord, skipped: int, spend: Spend) -> None:
        if self.out is None:
            return
        self.finished += 1
        overall = record.judgement.overall if record.judgement else None
        if overall is not None:
            self.overalls.append(overall)
        where = f"{self.finished + skipped}/{self.total}" if self.total else str(self.finished)
        result = (
            f"overall {overall}"
            if overall is not None
            else "no overall" + (f" ({record.error})" if record.error else "")
        )
        mean = f"{sum(self.overalls) / len(self.overalls):.2f}" if self.overalls else "—"
        self.out.write(
            f"web-evals: [{where}] line {record.line}: {result} · {record.seconds} s · mean {mean} · {_spent(spend)}\n"
        )
        self.out.flush()
