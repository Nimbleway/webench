"""Scoring a run: every final ok response with no counted verdict, on worker threads.

Workers gather (or reuse) evidence and score; only this module's calling thread appends verdicts, so lines never
interleave and a worker abandoned after its timeout never writes.
"""

import functools
import queue
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from webench import rules
from webench.errors import NoNeutralEvidenceVendor, ScorerNotConfigured, ScoringStopped
from webench.models import Prompt, Record, Response, Verdict, VerdictStatus
from webench.scoring.protocol import EvidenceRecord, ScoreItem, Scorer
from webench.scoring.store import JudgePass, first_pass, fix_version_file, read_evidence, write_evidence
from webench.scoring.verdicts import total_cost
from webench.spend import SpendMeter
from webench.store import RunFolder, append_jsonl, read_jsonl
from webench.vendors.errors import described, fails_one_request_only, is_out_of_credit

GATHER_ATTEMPTS = 2  # per response per score_run
ERROR_CHARS = 500
# web-evals gathers evidence with several searches and fetches, then judges: minutes, not hours. Past half an hour the
# item is stuck (web-evals has no cancel), so its thread is abandoned and the item gets a timeout verdict.
ITEM_TIMEOUT_S = 1800.0
# Enough threads to keep the judge model and evidence vendors busy without tripping their rate limits.
DEFAULT_WORKERS = 8
# How long the scoring loop waits for a finished item before checking timeouts again: often enough to notice one
# promptly, rarely enough not to spin.
_POLL_S = 1.0
SAME_ERROR_STOP_AFTER = 3  # responses in a row failed by the same error: it's the account's or setup's, not theirs


def _clipped(text: str) -> str:
    """An error as verdicts and stop reasons keep it: its first ``ERROR_CHARS``."""
    return text[:ERROR_CHARS]


class ScoreSummary(Record):
    """What one ``score_run`` did: verdicts by status, timeouts, reused evidence, skips, why it stopped, its cost."""

    scored: int
    partial: int
    errors: int
    timeouts: int
    reused_evidence: int
    skipped: int
    stopped: str | None
    known_usd: float  # the sum of the known costs, also when another is unknown


@dataclass
class _Outcome:
    """One item's result, filled in as it goes, so a failure midway keeps what was already known."""

    verdict: Verdict | None = None
    reused: bool = False
    skipped: bool = False
    stop: str | None = None
    failed: str | None = None  # the error that failed this response, when it is its error verdict


@dataclass
class FailureStreak:
    """The responses in a row that failed as a whole with one error: ``read_as`` gives the text by which errors are
    compared, and ``error`` is the first one's own. The ``score_run`` calls of a comparison of judge versions share one,
    in which a response that several versions fail at counts once."""

    read_as: Callable[[str], str] = str
    error: str | None = None
    response_ids: set[str] = field(default_factory=set)

    def add(self, response_id: str, error: str | None) -> None:
        """The next response; an ``error`` of None (it didn't fail as a whole) or another one starts again."""
        if error is None or self.error is None or self._compared(error) != self._compared(self.error):
            self.error, self.response_ids = error, set()
        if error is not None:
            self.response_ids.add(response_id)

    def _compared(self, error: str) -> str:
        return _clipped(self.read_as(error))


@dataclass
class _Tally:
    """What scoring has written so far: verdicts go to ``verdict_file`` through here only, from the calling thread."""

    verdict_file: Path
    comparison: FailureStreak | None = None
    meter: SpendMeter = field(default_factory=lambda: SpendMeter(None))
    by_status: Counter[VerdictStatus] = field(default_factory=Counter)
    timeouts: int = 0
    reused: int = 0
    skipped: int = 0

    def __post_init__(self) -> None:
        self.failures = self.comparison or FailureStreak()

    def add(self, outcome: _Outcome) -> None:
        self.reused += outcome.reused and outcome.verdict is not None
        self.skipped += outcome.skipped
        if outcome.verdict is not None:
            append_jsonl(self.verdict_file, outcome.verdict)
            self.by_status[outcome.verdict.status] += 1
            self.failures.add(outcome.verdict.response_id, outcome.failed)

    def repeated_failure(self) -> str | None:
        """A stop reason once ``SAME_ERROR_STOP_AFTER`` responses in a row failed by the same error: an error that
        reads as one response's own (say, an HTTP 400) but fails every response is the account's or the setup's."""
        count = len(self.failures.response_ids)
        if count < SAME_ERROR_STOP_AFTER:
            return None
        return _clipped(f"{count} responses in a row failed with: {self.failures.error}")

    def time_out(self, item: ScoreItem, scorer_version: str) -> None:
        """An item abandoned after its timeout: an error verdict, counted as a timeout, at an unknown cost."""
        self.timeouts += 1
        verdict = _error_verdict(item, scorer_version, "timeout")
        append_jsonl(self.verdict_file, verdict)
        self.meter.add(None)
        if self.comparison is not None:
            self.failures.add(verdict.response_id, verdict.error)

    def summary(self, stopped: str | None) -> ScoreSummary:
        return ScoreSummary(
            scored=self.by_status["ok"],
            partial=self.by_status["partial"],
            errors=self.by_status["error"],
            timeouts=self.timeouts,
            reused_evidence=self.reused,
            skipped=self.skipped,
            stopped=stopped,
            known_usd=self.meter.spent_usd,
        )


def _error_verdict(item: ScoreItem, scorer_version: str, error: str) -> Verdict:
    response = item.response
    return Verdict(
        response_id=response.response_id,
        prompt_id=response.prompt_id,
        vendor_config_hash=response.vendor_config_hash,
        scorer_version=scorer_version,
        status="error",
        error=_clipped(error),
        scored_at=datetime.now(UTC),
    )


EvidenceVendorOf = Callable[[ScoreItem], str]
"""An answer → the vendor that fact-checks it, as ``Scorer.evidence_vendor``."""


class _EvidenceLocks:
    """One lock per (key, evidence vendor), so two responses with the same text gather their evidence once."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._locks: dict[tuple[str, str], threading.Lock] = {}

    def __call__(self, key: str, vendor: str) -> threading.Lock:
        with self._guard:
            return self._locks.setdefault((key, vendor), threading.Lock())


def _evidence(
    judge_pass: JudgePass,
    scorer: Scorer,
    item: ScoreItem,
    key: str,
    vendor: str,
    outcome: _Outcome,
    record_cost: Callable[[float | Fraction | None], None],
) -> list[EvidenceRecord]:
    """Stored ok evidence, else up to GATHER_ATTEMPTS fresh gathers, each stored: the last is the one to score, even
    when it failed. Empty, with ``outcome.stop`` set, when a gather says the account is out of credit."""
    stored = read_evidence(judge_pass, key, vendor)
    if stored is not None and stored.ok:
        outcome.reused = True
        return [stored]
    gathers: list[EvidenceRecord] = []
    for _ in range(GATHER_ATTEMPTS):
        evidence = scorer.gather_evidence(item, vendor)
        for cost in evidence.usage_costs if evidence.usage_costs is not None else (evidence.cost_usd,):
            record_cost(cost)
        write_evidence(judge_pass, evidence)
        if evidence.error and is_out_of_credit(evidence.error):
            outcome.stop = _clipped(evidence.error)
            return []
        gathers.append(evidence)
        if evidence.ok:
            break
    return gathers


def _gather_and_score(
    judge_pass: JudgePass,
    scorer: Scorer,
    item: ScoreItem,
    locks: _EvidenceLocks,
    outcome: _Outcome,
    record_cost: Callable[[float | Fraction | None], None],
    evidence_vendor_of: EvidenceVendorOf,
) -> None:
    key = scorer.evidence_key(item)
    try:
        vendor = evidence_vendor_of(item)
    except NoNeutralEvidenceVendor:
        outcome.skipped = True
        return
    with locks(key, vendor):
        gathers = _evidence(judge_pass, scorer, item, key, vendor, outcome, record_cost)
    if not gathers:
        return
    *failed, evidence = gathers
    outcome.verdict = scorer.score(item, evidence, reused=outcome.reused)
    if outcome.verdict.judge_usage_costs is None:
        # Scorers that only report an aggregate include the last fresh gather in their verdict.
        cost: float | Fraction | None = outcome.verdict.cost_usd
        if cost is not None and not outcome.reused and evidence.cost_usd is not None:
            cost = Fraction(str(cost)) - Fraction(str(evidence.cost_usd))
        record_cost(cost)
    else:
        for cost in outcome.verdict.judge_usage_costs:
            record_cost(cost)
    if failed:
        total = total_cost([outcome.verdict.cost_usd, *(gather.cost_usd for gather in failed)])
        outcome.verdict = outcome.verdict.model_copy(update={"cost_usd": total})
    if outcome.verdict.error and is_out_of_credit(outcome.verdict.error):
        outcome.stop = _clipped(outcome.verdict.error)


def _score_one(
    judge_pass: JudgePass,
    scorer: Scorer,
    item: ScoreItem,
    locks: _EvidenceLocks,
    record_cost: Callable[[float | Fraction | None], None],
    evidence_vendor_of: EvidenceVendorOf,
    comparing: bool,
) -> _Outcome:
    """Gather (or reuse) neutral evidence, then score. Never raises: a stop reason or an error verdict instead, and
    when ``comparing`` judge versions both, so that a refused answer uses up a try."""
    outcome = _Outcome()
    try:
        _gather_and_score(judge_pass, scorer, item, locks, outcome, record_cost, evidence_vendor_of)
    except Exception as error:  # one response's failure is its error verdict, unless it's the account's
        record_cost(None)
        if (stop := _stop_reason(error)) is not None:
            outcome.stop = stop
        else:
            outcome.failed = _clipped(described(error))
            outcome.verdict = _error_verdict(item, scorer.scorer_version, outcome.failed)
            if comparing:  # the text alone, as a scorer that returns the same failure gives it
                outcome.failed = str(error) or type(error).__name__
    if comparing:
        _complete_for_comparison(outcome, item, scorer.scorer_version)
    return outcome


def _complete_for_comparison(outcome: _Outcome, item: ScoreItem, scorer_version: str) -> None:
    """Give a stop that has no verdict its error verdict, and let a verdict without any score count as a failure."""
    if outcome.verdict is None:
        if outcome.stop is not None:
            outcome.verdict = _error_verdict(item, scorer_version, outcome.stop)
    elif outcome.failed is None and outcome.verdict.status == "error" and outcome.verdict.error:
        outcome.failed = outcome.verdict.error


def _stop_reason(exc: Exception) -> str | None:
    """Why ``exc`` stops the whole run: billing, or a scorer setup failure (a key missing or refused). None when it
    is this response's own failure, such as web-evals' "fatal" HTTP 400 for a prompt too long for the judge model."""
    if isinstance(exc, ScorerNotConfigured):
        text = str(exc) or type(exc).__name__
        return None if fails_one_request_only(text) else _clipped(text)
    text = described(exc)
    return _clipped(text) if is_out_of_credit(text) else None


AlsoUsedOf = Callable[[Response], tuple[str, ...]]
"""A response → every vendor it was written from, for an agent's answer (``scoring.used.vendors_used``)."""


def responses_to_score(
    folder: RunFolder,
    scorer_version: str,
    judge_pass: JudgePass,
    only: Collection[rules.Key] | None = None,
    response_ids: Collection[str] | None = None,
    again: bool = False,
) -> list[Response]:
    """The final ok responses (of the ``only`` keys and ``response_ids``, when given) with no counted verdict in
    ``judge_pass``'s verdict file; with ``again``, those with one too."""
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    counted = rules.counted_verdicts(read_jsonl(judge_pass.verdict_file, Verdict), finals, scorer_version)
    return [
        response
        for key, response in finals.items()
        if response.status == "ok"
        and (again or response.response_id not in counted)
        and (only is None or key in only)
        and (response_ids is None or response.response_id in response_ids)
    ]


def _plan(
    folder: RunFolder,
    scorer: Scorer,
    vendor_of: Callable[[str], str],
    judge_pass: JudgePass,
    also_used_of: AlsoUsedOf | None = None,
    only: Collection[rules.Key] | None = None,
    response_ids: Collection[str] | None = None,
    again: bool = False,
) -> tuple[list[ScoreItem], int]:
    """``responses_to_score`` as items to score, the fewest failed verdicts first, and how many lack a prompt."""
    prompts = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
    to_score = responses_to_score(folder, scorer.scorer_version, judge_pass, only, response_ids, again)
    items = [
        ScoreItem(
            prompt=prompts[response.prompt_id],
            response=response,
            vendor=vendor_of(response.vendor_config_hash),
            also_used=also_used_of(response) if also_used_of else (),
        )
        for response in to_score
        if response.prompt_id in prompts
    ]
    # Known limit: an answer that itself stops the judge (a 403 for it alone) leaves no verdict, so it stays among the
    # untried and can stop each new attempt before the failed ones get their turn.
    failures = Counter(
        verdict.response_id for verdict in read_jsonl(judge_pass.verdict_file, Verdict) if verdict.status != "ok"
    )
    return sorted(items, key=lambda item: failures[item.response.response_id]), len(to_score) - len(items)


class _Workers:
    """Daemon threads scoring items, at most ``size`` at once. A daemon thread, not a pool: one that times out is
    abandoned (web-evals has no cancel) and frees its slot, and its late result is dropped."""

    def __init__(self, size: int, timeout_s: float) -> None:
        self.size = size
        self.timeout_s = timeout_s
        self.finished: queue.Queue[tuple[int, _Outcome]] = queue.Queue()
        self.running: dict[int, float] = {}  # item index → monotonic start

    def has_room(self) -> bool:
        return len(self.running) < self.size

    def start(self, index: int, work: Callable[[], _Outcome]) -> None:
        self.running[index] = time.monotonic()
        thread = threading.Thread(target=lambda: self.finished.put((index, work())), daemon=True, name=f"score-{index}")
        thread.start()

    def next_finished(self) -> _Outcome | None:
        """The next finished item's outcome, waiting up to ``_POLL_S`` or until the oldest item's timeout; None when
        none finished in time, or the one that did had already timed out."""
        wait = max(0.0, min(self.running.values()) + self.timeout_s - time.monotonic())
        try:
            index, outcome = self.finished.get(timeout=min(wait, _POLL_S))
        except queue.Empty:
            return None
        return outcome if self.running.pop(index, None) is not None else None

    def timed_out(self) -> list[int]:
        """The indexes of the items past their timeout, which stop counting as running."""
        now = time.monotonic()
        expired = [index for index, started in self.running.items() if now - started >= self.timeout_s]
        for index in expired:
            del self.running[index]
        return expired


def score_run(
    folder: RunFolder,
    scorer: Scorer,
    *,
    vendor_of: Callable[[str], str],
    also_used_of: AlsoUsedOf | None = None,
    only: Collection[rules.Key] | None = None,
    workers: int = DEFAULT_WORKERS,
    item_timeout_s: float = ITEM_TIMEOUT_S,
    judge_pass: JudgePass | None = None,
    response_ids: Collection[str] | None = None,
    max_usd: float | None = None,
    meter: SpendMeter | None = None,
    evidence_vendor_of: EvidenceVendorOf | None = None,
    comparison: FailureStreak | None = None,
) -> ScoreSummary:
    """``vendor_of`` maps a vendor_config_hash to its vendor (from the run manifest). For agents' answers it gives an
    empty name and ``also_used_of`` names the vendors each answer was written from: none of them fact-checks it.
    ``only`` limits scoring to those (prompt id, config hash) keys: a folder may hold answers a run didn't make.
    ``judge_pass`` is where verdicts and evidence go (the run's first pass if unset); ``response_ids`` limits scoring
    to those responses (a repeat pass's sample). ``max_usd`` stops starting items once that much known judge spend
    is reached, as ``ScoringStopped``. ``meter`` is a cap shared with other calls, instead of ``max_usd``: the summary's
    cost is then all it has counted. ``evidence_vendor_of`` picks each answer's evidence vendor instead of ``scorer``.

    ``comparison`` says that this call is part of a comparison of judge versions, and is shared by all its calls.
    Answers that have a counted verdict are then scored too: the new one, once it succeeds, counts instead. An answer
    whose refusal stops the run gets its error verdict. And the same error in a row stops the run over all those calls,
    also when the scorer returned it as a verdict without any score or the answer timed out.

    The answers with the fewest failures on record come first, those no attempt has tried before all, each in the
    run's order: three old refusals in a row would otherwise stop every attempt before the others.

    A failed ``check()`` returns ``stopped=<reason>`` with nothing scored. A billing or auth failure mid-run raises
    ScoringStopped, whose ``summary.stopped`` names the reason; finished verdicts are kept. So does the same
    error failing ``SAME_ERROR_STOP_AFTER`` responses in a row, as a safety stop for an account-wide error that
    reads as one response's own. JudgeVersionChanged when another file of this judge version has judged here before.
    """
    judge_pass = judge_pass or first_pass(folder, scorer.scorer_version)
    comparing = comparison is not None
    items, missing = _plan(folder, scorer, vendor_of, judge_pass, also_used_of, only, response_ids, comparing)
    tally = _Tally(judge_pass.verdict_file, comparison, meter=meter or SpendMeter(max_usd), skipped=missing)
    try:
        scorer.check()
    except ScorerNotConfigured as error:
        return tally.summary(str(error) or type(error).__name__)

    fix_version_file(folder, scorer)
    tally.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    locks = _EvidenceLocks()
    usage_costs: queue.SimpleQueue[float | Fraction | None] = queue.SimpleQueue()
    score_one = functools.partial(
        _score_one,
        judge_pass,
        scorer,
        locks=locks,
        record_cost=usage_costs.put,
        evidence_vendor_of=evidence_vendor_of or scorer.evidence_vendor,
        comparing=comparing,
    )
    pool = _Workers(workers, item_timeout_s)
    todo = list(reversed(list(enumerate(items))))  # popped from the end: in plan order
    stopped: str | None = None
    cap_stop: str | None = None
    while True:
        # Gathers can finish before a verdict, even on a worker whose score later times out.
        while not usage_costs.empty():
            tally.meter.add(usage_costs.get_nowait())
        cap_stop = tally.meter.reached() if todo else None
        if not stopped and not cap_stop and todo and pool.has_room():
            index, item = todo.pop()
            pool.start(index, functools.partial(score_one, item=item))
            continue
        if not pool.running:
            break
        if (outcome := pool.next_finished()) is not None:
            tally.add(outcome)
            stopped = stopped or outcome.stop
        for index in pool.timed_out():
            tally.time_out(items[index], scorer.scorer_version)
        stopped = stopped or tally.repeated_failure()

    stopped = stopped or cap_stop
    summary = tally.summary(stopped)
    if stopped is not None:
        raise ScoringStopped(stopped, summary)
    return summary
