"""Scoring a run: every final ok response with no counted verdict, on worker threads.

Workers gather (or reuse) evidence and score; only this module's calling thread appends verdicts, so lines never
interleave and a worker abandoned after its timeout never writes.
"""

import functools
import queue
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from fractions import Fraction
from pathlib import Path

from webench import rules
from webench.errors import NoNeutralEvidenceVendor, ScorerNotConfigured, ScoringStopped
from webench.models import Prompt, Record, Response, Verdict, VerdictStatus
from webench.scoring.protocol import EvidenceRecord, ScoreItem, Scorer
from webench.scoring.store import JudgePass, first_pass, read_evidence, write_evidence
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
_SAME_ERROR = "responses in a row failed with:"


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
    cost_usd: float | None


@dataclass(frozen=True)
class Charge:
    """What one call for an answer's fact-check or score cost; None when nobody knows."""

    response_id: str
    usd: float | Fraction | None


@dataclass
class _Outcome:
    """One item's result, filled in as it goes, so a failure midway keeps what was already known."""

    verdict: Verdict | None = None
    reused: bool = False
    skipped: bool = False
    stop: str | None = None
    failed: str | None = None  # the error that failed this response, when it is its error verdict


@dataclass
class _Tally:
    """What scoring has written so far: verdicts go to ``verdict_file`` through here only, from the calling thread."""

    verdict_file: Path
    meter: SpendMeter = field(default_factory=lambda: SpendMeter(None))
    by_status: Counter[VerdictStatus] = field(default_factory=Counter)
    timeouts: int = 0
    reused: int = 0
    skipped: int = 0
    last_failure: str | None = None
    failures_in_a_row: int = 0

    def add(self, outcome: _Outcome) -> None:
        self._count_failure(outcome)
        self.reused += outcome.reused and outcome.verdict is not None
        self.skipped += outcome.skipped
        if outcome.verdict is not None:
            append_jsonl(self.verdict_file, outcome.verdict)
            self.by_status[outcome.verdict.status] += 1

    def _count_failure(self, outcome: _Outcome) -> None:
        """Count the responses in a row failed by the same error; any other verdict resets the count."""
        if outcome.verdict is None:
            return
        same = outcome.failed is not None and outcome.failed == self.last_failure
        self.failures_in_a_row = self.failures_in_a_row + 1 if same else int(outcome.failed is not None)
        self.last_failure = outcome.failed

    def repeated_failure(self) -> str | None:
        """A stop reason once ``SAME_ERROR_STOP_AFTER`` responses in a row failed by the same error: an error that
        reads as one response's own (say, an HTTP 400) but fails every response is the account's or the setup's."""
        if self.failures_in_a_row < SAME_ERROR_STOP_AFTER or self.last_failure is None:
            return None
        return _clipped(f"{self.failures_in_a_row} {_SAME_ERROR} {self.last_failure}")

    def time_out(self, item: ScoreItem, scorer_version: str) -> None:
        """An item abandoned after its timeout: an error verdict, counted as a timeout, at an unknown cost."""
        self.timeouts += 1
        append_jsonl(self.verdict_file, _error_verdict(item, scorer_version, "timeout"))
        self.meter.add(None)

    def summary(self, stopped: str | None) -> ScoreSummary:
        return ScoreSummary(
            scored=self.by_status["ok"],
            partial=self.by_status["partial"],
            errors=self.by_status["error"],
            timeouts=self.timeouts,
            reused_evidence=self.reused,
            skipped=self.skipped,
            stopped=stopped,
            cost_usd=None if self.meter.unknown else self.meter.spent_usd,
        )


def is_same_error_stop(reason: str) -> bool:
    """Whether scoring stopped because the same error came several times in a row, and not for money or setup."""
    return re.match(rf"\d+ {_SAME_ERROR} ", reason) is not None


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
) -> None:
    key = scorer.evidence_key(item)
    try:
        vendor = scorer.evidence_vendor(item)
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
    judge_pass: JudgePass, scorer: Scorer, item: ScoreItem, locks: _EvidenceLocks, charges: list[Charge]
) -> _Outcome:
    """Gather (or reuse) neutral evidence, then score. Never raises: a stop reason or an error verdict instead."""

    def record_cost(usd: float | Fraction | None) -> None:
        charges.append(Charge(item.response.response_id, usd))

    outcome = _Outcome()
    try:
        _gather_and_score(judge_pass, scorer, item, locks, outcome, record_cost)
    except Exception as error:  # one response's failure is its error verdict, unless it's the account's
        record_cost(None)
        if (stop := _stop_reason(error)) is not None:
            outcome.stop = stop
        else:
            outcome.failed = _clipped(described(error))
            outcome.verdict = _error_verdict(item, scorer.scorer_version, outcome.failed)
    return outcome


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
) -> list[Response]:
    """The final ok responses (of the ``only`` keys and ``response_ids``, when given) with no counted verdict in
    ``judge_pass``'s verdict file."""
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    counted = rules.counted_verdicts(read_jsonl(judge_pass.verdict_file, Verdict), finals, scorer_version)
    return [
        response
        for key, response in finals.items()
        if response.status == "ok"
        and response.response_id not in counted
        and (only is None or key in only)
        and (response_ids is None or response.response_id in response_ids)
    ]


def failed_by_themselves(verdicts: Iterable[Verdict]) -> frozenset[str]:
    """The response ids with a failure of their own among ``verdicts``. Out of credit is none: it is the account's, and
    says nothing of the answer."""
    return frozenset(
        verdict.response_id
        for verdict in verdicts
        if verdict.status != "ok" and not is_out_of_credit(verdict.error or "")
    )


def _plan(
    folder: RunFolder,
    scorer: Scorer,
    vendor_of: Callable[[str], str],
    judge_pass: JudgePass,
    also_used_of: AlsoUsedOf | None = None,
    only: Collection[rules.Key] | None = None,
    response_ids: Collection[str] | None = None,
) -> tuple[list[ScoreItem], int]:
    """``responses_to_score`` as items to score, those that ``failed_by_themselves`` in an earlier attempt last, and how
    many lack a prompt."""
    prompts = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
    to_score = responses_to_score(folder, scorer.scorer_version, judge_pass, only, response_ids)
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
    failed = failed_by_themselves(read_jsonl(judge_pass.verdict_file, Verdict))
    return sorted(items, key=lambda item: item.response.response_id in failed), len(to_score) - len(items)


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
    charges: list[Charge] | None = None,
) -> ScoreSummary:
    """``vendor_of`` maps a vendor_config_hash to its vendor (from the run manifest). For agents' answers it gives an
    empty name and ``also_used_of`` names the vendors each answer was written from: none of them fact-checks it.
    ``only`` limits scoring to those (prompt id, config hash) keys: a folder may hold answers a run didn't make.
    ``judge_pass`` is where verdicts and evidence go (the run's first pass if unset); ``response_ids`` limits scoring
    to those responses (a repeat pass's sample). ``max_usd`` stops starting items once that much known judge spend
    is reached, as ``ScoringStopped``. A caller's own ``meter`` holds the cap instead, and tells it the known dollars
    also when the cost of another call isn't known, which the summary's cost can't. A caller's own empty ``charges``
    gets each cost as soon as it is reported, so they are known also when an interrupt ends this.

    The answers no attempt has tried come first and then those with a failure on record, each in the run's order: three
    old refusals in a row would otherwise stop every attempt before the new answers.

    A failed ``check()`` returns ``stopped=<reason>`` with nothing scored. A billing or auth failure mid-run raises
    ScoringStopped, whose ``summary.stopped`` names the reason; finished verdicts are kept. So does the same
    error failing ``SAME_ERROR_STOP_AFTER`` responses in a row, as a safety stop for an account-wide error that
    reads as one response's own. A billing or auth failure that a response still under way then meets is the reason
    instead.
    """
    judge_pass = judge_pass or first_pass(folder, scorer.scorer_version)
    items, missing = _plan(folder, scorer, vendor_of, judge_pass, also_used_of, only, response_ids)
    tally = _Tally(judge_pass.verdict_file, meter=meter or SpendMeter(max_usd), skipped=missing)
    try:
        scorer.check()
    except ScorerNotConfigured as error:
        return tally.summary(str(error) or type(error).__name__)

    tally.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    locks = _EvidenceLocks()
    charges, metered = [] if charges is None else charges, 0
    pool = _Workers(workers, item_timeout_s)
    todo = list(reversed(list(enumerate(items))))  # popped from the end: in plan order
    account_stop: str | None = None
    stopped: str | None = None
    cap_stop: str | None = None
    while True:
        # Gathers can finish before a verdict, even on a worker whose score later times out.
        while metered < len(charges):
            tally.meter.add(charges[metered].usd)
            metered += 1
        cap_stop = tally.meter.reached() if todo else None
        if not stopped and not cap_stop and todo and pool.has_room():
            index, item = todo.pop()
            pool.start(index, functools.partial(_score_one, judge_pass, scorer, item, locks, charges))
            continue
        if not pool.running:
            break
        if (outcome := pool.next_finished()) is not None:
            tally.add(outcome)
            account_stop = account_stop or outcome.stop
            stopped = account_stop or stopped or tally.repeated_failure()
        for index in pool.timed_out():
            tally.time_out(items[index], scorer.scorer_version)

    stopped = stopped or cap_stop
    summary = tally.summary(stopped)
    if stopped is not None:
        raise ScoringStopped(stopped, summary)
    return summary
