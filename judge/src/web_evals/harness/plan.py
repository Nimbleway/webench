"""Before a run: which keys it needs and whether they work (``check``, one live call each), whether they are set
(``require_keys``), and what a run would do without making any call (``plan``, a ``DryRun``). Key names and
outcomes only, never key values."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.errors import EvidenceAuthError, JudgeNotConfigured, describe
from web_evals.harness.costs import Estimate, estimate
from web_evals.harness.loop import Run
from web_evals.harness.records import Item, ScoreRecord
from web_evals.harness.store import RunDir, is_done
from web_evals.judge import Judge


def evidence_providers(judge: Judge, pinned: str | None) -> list[str]:
    """The providers a run searches with: the pinned one, else every one the judge's version may pick."""
    return [pinned] if pinned else list(judge.evidence_providers)


@dataclass(frozen=True)
class Status:
    """One model or evidence provider a run needs, and whether its key is there (or works)."""

    role: str  # "judge", "verifier" or "evidence"
    name: str  # the model ref or the provider
    key: str  # the key's name, never its value
    status: str
    ok: bool


def check(judge: Judge, pinned: str | None) -> Iterator[Status]:
    """One live call per model and evidence provider the run needs."""
    for role, model in sorted(judge.models.items()):
        try:
            judge.probe(role)
            yield Status(role, model, judge.key_label(role), "ok", ok=True)
        except Exception as exc:  # noqa: BLE001 — reported, not raised
            yield Status(role, model, judge.key_label(role), f"failed: {describe(exc)}", ok=False)
    for provider in evidence_providers(judge, pinned):
        key = WebRouterEvidence.key_env(provider)
        try:
            WebRouterEvidence(provider).search("web evals check", max_results=1)
            yield Status("evidence", provider, key, "ok", ok=True)
        except EvidenceAuthError as exc:
            yield Status("evidence", provider, key, f"missing or rejected: {describe(exc)}", ok=False)
        except Exception as exc:  # noqa: BLE001
            yield Status("evidence", provider, key, f"failed: {describe(exc)}", ok=False)


def _configured(judge: Judge, providers: list[str]) -> Iterator[Status]:
    """Whether each key the run needs is set, with no call."""
    for role, model in sorted(judge.models.items()):
        try:
            judge.check(role)
            yield Status(role, model, judge.key_label(role), "configured", ok=True)
        except JudgeNotConfigured as exc:
            yield Status(role, model, judge.key_label(role), f"not configured: {describe(exc)}", ok=False)
    for provider in providers:
        key = WebRouterEvidence.key_env(provider)
        try:
            WebRouterEvidence(provider)
            yield Status("evidence", provider, key, "configured", ok=True)
        except EvidenceAuthError as exc:
            yield Status("evidence", provider, key, f"missing: {describe(exc)}", ok=False)


def needs_fresh_evidence(judge: Judge, items: list[Item], run: Run, run_dir: RunDir | None) -> bool:
    """Whether any answer to run is fact-checked fresh: valid, not already scored in ``run_dir``, and with no saved
    evidence in ``run`` (``--reuse-evidence``). Only then does the run need an evidence provider's key."""
    for number, record in items:
        if isinstance(record, str):
            continue
        saved = run_dir.saved(number) if run_dir else None
        if saved is not None and is_done(saved):
            continue
        if judge.evidence_key(record) not in run.saved_evidence:
            return True
    return False


def evidence_needed(
    judge: Judge, items: Iterable[Item], run: Run, run_dir: RunDir | None, providers: list[str]
) -> tuple[Iterable[Item], list[str]]:
    """The run's answers and the evidence providers whose keys it needs: ``providers``, or none when it reuses
    evidence for every answer to run. With saved evidence the input is read in full first, to know that; without,
    the answers stay a stream."""
    if not run.saved_evidence:
        return items, providers
    listed = list(items)
    return listed, (providers if needs_fresh_evidence(judge, listed, run, run_dir) else [])


def require_keys(judge: Judge, providers: list[str]) -> None:
    """Fail before any answer starts when a key the run needs is missing. ``providers`` is empty when no answer is
    fact-checked fresh (``needs_fresh_evidence``): such a run needs no evidence key.

    Raises:
        JudgeNotConfigured: a model's key is missing.
        EvidenceAuthError: an evidence provider's key is missing.
    """
    judge.check()
    for provider in providers:
        WebRouterEvidence(provider)


@dataclass(frozen=True)
class DryRun:
    """What a run would do: its input, keys and prices, and a cost estimate from answers a run directory already
    scored."""

    answers: int
    invalid: list[tuple[int, str]]  # each invalid line's number, and why
    done: int  # answers the run directory already scored
    todo: int
    version: str
    version_sha256: str
    keys: list[Status]
    unpriced: list[str]
    estimate: Estimate | None
    reused: int = 0  # answers to run that saved evidence scores (``Run.saved_evidence``): no fact-check, no web call
    evidence_from: str | None = None  # where that evidence was saved

    @property
    def ok(self) -> bool:
        return not self.invalid and all(key.ok for key in self.keys)


def plan(
    judge: Judge,
    items: list[Item],
    *,
    providers: list[str],
    run_dir: RunDir | None,
    unpriced: list[str],
    run: Run,
) -> DryRun:
    """The run of ``items``, with no model or web call; ``run``'s saved evidence and prices count what it reuses."""
    invalid = [(n, r) for n, r in items if isinstance(r, str)]
    saved = [run_dir.saved(n) for n, _ in items] if run_dir else []
    done: list[ScoreRecord] = [r for r in saved if r is not None and is_done(r)]
    done_lines = {r.line for r in done}
    todo = len(items) - len(invalid) - len(done)
    reused = sum(
        1
        for n, r in items
        if not isinstance(r, str) and n not in done_lines and judge.evidence_key(r) in run.saved_evidence
    )
    # Evidence keys are listed (and must be set) only when some answer is fact-checked fresh.
    needed = providers if needs_fresh_evidence(judge, items, run, run_dir) else []
    return DryRun(
        answers=len(items),
        invalid=invalid,
        done=len(done),
        todo=todo,
        version=judge.version,
        version_sha256=judge.version_sha256,
        keys=list(_configured(judge, needed)),
        unpriced=unpriced,
        estimate=estimate(done, todo, reused=reused, prices=run.prices, repeats=run.repeats),
        reused=reused,
        evidence_from=run.evidence_from,
    )
