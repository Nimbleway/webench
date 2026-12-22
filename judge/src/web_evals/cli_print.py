"""What ``web-evals`` prints: key checks, the dry run, a run's closing line and notes on stderr, and the ``report``
command. Never a key's value."""

from __future__ import annotations

import sys
from collections.abc import Iterable
from pathlib import Path
from typing import TextIO

from web_evals.errors import describe
from web_evals.harness import plan
from web_evals.harness.loop import RunResult
from web_evals.harness.store import read_run, write_outputs, write_report


def print_keys(keys: Iterable[plan.Status], out: TextIO) -> bool:
    """A line per model and evidence provider; whether every one is ok."""
    ok = True
    for key in keys:
        name = f"{key.name:<9}" if key.role == "evidence" else f"{key.name} "
        print(f"{key.role:<9} {name} [{key.key}]  {key.status}", file=out)
        ok = ok and key.ok
    return ok


def fail(message: object) -> int:
    note(str(message))
    return 2


def note(message: str) -> None:
    """A line on stderr about something read that the run goes on without."""
    print(f"web-evals: {message}", file=sys.stderr)


def finish(result: RunResult, *, run_dir: Path | None, reused_from: str | None) -> int:
    """What the run did on stderr (resumed and reused answers, then one summary line); 1 if any answer has no overall
    or the cap stopped the run."""
    if result.skipped:
        note(f"resumed: {result.skipped} answer(s) were already scored")
    if reused_from:
        note(
            f"--reuse-evidence: {result.reused} answer(s) scored with saved evidence; any other was checked fresh (no "
            "saved evidence for it, or its saved fact-check failed)"
        )
    summary, spend = result.summary, result.spend
    cost = summary.cost.total_usd
    spent = "cost unknown" if cost is None else f"${cost:,.4f}"
    note(
        f"{summary.answers} answer(s): {summary.scored} scored, {summary.failed} answer(s) "
        f"without an overall score; overall mean {summary.overall_mean} "
        f"(failed as 0: {summary.overall_mean_failed_as_zero}); "
        f"{spent}" + (f"; report: {run_dir / 'report.html'}" if run_dir else "")
    )
    if spend.stopped:
        note(
            f"stopped at --max-cost-usd {spend.cap}: {spend.stopped} answer(s) not started"
            + ("; --resume with a higher cap to finish" if run_dir else "")
        )
    return 1 if summary.failed or spend.stopped else 0


def print_dry_run(planned: plan.DryRun) -> int:
    """What the run would do, with no model or web call; 1 if an input line or a key is not ready."""
    print(
        f"input     {planned.answers} answer(s): {len(planned.invalid)} invalid, {planned.done} already scored, "
        f"{planned.todo} to run"
    )
    for number, reason in planned.invalid[:5]:
        print(f"          line {number}: {reason}")
    print(f"version   {planned.version}  sha256 {planned.version_sha256[:16]}")
    print_keys(planned.keys, sys.stdout)
    print(f"prices    {'all known' if not planned.unpriced else 'none for ' + ', '.join(planned.unpriced)}")
    if planned.evidence_from:
        print(
            f"reuse     {planned.reused} of {planned.todo} answer(s) scored with the evidence saved in "
            f"{planned.evidence_from}; {planned.todo - planned.reused} checked fresh"
        )
    guess = planned.estimate
    if guess:
        reused = f"; {guess.reused} with saved evidence at ${guess.per_rescore_usd:,.4f} each" if guess.reused else ""
        print(
            f"estimate  ${guess.total_usd:,.4f} for {planned.todo} answer(s) "
            f"(${guess.per_answer_usd:,.4f} each, from {guess.priced} scored{reused})"
        )
    else:
        print(
            "estimate  none yet: no priced answer has run. Run a few (--run-dir, --max-cost-usd), then --dry-run "
            "--resume estimates the rest from them."
        )
    return 0 if planned.ok else 1


def report(path: Path) -> int:
    """summary.json and report.html for a run directory (next to its answers) or a scores JSONL (next to it)."""
    try:
        records, manifest = read_run(path, on_cut_off=note)
    except (OSError, ValueError) as exc:
        return fail(f"can't read {path}: {describe(exc)}")
    if path.is_dir():
        if manifest is None:  # not a run directory: rewriting its scores.jsonl from no answers would empty it
            return fail(f"{path} is not a run directory: it has no manifest.json (to report a scores file, name it)")
        summary = write_outputs(path, records, manifest)
    else:
        summary = write_report(path.parent, records, prefix=f"{path.stem}.")
    print(summary.to_json())
    return 0
