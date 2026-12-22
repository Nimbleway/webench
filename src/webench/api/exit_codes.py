"""The exit-code rules, so the CLI only formats output."""

from collections.abc import Sequence

from webench.api.models import Check, CheckOutcome, ExitCode, JudgeOutcome, RunOutcome

_RUNS_WITHOUT: frozenset[str] = frozenset({"judge", "judge keys"})
"""The checks a run doesn't need: you can run, but not judge."""


def blocks_run(failed: Sequence[Check]) -> bool:
    """Whether failed checks stop ``run``. A missing judge or judge key doesn't: you can run, but not judge."""
    return any(not check.ok and check.name not in _RUNS_WITHOUT for check in failed)


def exit_code_for_run(outcome: RunOutcome) -> ExitCode:
    """0 when every vendor call is final; 1 when any is ``our_error`` or ``pending``, or never ran (a cancelled
    run leaves no record of the calls it didn't get to). ``vendor_error`` is final."""
    return 1 if outcome.counts.our_error or outcome.counts.pending or outcome.not_run else 0


def exit_code_for_judge(outcome: JudgeOutcome) -> ExitCode:
    """0 when every final ok response is scored; 1 otherwise."""
    return 1 if outcome.unscored else 0


def exit_code_for_dry_run(results: Sequence[Check]) -> ExitCode:
    """0 when every check is ok; 1 when any says NO."""
    return 0 if all(check.ok for check in results) else 1


def exit_code_for_check(outcome: CheckOutcome) -> ExitCode:
    """0 when a judge check has every ask or verdict it needs; 1 when it stopped early or some are missing."""
    return 1 if outcome.not_done or outcome.stopped else 0
