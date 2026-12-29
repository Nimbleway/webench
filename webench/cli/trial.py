"""``webench try <experiment.toml>``: a trial from its file, from what stands in the way of paying for it to what it
says."""

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from webench.api.trial import StartedTrial, TrialOutcome
from webench.cli.trial_report import (
    print_block,
    print_plan,
    print_refusals,
    print_start_notes,
    print_trial,
    print_unfinished,
)
from webench.errors import MissingKeys, ScorerNotConfigured
from webench.scoring.protocol import Scorer
from webench.trial.plan import TrialPlan
from webench.trial.reading import TrialReport


@dataclass(frozen=True)
class _Checked:
    """What the paid run needs, None where it can't be had, and all that stands in its way."""

    started: StartedTrial | None
    scorer: Scorer | None
    problems: list[str]


def _check(api: Any, root: Path, env: dict[str, str], plan: TrialPlan, scratch: Path) -> _Checked:
    """Starts every side for free and prints what is to be read about their tools, then looks for the other keys."""
    started, scorer, problems = None, None, []
    try:
        started = api.start_trial(root, plan, env, environment=api.UvEnvironment(root, env), into=scratch)
        print_start_notes(started.check)
        problems += started.check.problems
    except MissingKeys as missing:
        problems.append(f"no provider key for a side's server, so no side was started: {missing}")
    if names := api.missing_keys(api.model_keys(plan.sides[0].arm, None), env):
        problems.append(f"no key for the model: set {', '.join(names)}")
    if names := api.missing_judge_keys(env):
        problems.append(f"no key for the judge or for who it checks facts with: set {', '.join(names)}")
    else:
        try:
            scorer = api.judge_ready(env, policy=api.HARNESS_EVIDENCE)
        except ScorerNotConfigured as error:
            problems.append(f"the judge can't be asked: {error}")
    return _Checked(started, scorer, problems)


def _told(plan: TrialPlan, report: TrialReport) -> int:
    print_trial(report, plan.folder)
    return 0 if all(one.word == "KEEP" for one in report.verdicts) else 1


def try_trial(
    api: Any, root: Path, env: dict[str, str], path: Path, *, dry_run: bool, skip_provider_check: bool
) -> int:
    """The exit code: of a trial that was read 0 when every change is kept and 1 when one isn't, of a refused or
    unfinished one 2, and of a dry run 0 when nothing is refused and 1 when something is."""
    plan = api.plan_trial(root, path)
    if (before := api.read_before(plan)) is not None:
        print("this trial is over and was read, once: here is what it said")
        return _told(plan, before)
    estimate = api.price_trial(root, plan)
    print_plan(plan, estimate, skip_provider_check=skip_provider_check)
    redact = api.redactor(api.secret_values(env))  # why something didn't start or stopped is in a program's own words
    with tempfile.TemporaryDirectory() as scratch:  # the paid run starts the builds that were installed there
        checked = _check(api, root, env, plan, Path(scratch))
        refusals = [redact(refusal) for refusal in (*estimate.refusals, *checked.problems)]
        print_refusals(refusals)
        if dry_run:
            return 1 if refusals else 0
        if refusals:
            return 2
        outcome: TrialOutcome = api.run_trial(
            root,
            plan,
            estimate,
            checked.started,
            checked.scorer,
            env,
            environment=api.UvEnvironment(root, env),
            scratch=Path(scratch),
            progress=print_block,
            skip_provider_check=skip_provider_check,
        )
    if outcome.report is None:
        print_unfinished(outcome.asked, redact(str(outcome.asked.stopped)))
        return 2
    return _told(plan, outcome.report)
