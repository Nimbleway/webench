"""What a trial will cost and what it can show, from saved answers, before anything is paid."""

from collections.abc import Iterable
from pathlib import Path
from statistics import fmean

from webench.change.verdict import lacks
from webench.explain.models import ExplainAnswer
from webench.explain.pairs import total_cost
from webench.explain.run_folders import load_runs
from webench.models import Record
from webench.release import RELEASE_FILE, read_validation_release
from webench.scoring.web_evals import web_evals_scorer
from webench.stats import TOLERANCE
from webench.trial.chances import Chances, chances
from webench.trial.experiment import Experiment
from webench.trial.plan import TRIAL_FILE, TrialPlan


class TrialEstimate(Record):
    answers: int
    per_answer_usd: dict[str, float]  # by config hash
    judge_usd: float  # judging one answer: tokens and web calls
    judge_web_usd: float  # of it, the judge's own web calls
    judge_version: str  # the scorer version that ``judge_usd`` is the price of
    answers_usd: float
    judging_usd: float
    chances: Chances
    refusals: list[str]  # why the trial isn't worth starting. Empty once it has begun

    @property
    def total_usd(self) -> float:
        return self.answers_usd + self.judging_usd


def _known_costs(answers: Iterable[ExplainAnswer]) -> dict[str, list[float]]:
    """By who answered, what each answer of known cost cost."""
    found: dict[str, list[float]] = {}
    for answer in answers:
        usd = total_cost(answer)
        if usd is not None and not lacks(answer, "total_cost_usd", total_cost):
            found.setdefault(answer.setup, []).append(usd)
    return found


def _refusals(experiment: Experiment, expected: Chances, total_usd: float) -> list[str]:
    found = []
    keeps = {change.name: expected.keep_at_best(change.name) for change in experiment.changes}
    if max(keeps.values()) < experiment.min_keep_chance:
        said = ", ".join(f"{name} {keep:.1%}" for name, keep in keeps.items())
        found.append(
            f"don't run: even at its best possible gain, no change would be kept in at least "
            f"{experiment.min_keep_chance:.1%} of such trials ({said}). Ask more questions, or try a change that could "
            "win more"
        )
    if total_usd > experiment.max_usd + TOLERANCE:
        found.append(
            f"it would cost about ${total_usd:.2f}, more than max_usd, ${experiment.max_usd:.2f}: raise it, or ask less"
        )
    return found


def price_trial(root: Path, plan: TrialPlan) -> TrialEstimate:
    """NoVerdict when the earlier answers can't say how much two sides differ."""
    from webench.api.harness_run import HARNESS_EVIDENCE  # not at the top: webench.api imports this module

    experiment = plan.experiment
    earlier = load_runs([root / folder for folder in experiment.earlier])
    expected = chances(earlier, experiment, plan.rule, questions=len(plan.prompts))
    known = _known_costs(earlier.answers)
    every = [usd for of_setup in known.values() for usd in of_setup]
    per_answer_usd = {
        config_hash: fmean(known.get(f"{experiment.harness}/{config.model}", every))
        for planned in plan.sides
        for config_hash, config in planned.configs.items()
    }
    each = len(plan.prompts) * experiment.repeats
    answers = each * len(per_answer_usd)
    judge_usd = read_validation_release(root / RELEASE_FILE).judge_usd_per_answer + experiment.judge_web_usd
    answers_usd, judging_usd = each * sum(per_answer_usd.values()), answers * judge_usd
    has_begun = (plan.folder / TRIAL_FILE).exists()
    return TrialEstimate(
        answers=answers,
        per_answer_usd=per_answer_usd,
        judge_usd=judge_usd,
        judge_web_usd=experiment.judge_web_usd,
        judge_version=web_evals_scorer(policy=HARNESS_EVIDENCE).scorer_version,
        answers_usd=answers_usd,
        judging_usd=judging_usd,
        chances=expected,
        refusals=[] if has_begun else _refusals(experiment, expected, answers_usd + judging_usd),
    )
