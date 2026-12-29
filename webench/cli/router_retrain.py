"""``webench router retrain providers``: its options, and what it prints."""

from pathlib import Path

from pydantic import BaseModel, Field
from pydantic_settings import CliSubCommand

from webench.api.router_retrain import CANDIDATE_FOLDER, RetrainOutcome, RetrainPlan, RetrainResult
from webench.cli.provider_report import FLATTERED, rival_lines, whole_line_lines


class RetrainProviders(BaseModel):
    """Ask today's provider and a few rivals the same questions, judge the answers, and say `candidate`, `keep today's`
    or `not shown` by a rule written before; a candidate is today's method table naming the rival first. The same
    command again resumes. Exit 0 for each of the three results, 1 when something is still to ask or judge, 2 for a
    refusal."""

    settings: Path = Field(
        description="The settings, committed before the run (AGENTS.md, 'Retraining the provider choice')."
    )
    out: Path = Field(description="The run's folder: the answers, the scores, the result and a candidate.")
    max_usd: float = Field(gt=0, allow_inf_nan=False, description="For answers and judging, over every attempt.")
    workers: int = Field(default=16, gt=0)
    leave_out_unscored: bool = Field(
        default=False, description="Go on without the scores the judge can't give: their questions count as incomplete."
    )
    first_look_only: bool = Field(
        default=False, description="Stop when the first look is done; the same command without it asks the rest."
    )
    dry_run: bool = Field(default=False, description="Print calls, cost, checks and how likely each result is.")


class RouterRetrain(BaseModel):
    """Retrain one part of WebRouter's data-driven router, from questions to a candidate."""

    providers: CliSubCommand[RetrainProviders] = Field(description=RetrainProviders.__doc__)


def _step(questions: int, answers: int, usd: float | None) -> str:
    cost = "cost unknown" if usd is None else f"${usd:.2f}"
    return f"{questions} questions, {answers} answers to ask, {cost}"


def _print_spent(words: str, usd: float, unknown_costs: int) -> None:
    print(f"{words}: ${usd:.2f}")
    if unknown_costs:
        print(f"calls of unknown cost, which aren't in it: {unknown_costs}")


def print_retrain_plan(plan: RetrainPlan) -> None:
    """All of the dry run but its checks."""
    print(f"today's choice: {plan.today}")
    for rival in plan.rivals:
        print(f"rival: {rival}")
    for rival in plan.dropped:
        print(f"dropped: {rival}")
    for rival, why in plan.left_out.items():
        print(f"left out: {rival}, {why}")
    print(f"first look: {_step(plan.first_look_questions, plan.calls_first_look, plan.first_look_usd)}")
    print(f"at most, if no rival drops out: {_step(plan.questions, plan.calls_at_most, plan.at_most_usd)}")
    _print_spent("spent in this folder", plan.spent_usd, plan.unknown_costs)
    print(f"--max-usd: ${plan.max_usd:.2f}")
    for one in plan.differences:
        print(f"{one.vendor_config}: a user's call sends another {', '.join(one.fields)}: {one.effect}")
    if plan.odds:
        print("how likely each result is:")
    for case in plan.odds:
        print(
            f"  if {case.really}: candidate {case.candidate:.1%}, keep today's {case.keep_todays:.1%}, "
            f"not shown {case.not_shown:.1%}"
        )


def _print_result(result: RetrainResult) -> None:
    print(f"{result.result}: {result.why}")
    for one in result.rivals:
        print("\n".join(rival_lines(one)))
    if result.line is not None:
        print("\n".join(whole_line_lines(result.line)))
    if result.line_from_today is not None:
        print("today's table as it is against the new one, with the costs and times measured now (it never decides):")
        print("\n".join(whole_line_lines(result.line_from_today)))
    if result.result == "candidate":
        print(FLATTERED)
    if result.unscored:
        print(f"answers left out without a score: {result.unscored}")
    for name, new in result.numbers.items():
        print(f"{name}: ${new.cost:.5f} and {new.latency:.2f} s a call, measured {new.first_day} to {new.last_day}")
    print(f"against today's choice, {result.today}; judged by {result.scorer_version}; ranges are 95% intervals")


def print_retrain_outcome(outcome: RetrainOutcome) -> None:
    if outcome.result is None:
        print(f"stopped: {outcome.stopped}")
        for rival in outcome.dropped:
            print(f"dropped: {rival}")
        if outcome.missing_answers or outcome.missing_scores:
            print(f"answers missing: {outcome.missing_answers}, scores missing: {outcome.missing_scores}")
            print("the same command goes on from here; --max-usd and --workers may change")
    else:
        _print_result(outcome.result)
    _print_spent("spent", outcome.spent_usd, outcome.unknown_costs)
    if outcome.result is not None and outcome.result.first is not None:
        print(f"the table that names {outcome.result.first} first: {outcome.out / CANDIDATE_FOLDER}")
