"""The gate: whether a validation stage's report lets the run go on.

A pure function of the report and the thresholds. Every stage is held to the mechanical checks: enough was answered
and judged, no agent config overspent on the web, every call that names its router names the release its side
does, and no answer was fact-checked by a vendor it was written from. A report with nothing to compare never
passes, and neither does one judged under ``--own-evidence``: that run is a smoke test of the pipeline, and its
verdicts aren't independent even where no answer happened to be checked by its own vendor.

Each stage also has a direction check, pooled over the models. The pilot fails a clear regression (a mean under
``pilot_min_diff``), so it stops the run before most of the money is spent. Half and full fail a regression the
data shows: a 95% interval of candidate minus base wholly below 0, by more than float noise. A ``max_quality_loss`` in
the release file replaces that rule: a loss shown to be smaller passes, with a note. Full also holds the candidate's
lift over the agent alone to ``min_lift``, when the release file sets one. It notes each limit the release file doesn't
set, ``min_lift`` and those below: it wasn't checked.

Past the pilot, every limit the release file sets is checked (``validation/limits.py``). Half fails on a limit shown to
be broken and notes one that isn't shown to be kept; full needs each one shown to be kept. Both note a model or kind of
question past a limit on too few questions to count.
"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Literal

from webench.metrics import UNKNOWN, AgentConfigResult
from webench.models import AgentConfig, Record
from webench.stats import TOLERANCE, PairedDiff
from webench.validation.limits import LimitResult, LimitVerdict, check_limits, described, measured, meets
from webench.validation.limits import decimal as decimal  # as itself, so that others can import it from here
from webench.validation.report import ValidationReport
from webench.validation.stages import FULL, PILOT, Stage
from webench.validation.thresholds import Thresholds

POINTS = 100  # a quality difference of 0.01 is one point
OPTIONAL_LIMITS: Mapping[str, str] = MappingProxyType(
    {
        "min_lift": "lift over alone",
        "max_quality_loss": "limit on quality loss",
        "max_cost_rise": "limit on cost rise",
        "max_time_rise": "limit on time rise",
    }
)
"""Each threshold the release file may leave out, and what full then doesn't check."""


def percent(share: float) -> str:
    """``share`` as a percentage, precise enough that a near miss never reads as its threshold."""
    return f"{share * 100:g}%"


class GateResult(Record):
    schema_version: Literal[1, 2] = 1
    """2 since the release limits (``verdict``, ``limits``); a gate.json without the field is a 1."""
    stage: Stage
    passed: bool
    failures: list[str]
    thresholds: Thresholds
    notes: list[str] = []  # what the gate didn't check or doesn't hold against the stage, and why
    # ``not_shown`` when nothing failed but a limit isn't shown to be kept; None in a gate from before the limits
    verdict: LimitVerdict | None = None
    limits: list[LimitResult] = []  # each limit the release file sets, past the pilot


def _config_failures(
    config: AgentConfig, result: AgentConfigResult, questions: int, thresholds: Thresholds
) -> list[str]:
    """What fails for one agent config. Every rate is over the stage's ``questions``, not over the ones that already
    have a response: a question never asked is one never answered."""
    if not result.n_asked + result.n_our_error:
        return [f"{config.name}: no question was asked of it"]
    failures = []
    if (answered := result.n_answered / questions) < thresholds.min_answered:
        failures.append(f"{config.name}: {percent(answered)} answered, under {percent(thresholds.min_answered)}")
    if (judged := (result.n_answered - result.n_unscored) / questions) < thresholds.min_judged:
        failures.append(
            f"{config.name}: {percent(judged)} of its questions judged, under {percent(thresholds.min_judged)}"
        )
    if config.arm != "webrouter":  # no web tool of ours: no web spend, no router to name
        return failures
    spend = result.web_spend_of_budget
    most = thresholds.max_web_spend_of_budget
    if spend is not None and spend > most and not meets(spend, most):
        failures.append(
            f"{config.name}: web spend is {measured(spend, 2, most)} of the budget, over {decimal(most, 2)}"
        )
    tool = config.web_tool()
    expected = f"{tool.router} {tool.release}"
    # A call that names no router can't show a release, so it is passed over; unless none names one.
    named = {router: calls for router, calls in result.routers.items() if router != UNKNOWN}
    if result.routers and not named:
        total = sum(result.routers.values())
        failures.append(f"{config.name}: none of its {total} calls named the router that chose")
    for router, calls in sorted(named.items()):
        if router != expected:
            were = "s were" if calls != 1 else " was"
            failures.append(f"{config.name}: {calls} call{were} routed by {router}, not {expected}")
    return failures


def _interval(diff: PairedDiff) -> str:
    low, high = (diff.ci95[0] * POINTS, diff.ci95[1] * POINTS)
    return f"{diff.mean_diff * POINTS:.1f} points (95% interval {low:.1f} to {high:.1f}) over {diff.n} pairs"


def _notes(report: ValidationReport, thresholds: Thresholds, limits: list[LimitResult]) -> list[str]:
    notes = []
    if report.stage == FULL:
        notes += [
            f"{what} not checked: the release file sets no [validation.gate] {setting}"
            for setting, what in OPTIONAL_LIMITS.items()
            if getattr(thresholds, setting) is None
        ]
    for result in limits:
        if result.measure == "quality" and result.ci95 is not None and result.ci95[1] < -TOLERANCE:
            notes.append(f"quality is shown to be worse: {described(result)}")
        if report.stage != FULL and result.verdict == "not_shown":
            notes += result.reasons
        notes += result.notes
    return notes


def _lift_failures(report: ValidationReport, thresholds: Thresholds) -> list[str]:
    """The full stage's lift check, when the release file sets a minimum."""
    if report.stage != FULL or thresholds.min_lift is None:
        return []
    lift = report.pooled_lift.candidate if report.pooled_lift is not None else None
    limit = thresholds.min_lift * POINTS
    if lift is None:
        return [
            f"full: no question was judged on both the candidate and alone, so its lift can't be held to "
            f"{decimal(limit, 1)} points"
        ]
    if lift.mean_diff < thresholds.min_lift and not meets(lift.mean_diff, thresholds.min_lift):
        points = measured(lift.mean_diff * POINTS, 1, limit)
        return [f"full: candidate minus alone is {points} points over {lift.n} pairs, under {decimal(limit, 1)}"]
    return []


def gate(report: ValidationReport, thresholds: Thresholds) -> GateResult:
    """Every reason the stage doesn't pass, in the order the report lists its models; none is a pass."""
    failures = []
    if not report.models:
        failures.append("no model has one agent config on each side to compare")
    for model in report.models:
        failures += _config_failures(model.base_config, model.base, report.questions, thresholds)
        failures += _config_failures(model.candidate_config, model.candidate, report.questions, thresholds)
        if model.alone_config is not None and model.alone is not None:
            failures += _config_failures(model.alone_config, model.alone, report.questions, thresholds)
    if report.self_judged:
        were = "answer was" if report.self_judged == 1 else "answers were"
        failures.append(f"{report.self_judged} {were} fact-checked by a vendor it was written from")
    if report.evidence is not None and report.evidence.allow_own:
        failures.append("judged with --own-evidence, so not independently: a smoke run, never a gated result")
    if report.pooled is None:
        # Past the pilot, said only when nothing else fails: no minimum in the release file can let it pass.
        if report.stage == PILOT or not failures:
            failures.append(f"{report.stage}: no question was judged on both sides")
    elif (
        report.stage == PILOT
        and report.pooled.mean_diff < thresholds.pilot_min_diff
        and not meets(report.pooled.mean_diff, thresholds.pilot_min_diff)
    ):
        limit = thresholds.pilot_min_diff * POINTS
        failures.append(
            f"pilot: candidate minus base is {measured(report.pooled.mean_diff * POINTS, 1, limit)} points over "
            f"{report.pooled.n} pairs, under {decimal(limit, 1)}"
        )
    elif report.stage != PILOT and thresholds.max_quality_loss is None and report.pooled.ci95[1] < -TOLERANCE:
        failures.append(f"{report.stage}: candidate minus base is {_interval(report.pooled)}, wholly below 0")
    failures += _lift_failures(report, thresholds)
    limits = [] if report.stage == PILOT else check_limits(report, thresholds)
    failures += [f"{report.stage}: {why}" for result in limits if result.verdict == "failed" for why in result.reasons]
    unshown = [
        f"full: {why}"
        for result in limits
        if report.stage == FULL and result.verdict == "not_shown"
        for why in result.reasons
    ]
    verdict: LimitVerdict = "failed" if failures else "not_shown" if unshown else "passed"
    failures += unshown
    return GateResult(
        schema_version=2,
        stage=report.stage,
        passed=not failures,
        failures=failures,
        thresholds=thresholds,
        notes=_notes(report, thresholds, limits),
        verdict=verdict,
        limits=limits,
    )
