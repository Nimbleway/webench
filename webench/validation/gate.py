"""The gate: whether a validation stage's report lets the run go on.

A pure function of the report and the thresholds. Every stage is held to the mechanical checks: enough was answered
and judged, every call that names its router names the release its side
does, and no answer was fact-checked by a vendor it was written from. A report with nothing to compare never
passes, and neither does one judged under ``--own-evidence``: that run is a smoke test of the pipeline, and its
verdicts aren't independent even where no answer happened to be checked by its own vendor.

Each stage also has a direction check, pooled over the models. The pilot fails a clear regression (a mean under
``pilot_min_diff``), so it stops the run before most of the money is spent. Half and full fail a regression the
data shows: a 95% interval of candidate minus base wholly below 0. Full also holds the candidate's lift over the
agent alone to ``min_lift``, when the release file sets one; when it doesn't, the gate notes that it wasn't checked.
"""

import math
from collections import Counter

from webench.metrics import UNKNOWN, AgentConfigResult
from webench.models import AgentConfig, Record
from webench.stats import PairedDiff
from webench.validation.report import ValidationReport
from webench.validation.stages import FULL, PILOT, Stage
from webench.validation.thresholds import Thresholds

POINTS = 100  # a quality difference of 0.01 is one point
STOPPED_SHARE = 0.02  # past this share of answers that reached a limit, the result says so


def percent(share: float) -> str:
    """``share`` as a percentage, precise enough that a near miss never reads as its threshold."""
    return f"{share * 100:g}%"


def decimal(value: float, places: int) -> str:
    """``value`` to ``places`` decimals, or to six digits when rounding changes it: 1.1 is "1.10", 1.104 "1.104"."""
    rounded = f"{value:.{places}f}"
    return rounded if math.isclose(float(rounded), value, rel_tol=1e-9, abs_tol=1e-12) else f"{value:g}"


def _meets(value: float, limit: float) -> bool:
    """Whether ``value`` is its ``limit`` but for float noise: a mean of 0.75 - 0.80 is a hair under -0.05."""
    return math.isclose(value, limit, rel_tol=1e-9, abs_tol=1e-9)


def _measured(value: float, places: int, limit: float) -> str:
    """``value`` to ``places`` decimals, or to as many digits as show which side of ``limit`` it is on."""
    for text in (f"{value:.{places}f}", f"{value:g}"):
        if not _meets(float(text), limit) and (float(text) > limit) == (value > limit):
            return text
    return repr(value)


class GateResult(Record):
    stage: Stage
    passed: bool
    failures: list[str]
    thresholds: Thresholds
    result: str = ""  # the difference, the answers that reached a limit, and what the web cost
    notes: list[str] = []  # what the gate didn't check, and why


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
    if config.arm != "webrouter":  # no web tool of ours: no router to name
        return failures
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


def _stopped(report: ValidationReport) -> str:
    """How many answers of each side reached a limit users don't have, and whether that is too many to ignore."""
    parts, most = [], 0.0
    for side in ("base", "candidate"):
        results: list[AgentConfigResult] = [getattr(model, side) for model in report.models]
        reached, asked = sum(each.n_stopped for each in results), sum(each.n_asked for each in results)
        which = sum((Counter(each.stopped) for each in results), Counter[str]())
        named = f" ({', '.join(f'{limit} {n}' for limit, n in sorted(which.items()))})" if which else ""
        parts.append(f"{reached} of {asked} {side} answers{named}")
        most = max(most, reached / asked if asked else 0.0)
    warning = f", more than {percent(STOPPED_SHARE)}: the limits may have shaped it" if most > STOPPED_SHARE else ""
    return f"{' and '.join(parts)} reached a limit{warning}"


def _result(report: ValidationReport) -> str:
    found = "no question was judged on both sides" if report.pooled is None else _interval(report.pooled)
    return f"candidate minus base: {found}; {_stopped(report)}{_web_cost(report)}{_not_as_installed(report)}"


def _web_cost(report: ValidationReport) -> str:
    """What the web cost an answer on each side: shown, and held to nothing."""
    cost = report.web_cost
    if cost is None:
        return ""
    low, high = cost.diff.ci95
    sign = "-" if cost.diff.mean_diff < 0 else "+"
    unpriced = f", {cost.unpriced_calls} calls without a price left out" if cost.unpriced_calls else ""
    return (
        f"; the web cost ${cost.base_usd:.4f} an answer on base and ${cost.candidate_usd:.4f} on candidate, "
        f"{sign}${abs(cost.diff.mean_diff):.4f} (95% interval {low:+.4f} to {high:+.4f}) over {cost.diff.n} pairs"
        f"{unpriced}"
    )


def _not_as_installed(report: ValidationReport) -> str:
    """The server settings the builds were asked with, which someone who only installs them doesn't have."""
    settings = sorted({pair for model in report.models for pair in model.base_config.server_settings})
    if not settings:
        return ""
    named = ", ".join(f"{name}={value}" for name, value in settings)
    return f"; the servers ran with {named}, not as installed, so this doesn't say what users of a release get"


def _lift_notes(report: ValidationReport, thresholds: Thresholds) -> list[str]:
    if report.stage == FULL and thresholds.min_lift is None:
        return ["lift over alone not checked: the release file sets no [validation.gate] min_lift"]
    return []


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
    if lift.mean_diff < thresholds.min_lift and not _meets(lift.mean_diff, thresholds.min_lift):
        measured = _measured(lift.mean_diff * POINTS, 1, limit)
        return [f"full: candidate minus alone is {measured} points over {lift.n} pairs, under {decimal(limit, 1)}"]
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
        and not _meets(report.pooled.mean_diff, thresholds.pilot_min_diff)
    ):
        limit = thresholds.pilot_min_diff * POINTS
        failures.append(
            f"pilot: candidate minus base is {_measured(report.pooled.mean_diff * POINTS, 1, limit)} points over "
            f"{report.pooled.n} pairs, under {decimal(limit, 1)}"
        )
    elif report.stage != PILOT and report.pooled.ci95[1] < 0:
        failures.append(f"{report.stage}: candidate minus base is {_interval(report.pooled)}, wholly below 0")
    failures += _lift_failures(report, thresholds)
    notes = _lift_notes(report, thresholds)
    return GateResult(
        stage=report.stage,
        passed=not failures,
        failures=failures,
        thresholds=thresholds,
        result=_result(report),
        notes=notes,
    )
