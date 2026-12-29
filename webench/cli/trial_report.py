"""What ``webench try <experiment.toml>`` prints: before anything is paid the trial, what it costs and can show, and
what stands in its way; how far it is; and what it says once it was read."""

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from webench.change.rule import ChangeRule
from webench.change.verdict import ContrastVerdict, MeasureVerdict
from webench.cli.change_report import DECIDED_ON, DOLLARS, METRIC, SECONDS
from webench.harness.build_check import CHECKED_SERVERS
from webench.trial.asking import Asked
from webench.trial.chances import Chances, Gain
from webench.trial.estimate import TrialEstimate
from webench.trial.experiment import Stop
from webench.trial.look import Look
from webench.trial.plan import TrialPlan
from webench.trial.reading import Lines, TrialReport
from webench.trial.start_check import StartCheck
from webench.validation.changes import Change

GAINS: Mapping[Gain, str] = MappingProxyType(
    {"best": "at its best possible gain", "half": "at half of it", "none": "at no gain"}
)
TIMES: Mapping[int, str] = MappingProxyType({1: "once", 2: "twice"})


class Resource(NamedTuple):
    """What an answer uses up, and how it is spoken of."""

    name: str
    measure: str
    better: str
    worse: str
    unit: str


COST = Resource("cost", "total_cost_usd", "cheaper", "dearer", DOLLARS)
TIME = Resource("time", "latency_s", "faster", "slower", SECONDS)
RESOURCE_NAMES: Mapping[str, str] = MappingProxyType({one.measure: one.name for one in (COST, TIME)})


def _print_chances(expected: Chances) -> None:
    print(
        f"chances, from {expected.studies:,} made-up trials drawn from the answers to {expected.earlier_questions} "
        "earlier questions:"
    )
    for row in expected.words:
        print(
            f"  {row.change} {GAINS[row.gain]}: KEEP {row.keep:.1%}, DROP {row.drop:.1%}, NOT SHOWN {row.not_shown:.1%}"
        )
    print(f"  a false KEEP, of any change when none of them changes anything: {expected.false_keep:.1%}")


def _asked_gain(stop: Stop) -> str:
    return " or ".join(
        f"{-100 * gain:g}% less {RESOURCE_NAMES[measure]}" if measure in RESOURCE_NAMES else f"{gain:g} more {measure}"
        for measure, gain in stop.unless.items()
    )


def _print_stop(stop: Stop, estimate: TrialEstimate, questions: int) -> None:
    print(
        f"it may stop after {stop.after} questions and {estimate.answers * stop.after // questions} answers, about "
        f"${estimate.total_usd * stop.after / questions:.2f} with judging: it goes on only if a change has "
        f"{_asked_gain(stop)} by then"
    )


def print_plan(plan: TrialPlan, estimate: TrialEstimate, *, skip_provider_check: bool) -> None:
    experiment = plan.experiment
    print(f"{plan.folder.name}: {experiment.description}")
    for side in (planned.side for planned in plan.sides):
        print(f"  {side.name}: {side.webrouter}, release {side.release}, {side.server}, setup {side.server_setup}")
    kinds = Counter(prompt.vertical for prompt in plan.prompts)
    print(f"{len(plan.prompts)} questions: {', '.join(f'{count} {kind}' for kind, count in kinds.items())}")
    print(
        f"{estimate.answers} answers: every question on {len(plan.sides)} sides with {', '.join(experiment.models)}, "
        f"{TIMES.get(experiment.repeats, f'{experiment.repeats} times')}"
    )
    print(
        f"about ${estimate.total_usd:.2f}, ${estimate.answers_usd:.2f} for the answers and ${estimate.judging_usd:.2f} "
        f"for judging them; the stop price is ${experiment.max_usd:.2f}"
    )
    of_web_calls = (
        f"${estimate.answers * estimate.judge_web_usd:.2f} of it is for the judge's own web calls"
        if estimate.judge_web_usd
        else "the judge's own web calls aren't counted"
    )
    print(f"  judging is priced for {estimate.judge_version}: {of_web_calls}")
    if not skip_provider_check and any(planned.arm.server in CHECKED_SERVERS for planned in plan.sides):
        print(
            "  one check of the WebRouter sides' providers comes on top of that: what it costs isn't known before, and "
            "it counts toward the stop price"
        )
    if experiment.stop is not None:
        _print_stop(experiment.stop, estimate, len(plan.prompts))
    _print_chances(estimate.chances)


def print_start_notes(check: StartCheck) -> None:
    print("every side was started once with every model, for free")
    for note in check.notes:
        print(f"  note: {note}")


def print_refusals(refusals: Sequence[str]) -> None:
    print("refused:" if refusals else "nothing stands in the way")
    for refusal in refusals:
        print(f"  {refusal}")


def _left_out(questions: int) -> str:
    return f"without {questions} question{'s' if questions > 1 else ''} whose figure isn't known" if questions else ""


def _print_why_it_goes_on(look: Look) -> None:
    """The measure alone: what a change gained is shown when the trial is read."""
    for name, gained in look.gained.items():
        for measure, gain in gained.items():
            unknown = look.left_out[name][measure]
            if gain is None:
                why = f"{measure} can't be told: it isn't known for {unknown} of {look.questions} questions"
            elif measure in look.enough[name]:
                why = " ".join(filter(None, (f"gained enough in {measure}", _left_out(unknown))))
            elif unknown:
                why = f"{measure} is read {_left_out(unknown)}"
            else:
                continue
            print(f"  {name}: {why}", flush=True)


def print_block(asked: Asked) -> None:
    print(f"{asked.done} of {asked.blocks} blocks are done, ${asked.spent_usd:.2f} spent", flush=True)
    if asked.look is not None and asked.look.goes_on:
        print(f"the first {asked.look.questions} questions don't stop it: the others are asked too", flush=True)
        _print_why_it_goes_on(asked.look)


def print_unfinished(asked: Asked, reason: str) -> None:
    print(f"stopped: {reason}")
    print(
        f"{asked.done} of {asked.blocks} blocks are done and ${asked.spent_usd:.2f} is spent, and nothing was read. "
        "To go on, run the same command again"
    )


def _range(change: float, ci95: tuple[float, float], form: str = "+.1%") -> str:
    low, high = ci95
    return f"{change:{form}} ({low:{form}} to {high:{form}})"


def _means(resource: Resource, today: float, changed: float) -> str:
    return f"{resource.unit.format(today)} -> {resource.unit.format(changed)} an answer"


def _decided(resource: Resource, verdict: ContrastVerdict, one: MeasureVerdict) -> str:
    """What the word rests on that the line's own figures don't say: they leave out the answers that failed."""
    rose = ", but the total rose, so nothing is shown" if one.total_rose else ""
    if not any(verdict.unfinished.values()):
        return rose
    figures = (
        f"the typical answer {_range(one.typical.mean_diff, one.typical.ci95)}"
        if one.typical is not None
        else _means(resource, one.reference_mean, one.later_mean)
    )
    return f"; the word counts the failed answers too: {figures}{rose}"


def _resource(resource: Resource, change: Change | None, verdict: ContrastVerdict | None, rule: ChangeRule) -> str:
    """Both figures, the one that decided with what it shows."""
    one = next((one for one in verdict.measures if one.measure == resource.measure), None) if verdict else None
    decided = _decided(resource, verdict, one) if verdict and one else ""
    if change is None:
        return f"not shown, because no two answers can be compared{decided}"
    said = {"better": resource.better, "worse": resource.worse}.get(one.shown) if one else None
    by_typical = f"is {said}, " if said and rule.on_typical(resource.measure) else ""
    by_total = f"{said}, " if said and not by_typical else ""
    typical, total = _range(change.typical.change, change.typical.ci95), _range(change.total.change, change.total.ci95)
    means = _means(resource, change.base, change.candidate)
    return f"the typical answer {by_typical}{typical}; in total {by_total}{total}, {means}{decided}"


def _print_lines(
    lines: Lines, report: TrialReport, verdict: ContrastVerdict | None = None, *, indent: str = "  "
) -> None:
    """Quality, cost and time. ``verdict`` is None where nothing is decided: for the winner, and for one of two sets."""
    shown = {one.measure: one.shown for one in verdict.measures} if verdict else {}
    said = f"{shown['quality']}, " if shown.get("quality", "not shown") != "not shown" else ""
    lost = [floor.floor for floor in verdict.floors if not floor.holds] if verdict else []
    print(
        f"{indent}quality: {said}{_range(lines.quality.mean_diff, lines.quality.ci95, '+.3f')}, "
        f"{METRIC.format(lines.quality_today)} -> {METRIC.format(lines.quality_changed)} an answer"
        + "".join(f"; its floor of {floor:g} isn't shown to hold" for floor in lost)
    )
    if report.unpriced:
        unknown = ", ".join(f"{side} {count}" for side, count in report.unpriced.items())
        print(f"{indent}cost: not shown, because the price of some web calls or whole answers isn't known: {unknown}")
    else:
        print(f"{indent}cost: {_resource(COST, lines.cost, verdict, report.rule)}")
    print(f"{indent}time: {_resource(TIME, lines.time, verdict, report.rule)}")


def _print_winner(report: TrialReport) -> None:
    if report.winner is None:
        print("no winner: too few questions, or too few known costs, to choose one by")
        return
    chosen = ", ".join(f"{name} {count}" for name, count in report.winner.chosen.items())
    print(
        "the winner, whose lines decide nothing: chosen on four fifths of the questions and measured on the other "
        f"fifth, {sum(report.winner.chosen.values())} times ({chosen})"
    )
    _print_lines(report.winner.lines, report)


def _gained(measure: str, gain: float) -> str:
    return f"{RESOURCE_NAMES[measure]} {gain:+.2%}" if measure in RESOURCE_NAMES else f"{measure} {gain:+.4f}"


def _print_look(look: Look, stop: Stop) -> None:
    """Why the trial ended, with a digit more than elsewhere: a gain just below the asked one mustn't look like it."""
    print(
        f"it stopped after the first {look.questions} questions, the only ones read here: it would have gone on only "
        f"if a change had {_asked_gain(stop)} by then. No change is kept or dropped. What each of them gained:"
    )
    for name, gained in look.gained.items():
        figures = [
            " ".join(filter(None, (_gained(measure, gain), _left_out(look.left_out[name][measure]))))
            for measure, gain in gained.items()
            if gain is not None  # one that can't be told would have kept the trial going
        ]
        print(f"  {name}: {', '.join(figures)}")


def _print_sets(report: TrialReport, change: int) -> None:
    """What the first questions say of the change at this place, and what the others do."""
    if not report.sets:
        return
    (first, others), stop = report.sets, report.experiment.stop
    if stop is not None and report.lines[change].name in report.leads:
        print(
            f"  a lead, not a KEEP: only the first {first.questions} questions gain. On the other {others.questions} "
            f"alone it doesn't have {_asked_gain(stop)}"
        )
    for which, of_set in (("first", first), ("other", others)):
        print(f"  the {which} {of_set.questions} questions alone, which keep and drop nothing:")
        _print_lines(of_set.lines[change], report, indent="    ")


def print_trial(report: TrialReport, folder: Path) -> None:
    """Each change's word first, then what it rests on."""
    stop = report.experiment.stop
    if report.look is not None and stop is not None and not report.sets:
        _print_look(report.look, stop)
    for n, (verdict, lines) in enumerate(zip(report.verdicts, report.lines, strict=True)):
        print(f"{verdict.word}: {verdict.contrast} ({verdict.questions} questions, {verdict.pairs} pairs of answers)")
        _print_lines(lines, report, verdict)
        if verdict.word == "KEEP":
            print("  it goes into the next build; the release check, which holds the total too, has the last word")
        _print_sets(report, n)
    if {COST.measure, TIME.measure} & set(report.rule.measures):
        print(f"time and cost were decided on the {DECIDED_ON[report.rule.time_and_cost]}")
    print("every range is a 95% interval")
    for sentence in report.too_good:
        print(f"TOO GOOD? {sentence}")
    if len(report.lines) > 1:
        _print_winner(report)
    print("failed or timed out:")
    for side, ended in report.sides.items():
        print(f"  {side}: {ended.failed} failed, {ended.timed_out} timed out, of {ended.answers} answers")
    print("the slowest answers of each side:")
    for side, slowest in report.slowest.items():
        for one in slowest:
            print(f"  {side}: {SECONDS.format(one.seconds)}, {one.question} with {one.model}, pass {one.pass_number}")
    if (explained := folder / "explain.md").is_file():
        print(f"{explained} says why the sides differ in the first pass")
    else:
        print(f"the first pass wasn't explained: webench explain --run {folder / 'pass-1'} says why not")
