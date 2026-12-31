"""The report as Markdown. Each section says what kind of statement it makes: a measured difference, an exact account,
or an observation that doesn't show a cause."""

from collections.abc import Sequence

from webench.explain.accounting import CostAccount, VolumeAndPrice
from webench.explain.associations import GapPart
from webench.explain.comparisons import Comparison
from webench.explain.record_text import record_text
from webench.explain.repeats_text import rerun_text
from webench.explain.report import ContrastReport, Example, ExampleSide, ExplainReport
from webench.explain.robustness_text import finished_text, without_setup_text
from webench.explain.shifts import ShiftReport
from webench.explain.text import NONE, Units, bullets, heading, name, number, share, table, usd
from webench.explain.time_account import TimeAccount
from webench.explain.usage import ArmSummary
from webench.explain.usage_text import new_tokens_text, web_time_text

ERROR_CHARS = 80  # of a failed answer's error, beside a matched example
MAX_ROWS = 12  # of a cost or usage table; the JSON has them all


def _arms(report: ExplainReport, units: Units) -> str:
    metrics = report.manifest.metrics
    header = ["Arm", "Condition", "Answers", "Failed", "Timed out", *(metric.label for metric in metrics)]
    header += ["Total cost", "Web cost", "Model cost", "Median time", "p90 time", "Web calls"]
    measures = [*(metric.name for metric in metrics), "total_cost_usd", "web_cost_usd", "model_cost_usd"]
    measures += ["latency_p50_s", "latency_p90_s", "web_calls"]
    rows = [
        [arm.arm, arm.condition, str(arm.answers), str(arm.failed), str(arm.timeouts)]
        + [units.value(measure, arm.totals.get(measure)) for measure in measures]
        for arm in report.arms
    ]
    return table(header, rows)


def _trade_off(comparisons: Sequence[Comparison]) -> str:
    """``Better: total cost. Worse: response time. No clear difference: quality.``"""
    grouped: dict[str, list[str]] = {}
    for comparison in comparisons:
        grouped.setdefault(comparison.verdict, []).append(comparison.label.lower())
    order = ("better", "worse", "no clear difference", "too few questions")
    return " ".join(f"**{kind.capitalize()}:** {', '.join(grouped[kind])}." for kind in order if kind in grouped)


def _standing(report: ContrastReport) -> str:
    """What the design lets the contrast show."""
    contrast = report.contrast
    limits = f" Both sides had the same {' and '.join(report.held_equal)}." if report.held_equal else ""
    if report.unequal:
        return f"Not controlled: the {' and '.join(report.unequal)} differs within pairs.{limits}"
    if contrast.varies and not contrast.also_differs:
        return f"Controlled: only {contrast.varies} differs, so the differences below are its effect here.{limits}"
    if not contrast.varies and not contrast.also_differs:
        return (
            "What differs between the arms wasn't recorded, so the differences below belong to the whole arm, not to "
            f"any one part of it.{limits}"
        )
    differs = "; ".join([*([contrast.varies] if contrast.varies else []), *contrast.also_differs])
    return (
        f"The arms answered the same questions but differ in more than one thing ({differs}). The differences below "
        f"belong to the whole arm, not to any one part of it.{limits}"
    )


def _result(report: ContrastReport, units: Units) -> str:
    contrast = report.contrast
    rows = [
        [
            comparison.label,
            units.value(comparison.measure, comparison.later),
            units.value(comparison.measure, comparison.reference),
            units.change(comparison.measure, comparison.change, comparison.questions),
            comparison.verdict,
            str(comparison.questions),
        ]
        for comparison in report.comparisons
    ]
    unpaired = f" {report.unpaired} answers had no partner and are left out." if report.unpaired else ""
    return "\n\n".join(
        [
            f"### {heading(contrast.name, report.condition)}",
            _standing(report),
            table(["", contrast.later, contrast.reference, "Change (95% interval)", "", "Questions"], rows),
            f"{report.pairs} pairs.{unpaired}",
        ]
    )


def _shift(report: ShiftReport, units: Units) -> str:
    shift = report.shift
    rows = [
        [row.label]
        + [
            units.change(row.measure, diff, row.questions)
            for diff in (row.later_alone, row.reference_alone, row.change)
        ]
        + [str(row.questions)]
        for row in report.comparisons
    ]
    return "\n\n".join(
        [
            f"### {shift.name}",
            f"What changing {shift.varies} ({shift.from_condition} to {shift.to_condition}) did to each arm, and to "
            f"the difference between them in {shift.contrast}. An interval that spans 0 shows no clear effect, and "
            f"fewer than {units.min_pairs} questions get no interval.",
            table(["", "Later arm", "Reference arm", "Difference between them", "Questions"], rows),
        ]
    )


def _usage(arm: ArmSummary) -> str:
    shown = arm.usage[:MAX_ROWS]
    rows = [
        [
            name(row.choice, row.cost_per_answer_usd),
            str(row.calls),
            f"{row.calls_per_answer:.2f}",
            share(row.answers_using),
            str(row.errors),
            str(row.refused),
            number(row.provider_retries, "d"),
            usd(row.cost_per_answer_usd),
            number(row.median_latency_s, ".1f"),
        ]
        for row in shown
    ]
    header = ["Tool · provider · effort", "Calls", "Per answer", "Answers using it", "Errors", "Refused"]
    header += ["Provider retries", "Cost per answer", "Median s"]
    more = len(arm.usage) - len(shown)
    rest = [f"{more} rarer kinds are in the JSON report."] if more else []
    return "\n\n".join([f"### {heading(arm.arm, arm.condition)}", table(header, rows), *rest])


def _overhead(arms: Sequence[ArmSummary]) -> str:
    header = ["Per answer", "Condition", "Polls", "Paging calls", "Failed calls", "Calls after a failure"]
    header += ["Poll s", "Paging s", "Failed s", "Failed cost", "Model turns", "Model cost per turn"]
    rows = [
        [arm.arm, arm.condition]
        + [
            f"{value:.2f}"
            for value in (
                arm.overhead.polls,
                arm.overhead.pages,
                arm.overhead.failed_calls,
                arm.overhead.calls_after_a_failure,
            )
        ]
        + [f"{value:.1f}" for value in (arm.overhead.poll_s, arm.overhead.page_s, arm.overhead.failed_s)]
        + [
            usd(arm.overhead.failed_cost_usd),
            number(arm.overhead.model_turns, ".1f"),
            usd(arm.overhead.model_cost_per_turn_usd),
        ]
        for arm in arms
    ]
    return table(header, rows)


def _split(what: str, split: VolumeAndPrice) -> str:
    return (
        f"- {what}: {split.reference_units:,.1f} to {split.later_units:,.1f} {split.unit} per answer accounts for "
        f"{usd(split.from_volume_usd, signed=True)}; ${split.reference_unit_usd:.3g} to "
        f"${split.later_unit_usd:.3g} each accounts for {usd(split.from_price_usd, signed=True)}."
    )


def _cost(report: ContrastReport, cost: CostAccount) -> str:
    parts = cost.web_parts[:MAX_ROWS]
    rows = [
        [
            name(p.choice, p.later_usd or p.reference_usd),
            usd(p.later_usd),
            usd(p.reference_usd),
            usd(p.change_usd, signed=True),
        ]
        for p in parts
    ]
    if rest := cost.web_parts[MAX_ROWS:]:
        sums = (sum(getattr(part, name) for part in rest) for name in ("later_usd", "reference_usd", "change_usd"))
        later, reference, change = sums
        rows.append([f"{len(rest)} smaller kinds", usd(later), usd(reference), usd(change, signed=True)])
    splits = [("Web", cost.web_split), ("Model", cost.model_split)]
    left_out = f" {cost.left_out} pairs with an unknown cost are left out." if cost.left_out else ""
    lines = [
        f"### {heading(report.contrast.name, report.condition)}",
        f"Total {usd(cost.total_change_usd, signed=True)} per answer = web {usd(cost.web_change_usd, signed=True)} "
        f"+ model {usd(cost.model_change_usd, signed=True)}, over {cost.pairs} pairs.{left_out}",
    ]
    if rows:
        lines.append(table(["Web cost per answer", report.contrast.later, report.contrast.reference, "Change"], rows))
    if text := "\n".join(_split(what, split) for what, split in splits if split is not None):
        lines.append(text)
    return "\n\n".join(lines)


def _time(report: ContrastReport, time: TimeAccount, units: Units) -> str:
    setups = list(time.parts[0].by_setup)
    shown = setups if len(setups) > 1 else []
    rows = [
        [
            part.kind,
            f"{part.later_s:.1f}",
            f"{part.reference_s:.1f}",
            units.change("latency_s", part.change, time.questions),
            *(units.value("latency_s", part.by_setup[setup], signed=True) for setup in shown),
        ]
        for part in time.parts
    ]
    left_out = f" {time.left_out} pairs with a call of unknown start or duration are left out." if time.left_out else ""
    header = ["Seconds per answer", report.contrast.later, report.contrast.reference, "Change (95% interval)", *shown]
    return (
        f"### {heading(report.contrast.name, report.condition)}: response time\n\n"
        f"Total {time.change_s:+.1f} s per answer, over {time.pairs} pairs.{left_out}\n\n{table(header, rows)}"
    )


def _gap_table(what: str, parts: Sequence[GapPart], units: Units) -> str:
    rows = [
        [
            part.group,
            str(part.questions),
            units.value(units.headline, part.reference_score),
            units.change(units.headline, part.quality, part.questions),
            units.value(units.headline, part.contribution, signed=True),
            usd(part.total_cost_change_usd, signed=True),
            units.value("latency_s", part.latency_change_s, signed=True),
        ]
        for part in parts[:MAX_ROWS]
    ]
    if rest := parts[MAX_ROWS:]:
        contribution = units.value(units.headline, sum(part.contribution for part in rest), signed=True)
        rows.append([f"{len(rest)} smaller groups", NONE, NONE, NONE, contribution, NONE, NONE])
    header = [what, "Questions", "Reference score", "Change in the group", "Share of the whole gap", "Cost", "Time"]
    return table(header, rows)


def _associations(report: ContrastReport, units: Units) -> str:
    later = report.contrast.later
    lines = [
        f"### {heading(report.contrast.name, report.condition)}",
        _gap_table(f"What {later} ran", report.by_route, units),
    ]
    for what, parts in (("Question type", report.by_question_type), ("Setup", report.by_setup)):
        if len(parts) > 1:
            lines.append(_gap_table(what, parts, units))
    if report.choices:
        rows = [
            [
                name(row.choice),
                units.change(units.headline, row.used, row.used_questions),
                units.change(units.headline, row.not_used, row.not_used_questions),
                f"{units.value(units.headline, row.reference_score_used)} / "
                f"{units.value(units.headline, row.reference_score_not_used)}",
                f"{row.used_questions} / {row.not_used_questions}",
            ]
            for row in report.choices
        ]
        header = [f"{later} used", "Change where used", "Change where not", "Reference score, used / not"]
        lines.append(table([*header, "Questions, used / not"], rows))
    return "\n\n".join(lines)


def _side(side: ExampleSide, units: Units) -> str:
    calls = ", ".join(f"{count}× {name(choice)}" for choice, count in side.route) or "no web call"
    why = f" ({side.error[:ERROR_CHARS]})" if side.error else ""
    status = "" if side.status == "ok" else f"{side.status}{why}, "
    return (
        f"{status}{units.value(units.headline, side.score)}, {usd(side.total_cost_usd)}, "
        f"{units.value('latency_s', side.latency_s)}: {calls}"
    )


def _examples(report: ContrastReport, units: Units) -> str:
    def rows(examples: Sequence[Example]) -> list[list[str]]:
        return [
            [
                example.question_id,
                example.setup,
                units.value(units.headline, example.change, signed=True),
                _side(example.later, units),
                _side(example.reference, units),
            ]
            for example in examples
        ]

    header = ["Question", "Setup", "Change", report.contrast.later, report.contrast.reference]
    lines = [f"### {heading(report.contrast.name, report.condition)}"]
    for what, examples in (("Largest gains", report.gains), ("Largest losses", report.losses)):
        lines.append(f"{what}:\n\n{table(header, rows(examples))}" if examples else f"{what}: none.")
    return "\n\n".join(lines)


def _bottlenecks(report: ExplainReport) -> str:
    units = Units(report)
    if not report.bottlenecks:
        return "None: no measure had a worse verdict."
    rows = [
        [
            heading(row.contrast, row.condition),
            row.part,
            row.label,
            units.change(row.metric, row.change, row.questions),
            str(row.questions),
            row.certainty,
            row.next_test,
        ]
        for row in report.bottlenecks[:MAX_ROWS]
    ]
    lines = [table(["Contrast", "What got worse", "Metric", "Change", "Questions", "Certainty", "Next test"], rows)]
    if extra := len(report.bottlenecks) - MAX_ROWS:
        lines.append(f"{extra} more measured losses are in the JSON report.")
    return "\n\n".join(lines)


def _in_short(report: ContrastReport) -> str:
    cost = report.cost
    account = (
        f" Total cost {usd(cost.total_change_usd, signed=True)} per answer: web "
        f"{usd(cost.web_change_usd, signed=True)}, model {usd(cost.model_change_usd, signed=True)}."
        if cost is not None
        else ""
    )
    return f"{heading(report.contrast.name, report.condition)}. {_trade_off(report.comparisons)}{account}"


def _price_warnings(arms: Sequence[ArmSummary]) -> list[str]:
    return [
        f"**Warning: {heading(arm.arm, arm.condition)} logged {arm.unknown_price_calls} of "
        f"{sum(row.calls for row in arm.usage)} calls at $0 though their price isn't known.** Its web and total cost "
        "are at least what is shown, so its cost differences may be wrong too."
        for arm in arms
        if arm.unknown_price_calls
    ]


def render(report: ExplainReport) -> str:
    units = Units(report)
    contrasts = report.contrasts
    checks = [text(contrasts, units) for text in (without_setup_text, finished_text, rerun_text)]
    sections = [
        f"# Why the arms differ: {report.manifest.benchmark}, {report.manifest.dataset}",
        "Sections 1 and 2 are measured differences between arms that answered the same questions. Section 3 counts "
        "and section 4 adds up what the traces recorded. Section 5 only observes: it doesn't show that a tool or "
        "provider caused a better or worse answer. Higher quality, lower cost and faster answers are each a win.",
        f"## In short\n\n{bullets([*map(_in_short, contrasts), *_price_warnings(report.arms)])}",
        f"## 1. Results\n\n{_arms(report, units)}",
        *(_result(contrast, units) for contrast in contrasts),
        *(text for text in checks if text is not None),
    ]
    if report.shifts:
        sections += ["## 2. What a changed condition did", *(_shift(shift, units) for shift in report.shifts)]
    else:
        sections.append("## 2. What a changed condition did\n\nNo contrast was run under two conditions.")
    sections += [
        "## 3. What each arm ran",
        *(_usage(arm) for arm in report.arms),
        f"### Overhead\n\n{_overhead(report.arms)}\n\nSeconds are the calls' own. Calls made at once overlap, so they "
        "can add up to more than an answer took.",
        *(text for text in (web_time_text(report.arms), new_tokens_text(report.arms)) if text is not None),
        "## 4. Where the cost and time differences come from\n\nExact: the parts add up to the change in recorded cost "
        "or time. A second when several kinds of call ran is shared equally among them; with no call running it is the "
        "agent's own.",
        *(_cost(contrast, contrast.cost) for contrast in contrasts if contrast.cost is not None),
        *(_time(contrast, contrast.time, units) for contrast in contrasts if contrast.time is not None),
        "## 5. What goes with better or worse answers\n\nObserved, not caused. An arm picks its tools after seeing "
        "the question, so a group can score as it does because its questions are harder: compare the reference "
        "arm's score. To show a cause, run the same questions with only that choice changed.",
        *(_associations(contrast, units) for contrast in contrasts),
        "## 6. Bottlenecks to test next\n\nOnly measures whose verdict is worse appear here. These are not summed: "
        "lifts can overlap. The next test changes one likely driver while keeping the same questions.\n\n"
        f"{_bottlenecks(report)}",
        "## 7. Matched examples\n\nThe same question and setup in both arms: score, total cost, time and calls. They "
        "illustrate; they were picked for the size of the change.",
        *(_examples(contrast, units) for contrast in contrasts),
        f"## 8. Record\n\n{record_text(report)}",
    ]
    return "\n\n".join(sections) + "\n"
