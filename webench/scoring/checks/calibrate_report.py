"""What a calibration found: each candidate against the reference, and the one the saved rule chooses, or none. One
that is unfinished or undecided shows counts only, so nobody can stop it on a good result."""

from collections.abc import Mapping

from webench.errors import CalibrationChanged, WebenchError
from webench.models import Record
from webench.scoring.checks.calibrate import CalibrationConfig, Rule
from webench.scoring.checks.calibrate_lines import LineResult, compare
from webench.scoring.checks.calibrate_plan import Calibration, choice_path
from webench.scoring.checks.calibrate_tries import Standing
from webench.scoring.verdicts import total_cost
from webench.stats import TOLERANCE
from webench.store import read_json_record

ALPHA = 0.05  # shared by the candidates, so more of them don't make a lucky one likelier


class Candidate(Record):
    lines: dict[str, LineResult]
    passes: bool
    only_reference_lacks: int  # the answers left out because it has their needed scores and the reference doesn't


class CalibrationReport(Record):
    candidates: dict[str, Candidate]
    level: float
    chosen: str | None
    reason: str
    missing: dict[str, int]
    failed_a_try: dict[str, int]
    out_of_tries: dict[str, int]  # of the missing ones
    cost_usd: dict[str, float | None]

    @property
    def decided(self) -> bool:
        """It compares the candidates, which it does only when its choice, or that there is none, is final."""
        return bool(self.candidates)


class Choice(Record):
    """``choice.json``: saved once a calibration is decided, and what makes it so (``Calibration.decided``)."""

    chosen: str | None
    reference: str
    reason: str


def calibration_report(
    calibration: Calibration, standings: Mapping[str, Standing], stopped: str | None
) -> CalibrationReport:
    """``standings`` is ``calibration.standings()``; ``stopped`` is why judging stopped with answers left to judge, if
    it did."""
    config, target = calibration.config, calibration.config.rule.target
    missing = {name: len(standing.missing) for name, standing in standings.items()}
    alpha = ALPHA / len(config.candidates)
    candidates: dict[str, Candidate] = {}
    chosen, reason = None, _why_undecided(calibration, standings, stopped)
    if reason is None:
        candidates = {name: _candidate(calibration, standings, name, alpha / 2) for name in config.candidates}
        sunk = {
            name: missing[name] for name, it in candidates.items() if not it.passes and _passes(it.lines, config.rule)
        }
        chosen = _best(candidates, target)
        reason = _reason(candidates, chosen, target, config.reference, sunk)
    return CalibrationReport(
        candidates=candidates,
        level=1 - alpha,
        chosen=chosen,
        reason=reason,
        missing=missing,
        failed_a_try={name: len(standing.failed_a_try) for name, standing in standings.items()},
        out_of_tries={name: len(standing.out_of_tries) for name, standing in standings.items()},
        cost_usd={name: total_cost([v.cost_usd for v in calibration.verdicts(name)]) for name in config.versions},
    )


def _why_undecided(calibration: Calibration, standings: Mapping[str, Standing], stopped: str | None) -> str | None:
    """Why the candidates can't be compared, or not yet; None when they can."""
    allowed, answers = calibration.config.rule.max_missing, len(calibration.answers)
    missing = {name: len(standing.missing) for name, standing in standings.items()}
    if undecidable := calibration.undecidable_for(standings):
        out_of_tries = _counts({name: len(standings[name].out_of_tries) for name in undecidable})
        return (
            f"not decided, and this is final: a version has no tries left on more than {allowed:.4g} of its "
            f"{answers} answers ({out_of_tries})"
        )
    if stopped is not None:
        total = answers * len(missing)
        return f"not finished: {total - sum(missing.values())} of {total} verdicts are in"
    if any(calibration.too_many_missing(count) for count in missing.values()):
        return (
            f"not decided: a version lacks more than {allowed:.4g} of the scores of {answers} answers "
            f"(missing: {_counts(missing)})"
        )
    return None


def _candidate(calibration: Calibration, standings: Mapping[str, Standing], name: str, tail: float) -> Candidate:
    """``name`` against the reference. It passes only when it does so with its missing scores counted against it too."""
    rule, missing = calibration.config.rule, standings[name].missing
    lines = _compared(calibration, standings, name, tail, missing_count_against=False)
    passes = _passes(lines, rule)
    if passes and missing:
        passes = _passes(_compared(calibration, standings, name, tail, missing_count_against=True), rule)
    only_reference_lacks = set(standings[calibration.config.reference].missing).difference(missing)
    return Candidate(lines=lines, passes=passes, only_reference_lacks=len(only_reference_lacks))


def first_error_of(calibration: Calibration, standings: Mapping[str, Standing]) -> str | None:
    """An error that left a missing score, of a version whose missing scores keep the comparison from being decided.
    None when it is decided, or when those answers' last judgings gave no error."""
    blamed = calibration.undecidable_for(standings) or [
        name for name, standing in standings.items() if calibration.too_many_missing(len(standing.missing))
    ]
    return next((error for name in blamed for error in standings[name].missing_errors), None)


def choice_of(calibration: Calibration, report: CalibrationReport) -> Choice:
    return Choice(chosen=report.chosen, reference=calibration.config.reference, reason=report.reason)


def check_choice(calibration: Calibration) -> None:
    """CalibrationChanged when a choice is saved and the saved verdicts no longer give it."""
    if not calibration.decided:
        return
    path = choice_path(calibration.folder)
    advice = "restore the folder's files, or give the config another name to start a new calibration"
    try:
        saved = read_json_record(path, Choice)
        report = calibration_report(calibration, calibration.standings(), stopped=None)
    except (WebenchError, ValueError) as error:  # not a record, or a score outside 0-10
        raise CalibrationChanged(f"the decision in {path} can't be checked ({error}): {advice}") from error
    if not report.decided or saved != choice_of(calibration, report):
        raise CalibrationChanged(f"{path} isn't the choice the saved verdicts give: {advice}")


def _compared(
    calibration: Calibration,
    standings: Mapping[str, Standing],
    candidate: str,
    tail: float,
    *,
    missing_count_against: bool,
) -> dict[str, LineResult]:
    config = calibration.config
    return {
        line.name: compare(
            line,
            standings[config.reference].counted,
            standings[candidate].counted,
            tail=tail,
            seed=config.seed,
            missing_count_against=missing_count_against,
        )
        for line in calibration.lines.values()
    }


def _passes(lines: Mapping[str, LineResult], rule: Rule) -> bool:
    return (
        lines[rule.target].verdict == "better"
        and all(line.verdict != "worse" for line in lines.values())
        and all(_loses_less(lines[name], limit) for name, limit in rule.max_loss.items())
    )


def _loses_less(line: LineResult, limit: float) -> bool:
    return line.verdict != "too few questions" and line.low is not None and line.low > TOLERANCE - limit


def _best(candidates: Mapping[str, Candidate], target: str) -> str | None:
    """The one that passes with the largest gain on the target; the first listed of equal ones."""
    gains = {
        name: gain
        for name, candidate in candidates.items()
        if candidate.passes and (gain := candidate.lines[target].difference) is not None
    }
    return next((name for name, gain in gains.items() if gain >= max(gains.values()) - TOLERANCE), None)


def _reason(
    candidates: Mapping[str, Candidate], chosen: str | None, target: str, reference: str, sunk: Mapping[str, int]
) -> str:
    left_out = "".join(
        f"; {name} passes only when the scores it lacks ({count}) are left out" for name, count in sunk.items()
    )
    if chosen is None:
        return f"none is better: keep {reference}{left_out}"
    line = candidates[chosen].lines[target]
    return (
        f"{chosen} is chosen: better than {reference} on {target} by {_signed(line.difference)} points {_range(line)}"
        f"{left_out}"
    )


def _counts(by_version: Mapping[str, int]) -> str:
    return ", ".join(f"{name} {count}" for name, count in by_version.items())


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{value:+.1f}"


def _range(line: LineResult) -> str:
    return "-" if line.low is None else f"({_signed(line.low)} to {_signed(line.high)})"


def render(calibration: Calibration, report: CalibrationReport) -> str:
    config = calibration.config
    versions = [
        f"| {name} | {len(calibration.answers)} | {report.missing[name]} | {report.failed_a_try[name]} "
        f"| {report.out_of_tries[name]} | {_usd(report.cost_usd[name])} |"
        for name in config.versions
    ]
    return "\n".join(
        [
            *_evidence_warning(calibration),
            "# Judge check: calibrate",
            "",
            f"**{report.reason}**",
            "",
            f"Reference {config.reference}, seed {config.seed}. The rule and the answers were fixed in `plan.json` "
            "before the first verdict.",
            "",
            "| Version | Answers | Missing scores | Failed a try | Out of tries | Verdicts' cost |",
            "|---|---|---|---|---|---|",
            *versions,
            "",
            *(_comparison(report, config) if report.decided else []),
        ]
    )


def _evidence_warning(calibration: Calibration) -> list[str]:
    ours = calibration.reference.evidence_sha256
    others = [name for name in calibration.config.candidates if calibration.scorers[name].evidence_sha256 != ours]
    if not others:
        return []
    return [
        f"**Warning: {', '.join(others)} gathers evidence differently from the reference, so the versions do not judge "
        "the same evidence.**",
        "",
    ]


def _usd(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:.2f}"


def _comparison(report: CalibrationReport, config: CalibrationConfig) -> list[str]:
    rule = config.rule
    limits = "".join(f", and shown to lose less than {limit:g} on {name}" for name, limit in rule.max_loss.items())
    return [
        f"The rule: better on {rule.target}, worse on no other line{limits}. It must hold on "
        "the answers both versions have scored, which the tables show, and again with the scores a candidate lacks "
        "counted against it.",
        "",
        *(
            row
            for name, candidate in report.candidates.items()
            for row in _candidate_table(name, candidate, report, config.reference)
        ),
        "Values are points out of 100, higher is better: how far a copy with a planted error falls below its original; "
        "`undamaged`, the score of right and original answers; `right_wrong`, right answers' score less wrong ones'. "
        "Answers to one question are averaged first. `not shown` means these questions can't tell, not that the "
        "versions score alike.",
        "",
    ]


def _candidate_table(name: str, candidate: Candidate, report: CalibrationReport, reference: str) -> list[str]:
    rows = [
        f"| {line} | {r.questions} | {_plain(r.reference)} | {_plain(r.candidate)} | {_signed(r.difference)} "
        f"| {_range(r)} | {r.verdict} |"
        for line, r in candidate.lines.items()
    ]
    return [
        f"## {name}: {'passes' if candidate.passes else 'does not pass'} the rule",
        "",
        f"| Line | Questions | Reference | {name} | Difference | {report.level * 100:.4g}% range | Verdict |",
        "|---|---|---|---|---|---|---|",
        *rows,
        "",
        f"Answers left out because only {reference} lacks a score: {candidate.only_reference_lacks}",
        "",
    ]


def _plain(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"
