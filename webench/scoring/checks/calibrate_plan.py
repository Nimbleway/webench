"""What a calibration compares, checked and fixed before the first verdict: ``plan.json`` in its folder. Another rule,
seed, version or answer afterwards is refused, so nobody can change the test after seeing its result."""

import itertools
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

from webench import rules
from webench.errors import CalibrationChanged, InvalidCalibration, InvalidRunName, NoNeutralEvidenceVendor
from webench.models import Record, Response, Verdict
from webench.ports import Clock
from webench.scoring.checks.calibrate import CHECK, CalibrationConfig, Planting, Rule
from webench.scoring.checks.calibrate_answers import (
    DIMENSIONS,
    Answer,
    answers_sha256,
    as_prompt,
    as_response,
    planted_answers,
    read_cases,
)
from webench.scoring.checks.calibrate_lines import MIN_QUESTIONS, Line, lines_of, needed_scores
from webench.scoring.checks.calibrate_tries import Standing, standing_of
from webench.scoring.protocol import ScoreItem
from webench.scoring.store import first_pass
from webench.scoring.web_evals import WebEvalsScorer
from webench.store import RunFolder, read_json_record, read_jsonl
from webench.toml_files import load_toml_model


class JudgeVersion(Record):
    name: str
    scorer_version: str
    version_sha256: str


class CalibrationPlan(Record):
    """``plan.json``. ``versions`` holds the reference first, then the candidates as listed; ``planted`` is None for a
    cases file."""

    schema_version: Literal[1] = 1
    rule: Rule
    seed: int
    planted: Planting | None = None
    versions: tuple[JudgeVersion, ...]
    cases_sha256: str
    created_at: datetime


@dataclass(frozen=True)
class Calibration:
    """One calibration, ready to judge: ``scorers`` by version name, the reference's first."""

    config: CalibrationConfig
    folder: RunFolder
    scorers: Mapping[str, WebEvalsScorer]
    answers: Sequence[Answer]
    lines: Mapping[str, Line]
    plan: CalibrationPlan

    @property
    def reference(self) -> WebEvalsScorer:
        return self.scorers[self.config.reference]

    @property
    def responses(self) -> list[Response]:
        return [as_response(answer, self.plan.created_at) for answer in self.answers]

    def verdicts(self, version: str) -> list[Verdict]:
        return read_jsonl(first_pass(self.folder, self.scorers[version].scorer_version).verdict_file, Verdict)

    def standings(self) -> dict[str, Standing]:
        """Each version's, by name, from its saved verdict lines."""
        finals = rules.final_responses(self.responses)
        needed = needed_scores([answer.case for answer in self.answers], self.lines.values())
        standings = {}
        for name, scorer in self.scorers.items():
            verdicts = self.verdicts(name)
            counted = rules.counted_verdicts(verdicts, finals, scorer.scorer_version)
            standings[name] = standing_of(verdicts, counted, needed, self.config.rule.max_tries)
        return standings

    @property
    def decided(self) -> bool:
        """Its choice is saved, which is final: nothing more is judged, even where a verdict is missing."""
        return choice_path(self.folder).is_file()

    def too_many_missing(self, count: int) -> bool:
        """Whether ``count`` answers of one version are more than the rule lets lack a score."""
        return count / len(self.answers) > self.config.rule.max_missing

    def undecidable_for(self, standings: Mapping[str, Standing]) -> list[str]:
        """The versions with too many answers out of tries: with any, no rerun can decide the comparison, so it ends."""
        return [name for name, standing in standings.items() if self.too_many_missing(len(standing.out_of_tries))]

    def to_judge(self) -> dict[str, list[str]]:
        """Each version's case ids that lack a needed score and have a try left; none once the comparison is decided or
        can't be."""
        nothing: dict[str, list[str]] = {name: [] for name in self.scorers}
        if self.decided:
            return nothing
        standings = self.standings()
        if self.undecidable_for(standings):
            return nothing
        return {
            name: [case for case in standing.missing if case not in standing.out_of_tries]
            for name, standing in standings.items()
        }

    def check_unchanged(self) -> None:
        """CalibrationChanged, naming what differs, when ``plan.json`` holds another plan than this one, or is gone
        from a folder with verdicts or a choice."""
        path = plan_path(self.folder)
        saved = read_json_record(path, CalibrationPlan)
        if saved is None:
            if self.decided or self.folder.scorer_versions():
                raise CalibrationChanged(
                    f"{path} is missing, but its folder holds verdicts or a choice, so nothing shows the rule and "
                    "answers they are for: put it back, or give the config another name to start a new calibration"
                )
            return
        changed = [name for name in ("rule", "seed", "planted") if getattr(saved, name) != getattr(self.plan, name)]
        if saved.versions != self.plan.versions:
            changed.append(f"judge versions ({', '.join(_changed_versions(saved.versions, self.plan.versions))})")
        if saved.cases_sha256 != self.plan.cases_sha256:
            changed.append("cases (the answers)")
        if changed:
            raise CalibrationChanged(
                f"{path} was saved with another {' and '.join(changed)}: put that back to resume it, or give the "
                "config another name to start a new calibration"
            )


def plan_path(folder: RunFolder) -> Path:
    return folder.root / "plan.json"


def answers_path(folder: RunFolder) -> Path:
    """The planted copies, saved with the plan: the run they came from may be judged again or change since."""
    return folder.root / "answers.jsonl"


def choice_path(folder: RunFolder) -> Path:
    return folder.root / "choice.json"


def _changed_versions(saved: Sequence[JudgeVersion], now: Sequence[JudgeVersion]) -> list[str]:
    """The names of the versions that were added, left out, moved or changed."""
    before, after = dict(enumerate(saved)), dict(enumerate(now))
    differ = [
        version.name
        for place in sorted(before.keys() | after.keys())
        if before.get(place) != after.get(place)
        for version in (before.get(place), after.get(place))
        if version is not None
    ]
    return list(dict.fromkeys(differ))


def planned_calibration(
    config_path: Path, root: Path, runs: Path, judge: Callable[[str], WebEvalsScorer], clock: Clock
) -> Calibration:
    """The calibration ``config_path`` describes, after every check that needs no call. Writes nothing. ``judge``
    makes a version's scorer.

    Raises:
        InvalidCalibration: the config, its cases or its versions can't be used.
        InvalidRunName: its ``name`` isn't one folder name.
        CalibrationChanged: it was started with another rule, seed, version or answers, or its plan is gone.
        ScorerNotConfigured: a version with answers left to judge lacks a key.
    """
    config = load_toml_model(
        config_path, CalibrationConfig, lambda reason: InvalidCalibration(f"{config_path}: {reason}")
    )
    if not config.name or Path(config.name).name != config.name or config.name == "..":
        raise InvalidRunName(f"{config_path}: name {config.name!r} must be one folder name, with no / in it")
    scorers = {name: judge(name) for name in config.versions}
    _check_evidence_vendors(config, scorers)
    folder = RunFolder(runs / f"{CHECK}-{config.name}")
    saved = read_json_record(plan_path(folder), CalibrationPlan)
    resumes_planted = saved is not None and config.planted is not None and saved.planted == config.planted
    if resumes_planted and answers_path(folder).is_file():
        answers = read_jsonl(answers_path(folder), Answer)
    else:
        answers = _answers(config, root, scorers[config.reference].scorer_version)
    lines = lines_of([answer.case for answer in answers])
    _check_rule(config.rule, lines, config_path)
    _check_dimensions(scorers, {answer.case.dimension for answer in answers})
    _check_same_quality(scorers)
    plan = CalibrationPlan(
        rule=config.rule,
        seed=config.seed,
        planted=config.planted,
        versions=tuple(
            JudgeVersion(name=name, scorer_version=scorer.scorer_version, version_sha256=scorer.version_sha256)
            for name, scorer in scorers.items()
        ),
        cases_sha256=answers_sha256(answers),
        created_at=clock.now() if saved is None else saved.created_at,
    )
    calibration = Calibration(config=config, folder=folder, scorers=scorers, answers=answers, lines=lines, plan=plan)
    calibration.check_unchanged()
    _check_neutral_evidence(calibration)
    _check_keys(calibration)
    _check_no_unchanged_copy(scorers)
    return calibration


def _answers(config: CalibrationConfig, root: Path, reference_version: str) -> list[Answer]:
    if config.planted is not None:
        run = RunFolder(root / config.planted.run)
        return planted_answers(run, config.planted, reference_version, config.seed)
    assert config.cases is not None  # the config has one or the other
    return read_cases(root / config.cases)


def _check_evidence_vendors(config: CalibrationConfig, scorers: Mapping[str, WebEvalsScorer]) -> None:
    needed = scorers[config.reference].evidence_vendors
    for name in config.candidates:
        if lacking := [vendor for vendor in needed if vendor not in scorers[name].evidence_vendors]:
            raise InvalidCalibration(
                f"{name} can't check facts with {', '.join(lacking)}, which the reference uses: every version must "
                "judge an answer with the same evidence vendor"
            )


def _check_neutral_evidence(calibration: Calibration) -> None:
    for answer, response in zip(calibration.answers, calibration.responses, strict=True):
        item = ScoreItem(prompt=as_prompt(answer), response=response, vendor=response.vendor_config)
        try:
            calibration.reference.evidence_vendor(item)
        except NoNeutralEvidenceVendor as error:
            raise InvalidCalibration(
                f"the answer {answer.case.id} is by {error.answering_vendor}, the only search provider the reference, "
                f"{calibration.config.reference}, has, and a vendor never checks the facts of its own answer: leave "
                "the answer out, or use a reference with another search provider"
            ) from error


def _check_dimensions(scorers: Mapping[str, WebEvalsScorer], named: Collection[str | None]) -> None:
    needed = [name for name in DIMENSIONS if name in named or name != rules.NOT_IN_QUALITY]
    for version, scorer in scorers.items():
        if scorer.dimensions is None:
            continue
        if unscored := [name for name in needed if name not in scorer.dimensions]:
            raise InvalidCalibration(
                f"judge version {version} doesn't score {', '.join(unscored)}, which the cases name or overall quality "
                "needs: every version must score the same dimensions to be compared"
            )


def _check_same_quality(scorers: Mapping[str, WebEvalsScorer]) -> None:
    quality = {
        version: [name for name in scorer.dimensions if name != rules.NOT_IN_QUALITY]
        for version, scorer in scorers.items()
        if scorer.dimensions is not None
    }
    for version, other in itertools.permutations(quality, 2):
        if extra := [name for name in quality[version] if name not in quality[other]]:
            raise InvalidCalibration(
                f"judge version {version} scores {', '.join(extra)}, which {other} doesn't: overall quality averages "
                "the dimensions a version scores, so every version must score the same ones to be compared"
            )


def _check_rule(rule: Rule, lines: Mapping[str, Line], config_path: Path) -> None:
    for name in (rule.target, *rule.max_loss):
        if name not in lines:
            raise InvalidCalibration(
                f"{config_path}: the rule names {name}, but these answers only have the lines: "
                f"{', '.join(lines) or 'none'}"
            )
        if (questions := lines[name].questions) < MIN_QUESTIONS:
            raise InvalidCalibration(
                f"{config_path}: the rule's {name} has {questions} questions and needs at least {MIN_QUESTIONS}: with "
                "fewer it can never be shown better, or to lose less than its max_loss"
            )


def _check_keys(calibration: Calibration) -> None:
    waiting = [name for name, ids in calibration.to_judge().items() if ids]
    for name in waiting:
        calibration.scorers[name].check()
    if waiting:
        calibration.reference.check_evidence()


def _check_no_unchanged_copy(scorers: Mapping[str, WebEvalsScorer]) -> None:
    for version, other in itertools.combinations(scorers, 2):
        values = scorers[version].version_values
        if values is not None and values == scorers[other].version_values:
            raise InvalidCalibration(
                f"the files of judge versions {version} and {other} hold the same values in everything but their name "
                "and description: comparing them would cost money and say nothing, so change something else in one or "
                "leave it out"
            )
