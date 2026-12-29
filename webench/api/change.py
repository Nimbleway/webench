"""``webench try``: whether one change is worth keeping, from answers already saved."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from webench.change.rule import ChangeRule, load_rule
from webench.change.verdict import ContrastVerdict, judge_change
from webench.errors import ChangeAlreadyRead, NoVerdict
from webench.explain.files import read_input
from webench.explain.models import Exclusion, ExplainInput
from webench.explain.run_folders import LOST, load_runs
from webench.models import Record
from webench.store import atomic_write, read_json_record

CHANGE_FILE = "change.json"


class ChangeReport(Record):
    """``change.json``: the verdicts, and the rule and answers they were read from."""

    rule: ChangeRule
    read_sha256: str  # of the answers and of what was compared in them
    exclusions: list[Exclusion]  # what the benchmark left out before anything was compared
    verdicts: list[ContrastVerdict]


def _read_sha256(given: ExplainInput) -> str:
    """The same whatever order the answers and runs come in. Fields at their default are left out, so that a new one
    doesn't change it."""
    said = given.manifest
    compared = ExplainInput(
        manifest=said.model_copy(
            update={
                "arms": dict(sorted(said.arms.items())),
                "contrasts": sorted(said.contrasts, key=lambda one: one.name),
                "versions": {},
                "pricing": [],
                "exclusions": [],
                "limits": [],
            }
        ),
        answers=sorted(given.answers, key=lambda one: (one.arm, one.setup, one.condition, one.question_id, one.repeat)),
    )
    return hashlib.sha256(compared.model_dump_json(exclude_defaults=True).encode()).hexdigest()


def _try(given: ExplainInput, rule_path: Path, folders: Sequence[Path]) -> ChangeReport:
    """One reading, noted in every folder read: a second one by another rule, on more answers or of one change alone
    would let whoever saw the first choose."""
    rule, read_sha256 = load_rule(rule_path), _read_sha256(given)
    for folder in folders:
        before = read_json_record(folder / CHANGE_FILE, ChangeReport)
        if before is not None and (before.rule, before.read_sha256) != (rule, read_sha256):
            how = "by another rule" if before.rule != rule else "on other answers or between other arms"
            raise ChangeAlreadyRead(f"{folder / CHANGE_FILE} holds a verdict {how}: that one stands, or ask anew")
    report = ChangeReport(
        rule=rule, read_sha256=read_sha256, exclusions=given.manifest.exclusions, verdicts=judge_change(given, rule)
    )
    for folder in folders:
        atomic_write(folder / CHANGE_FILE, report.model_dump_json(indent=2).encode() + b"\n")
    return report


def try_input(folder: Path, *, rule: Path) -> ChangeReport:
    """The verdict on an input folder (``docs/explain.md``), written there."""
    return _try(read_input(folder), rule, [folder])


def try_runs(
    runs: Sequence[Path], *, rule: Path, reference: str | None = None, scorer_version: str | None = None
) -> ChangeReport:
    """The verdict on webench run folders, written to each of them. NoVerdict when a run lost an answer: the questions
    that both sides lost are seldom the ordinary ones. A run doesn't record which questions it was to ask, so one that
    was stopped early is only seen by its number of questions."""
    given = load_runs(runs, reference=reference, scorer_version=scorer_version)
    if lost := sum(one.count for one in given.manifest.exclusions if one.reason == LOST):
        raise NoVerdict(f"{lost} answers {LOST}")
    return _try(given, rule, runs)
