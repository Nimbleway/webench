"""``webench try``: whether one change is worth keeping, from answers already saved."""

import hashlib
from collections.abc import Sequence
from pathlib import Path

from webench.change.rule import ChangeRule, load_rule
from webench.change.verdict import ContrastVerdict, judge_change
from webench.errors import ChangeAlreadyRead
from webench.explain.files import read_input
from webench.explain.models import ExplainInput
from webench.explain.run_folders import load_runs
from webench.hashing import file_sha256
from webench.models import Record
from webench.store import atomic_write, read_json_record

CHANGE_FILE = "change.json"


class ChangeReport(Record):
    """``change.json``: the verdicts, and the rule and answers they were read from."""

    rule: ChangeRule
    rule_sha256: str
    answers_sha256: str
    verdicts: list[ContrastVerdict]


def _try(given: ExplainInput, rule_path: Path, out: Path) -> ChangeReport:
    """One reading: a second one with another rule or more answers would let whoever saw the first choose."""
    rule, rule_sha256 = load_rule(rule_path), file_sha256(rule_path)
    answers_sha256 = hashlib.sha256(given.model_dump_json().encode()).hexdigest()
    before = read_json_record(out / CHANGE_FILE, ChangeReport)
    if before is not None and (before.rule_sha256, before.answers_sha256) != (rule_sha256, answers_sha256):
        changed = "by another rule" if before.rule_sha256 != rule_sha256 else "on other answers"
        raise ChangeAlreadyRead(f"{out / CHANGE_FILE} holds a verdict {changed}: that one stands, or ask new questions")
    report = ChangeReport(
        rule=rule, rule_sha256=rule_sha256, answers_sha256=answers_sha256, verdicts=judge_change(given, rule)
    )
    out.mkdir(parents=True, exist_ok=True)
    atomic_write(out / CHANGE_FILE, report.model_dump_json(indent=2).encode() + b"\n")
    return report


def try_input(folder: Path, *, rule: Path, out: Path | None = None) -> ChangeReport:
    """The verdict on an input folder (``docs/explain.md``), written there unless ``out`` names another."""
    return _try(read_input(folder), rule, out or folder)


def try_runs(
    runs: Sequence[Path],
    *,
    rule: Path,
    reference: str | None = None,
    scorer_version: str | None = None,
    out: Path | None = None,
) -> ChangeReport:
    """The verdict on webench run folders, written to the last one unless ``out`` names another."""
    return _try(load_runs(runs, reference=reference, scorer_version=scorer_version), rule, out or runs[-1])
