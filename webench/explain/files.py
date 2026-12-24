"""The files ``webench explain`` reads and writes: an input folder's manifest, answers and reference totals, and the
report as JSON and Markdown."""

from collections import Counter
from pathlib import Path

from webench.errors import ExplainInputMissing, InvalidExplainInput
from webench.explain.markdown import render
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest, ReferenceTotal
from webench.explain.report import ExplainReport
from webench.store import atomic_write, read_json_record, read_jsonl

MANIFEST_FILE = "manifest.json"
ANSWERS_FILE = "answers.jsonl"


def read_input(folder: Path) -> ExplainInput:
    """The input folder's manifest and answers. ExplainInputMissing when either isn't there, InvalidExplainInput when
    an answer names an arm the manifest doesn't, or one arm answered a question twice under one repeat."""
    manifest = read_json_record(folder / MANIFEST_FILE, ExplainManifest)
    if manifest is None:
        raise ExplainInputMissing(f"{folder / MANIFEST_FILE} doesn't exist: see docs/explain.md for the input format")
    answers = read_jsonl(folder / ANSWERS_FILE, ExplainAnswer, appended=False)
    if not answers:
        raise ExplainInputMissing(f"{folder / ANSWERS_FILE} has no answers: see docs/explain.md for the input format")
    if unknown := sorted({answer.arm for answer in answers} - manifest.arms.keys()):
        raise InvalidExplainInput(f"{folder / ANSWERS_FILE} has arms the manifest doesn't list: {', '.join(unknown)}")
    counts = Counter((a.arm, a.setup, a.condition, a.question_id, a.repeat) for a in answers)
    if twice := [key for key, count in counts.items() if count > 1]:
        arm, setup, condition, question, repeat = twice[0]
        raise InvalidExplainInput(
            f"{folder / ANSWERS_FILE}: {arm} answered {question} more than once ({setup}, {condition}, repeat "
            f"{repeat}; {len(twice)} such answers): keep the one that counts, or number the repeats"
        )
    return ExplainInput(manifest=manifest, answers=answers)


def read_references(path: Path) -> list[ReferenceTotal]:
    """The reference totals at ``path``, one per line; ExplainInputMissing when there are none."""
    totals = read_jsonl(path, ReferenceTotal, appended=False)
    if not totals:
        raise ExplainInputMissing(f"{path} has no reference totals to verify against")
    return totals


def write_report(report: ExplainReport, folder: Path, name: str) -> list[Path]:
    """``<name>.json`` and ``<name>.md`` in ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    written = [folder / f"{name}.json", folder / f"{name}.md"]
    atomic_write(written[0], report.model_dump_json(indent=2).encode("utf-8") + b"\n")
    atomic_write(written[1], render(report).encode("utf-8"))
    return written
