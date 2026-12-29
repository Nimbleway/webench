"""``webench questions``: record a use of questions in the register, and check a planned use against it."""

from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

from webench.api.models import ExitCode
from webench.api.runtime import Runtime
from webench.api.setup import read_ids
from webench.errors import NoQuestionsToCheck, ReportOverwritesInput
from webench.hashing import file_sha256
from webench.models import Record
from webench.questions.overlap import OverlapReport, overlap_report
from webench.questions.ready import FinishedQuestion, ReadyReport, load_ready_limits, ready_checks
from webench.questions.register import QuestionUse, RegisteredQuestion, Use, read_register, registered
from webench.questions.sources import questions_in_file, read_questions
from webench.store import FileLock, append_jsonl, atomic_write


class QuestionSelection(Record):
    """Which questions: every one of ``refs`` (``questions.sources``), kept to a split and to ids CSVs when given."""

    refs: tuple[str, ...]
    data_sets: Path
    split: str | None = None
    ids: tuple[Path, ...] = ()


def _selected(selection: QuestionSelection) -> tuple[RegisteredQuestion, ...]:
    ids = {found for path in selection.ids for found in read_ids(path, tool=None)} if selection.ids else None
    found = read_questions(selection.refs, data_sets=selection.data_sets, split=selection.split, ids=ids)
    return tuple(registered(question) for question in found)


def record_questions(
    register: Path,
    selection: QuestionSelection | None,
    *,
    use: Use,
    subjects: Sequence[str],
    on: date | None = None,
    none_because: str | None = None,
    note: str | None = None,
    runtime: Runtime | None = None,
) -> QuestionUse:
    """Append one use to ``register``, which starts with its first. No ``selection`` when ``none_because`` says why no
    question built the subjects. Refuses no use: one that already happened belongs in the register, wrong or not.
    CorruptRecord when ``register`` is something else, or its last use was cut short, which appending would drop."""
    clock = (runtime or Runtime()).clock
    recorded = QuestionUse(
        use=use,
        subjects=tuple(subjects),
        on=on or clock.now().date(),
        questions=() if selection is None else _selected(selection),
        none_because=none_because,
        note=note,
    )
    register.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(register, owner="webench questions", clock=clock):
        if register.is_file() and register.stat().st_size:
            read_register(register)
        append_jsonl(register, recorded)
    return recorded


def _refuse_replacing(out: Path, inputs: Iterable[Path]) -> None:
    """ReportOverwritesInput when ``out`` is one of the inputs, or inside one that is a folder."""
    if read := [path for path in inputs if out.resolve().is_relative_to(path.resolve())]:
        raise ReportOverwritesInput(f"--out {out} would write into {read[0]}, which this command reads")


def check_questions(
    register: Path, selection: QuestionSelection, *, tests: Sequence[str] = (), out: Path | None = None
) -> OverlapReport:
    """The selection against every use in ``register``; the whole report as JSON in ``out`` when given."""
    if out is not None:
        _refuse_replacing(out, [register, *map(Path, selection.refs), *selection.ids])
    uses = read_register(register)
    report = overlap_report(_selected(selection), uses, tests=tests, register_sha256=file_sha256(register))
    if out is not None:
        atomic_write(out, report.model_dump_json(indent=2).encode() + b"\n")
    return report


def exit_code_for_questions(report: OverlapReport) -> ExitCode:
    """1 when any question is invalid for this use; a weaker one is reported, not refused."""
    return 1 if "invalid" in report.worst().values() else 0


def questions_ready(
    register: Path, questions: Path, limits: Path, *, use_on: date, tests: Sequence[str] = (), out: Path | None = None
) -> ReadyReport:
    """The five checks over the finished set in ``questions``, compared with every use in ``register``; the report as
    JSON in ``out`` when given."""
    if out is not None:
        _refuse_replacing(out, [register, questions, limits])
    wanted = load_ready_limits(limits)
    rows = questions_in_file(questions, FinishedQuestion) if questions.is_file() else []
    if not rows:
        raise NoQuestionsToCheck(f"no question in {questions}: --questions is the .jsonl file of the finished set")
    uses = read_register(register)
    overlap = overlap_report(
        [registered(row) for row in rows], uses, tests=tests, register_sha256=file_sha256(register)
    )
    checks = ready_checks(rows, overlap, wanted, use_on)
    report = ReadyReport(
        questions_sha256=file_sha256(questions),
        register_sha256=overlap.register_sha256,
        limits_sha256=file_sha256(limits),
        use_on=use_on,
        questions=len(rows),
        passed=all(check.passed for check in checks),
        checks=checks,
    )
    if out is not None:
        atomic_write(out, report.model_dump_json(indent=2).encode() + b"\n")
    return report
