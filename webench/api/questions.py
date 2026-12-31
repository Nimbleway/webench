"""``webench questions``: record a use of questions in the register, and check a planned use against it."""

from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

from webench.api.models import ExitCode
from webench.api.runtime import Runtime
from webench.api.setup import read_ids
from webench.errors import NoQuestionsToCheck, PrivateFileInRepo, ReportOverwritesInput
from webench.hashing import file_sha256
from webench.models import Record
from webench.paths import is_within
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
    """Each question once, also when two runs asked it."""
    ids = {found for path in selection.ids for found in read_ids(path, tool=None)} if selection.ids else None
    found = read_questions(selection.refs, data_sets=selection.data_sets, split=selection.split, ids=ids)
    return tuple(dict.fromkeys(registered(question) for question in found))


def _refuse_in_repo(flag: str, path: Path, repo: Path) -> None:
    if is_within(path, repo):
        raise PrivateFileInRepo(f"{flag} {path} is inside this repo, which is public: give a path outside it")


def record_questions(
    register: Path,
    selection: QuestionSelection | None,
    *,
    use: Use,
    subjects: Sequence[str],
    repo: Path,
    on: date | None = None,
    none_because: str | None = None,
    note: str | None = None,
) -> QuestionUse:
    """Append one use to ``register``, which starts with its first. No ``selection`` when ``none_because`` says why no
    question built the subjects. Refuses no use: one that already happened belongs in the register, wrong or not.
    PrivateFileInRepo when ``register`` is inside ``repo``, this checkout, by any path.
    CorruptRecord when ``register`` is something else, or its last use was cut short, which appending would drop."""
    _refuse_in_repo("--register", register, repo)
    clock = Runtime().clock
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
    if read := [path for path in inputs if is_within(out, path)]:
        raise ReportOverwritesInput(f"--out {out} would write into {read[0]}, which this command reads")


def check_questions(
    register: Path, selection: QuestionSelection, *, repo: Path, tests: Sequence[str] = (), out: Path | None = None
) -> OverlapReport:
    """The selection against every use in ``register``; the whole report as JSON in ``out`` when given.
    PrivateFileInRepo when ``out`` is inside ``repo``, this checkout: the report names closed questions."""
    if out is not None:
        _refuse_in_repo("--out", out, repo)
        # A suite's name is no path: its TOML, manifests and question files are all in data_sets.
        _refuse_replacing(out, [register, *map(Path, selection.refs), *selection.ids, selection.data_sets])
    read = read_register(register)
    report = overlap_report(_selected(selection), read.uses, tests=tests, register_sha256=read.sha256)
    if out is not None:
        atomic_write(out, report.model_dump_json(indent=2).encode() + b"\n")
    return report


def exit_code_for_questions(report: OverlapReport) -> ExitCode:
    """1 when any question is invalid for this use; a weaker one is reported, not refused."""
    return 1 if "invalid" in report.worst().values() else 0


def questions_ready(
    register: Path,
    questions: Path,
    limits: Path,
    *,
    repo: Path,
    use_on: date,
    tests: Sequence[str] = (),
    out: Path | None = None,
) -> ReadyReport:
    """The five checks over the finished set in ``questions``, compared with every use in ``register``; the report as
    JSON in ``out`` when given. PrivateFileInRepo as ``check_questions``."""
    if out is not None:
        _refuse_in_repo("--out", out, repo)
        _refuse_replacing(out, [register, questions, limits])
    wanted = load_ready_limits(limits)
    rows = questions_in_file(questions, FinishedQuestion) if questions.is_file() else []
    if not rows:
        raise NoQuestionsToCheck(f"no question in {questions}: --questions is the .jsonl file of the finished set")
    read = read_register(register)
    overlap = overlap_report([registered(row) for row in rows], read.uses, tests=tests, register_sha256=read.sha256)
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
