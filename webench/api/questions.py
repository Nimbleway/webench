"""``webench questions``: record a use of questions in the register, check a planned use against it, and read saved
answers without those to closed questions."""

from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import date
from pathlib import Path

from webench.api.models import ExitCode
from webench.api.runtime import Runtime
from webench.api.setup import read_ids
from webench.errors import (
    AnswerCountedTwice,
    NotARunFolder,
    RegisterInRepo,
    ReportOverwritesInput,
    ScorerVersionRequired,
)
from webench.models import Record, Response
from webench.questions.answers import SavedAnswer, saved_answers, settled
from webench.questions.overlap import OverlapReport, overlap_report
from webench.questions.register import QuestionUse, RegisteredQuestion, Use, read_register, registered
from webench.questions.sources import asked_in_run, read_questions
from webench.store import FileLock, RunFolder, append_jsonl, atomic_write, read_jsonl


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


def _is_within(path: Path, place: Path) -> bool:
    """Whether ``path`` is ``place`` or inside it, by any name: a disk may not tell letter case apart."""
    at = path.resolve()
    return at.is_relative_to(place.resolve()) or (
        place.exists() and any(up.exists() and up.samefile(place) for up in (at, *at.parents))
    )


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
    RegisterInRepo when ``register`` is inside ``repo``, this checkout, by any path.
    CorruptRecord when ``register`` is something else, or its last use was cut short, which appending would drop."""
    if _is_within(register, repo):
        raise RegisterInRepo(f"--register {register} is inside this repo, which is public: give a path outside it")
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
    if read := [path for path in inputs if _is_within(out, path)]:
        raise ReportOverwritesInput(f"--out {out} would write into {read[0]}, which this command reads")


def check_questions(
    register: Path, selection: QuestionSelection, *, tests: Sequence[str] = (), out: Path | None = None
) -> OverlapReport:
    """The selection against every use in ``register``; the whole report as JSON in ``out`` when given."""
    if out is not None:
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


class FreeAnswers(Record):
    answers: tuple[SavedAnswer, ...]
    compared: OverlapReport
    """Every question the runs asked, against the whole register."""
    closed: int
    """Answers left out because their question is closed."""
    near_closed: int
    """Answers left out because their question shares a source page or a topic with a closed one."""


def _refuse_counting_twice(runs: Sequence[Path]) -> None:
    """By every try, not only those that count: a copy made before a resume holds the tries that were asked again."""
    tries = [{one.response_id for one in read_jsonl(RunFolder(run).responses, Response)} for run in runs]
    held = Counter(response_id for ids in tries for response_id in ids)
    if twice := [str(run) for run, ids in zip(runs, tries, strict=True) if any(held[one] > 1 for one in ids)]:
        raise AnswerCountedTwice(f"{', '.join(twice)} hold the same answers: give one of them")


def _refuse_mixed_scorers(runs: Sequence[Path], scorer_version: str | None) -> None:
    chosen = {RunFolder(run).chosen_scorer_version(scorer_version) for run in runs} - {None}
    if len(chosen) > 1:
        raise ScorerVersionRequired(
            f"the runs were judged by {', '.join(sorted(map(str, chosen)))}, whose scores can't be counted together: "
            f"judge them with one, or read them one at a time"
        )


def free_answers(register: Path, runs: Sequence[Path], *, out: Path, scorer_version: str | None = None) -> FreeAnswers:
    """The settled answers of ``runs`` to questions that match no closed one in ``register``, by id, wording or page,
    written to ``out`` one a line. The way to read old runs for a count: what a folder is called says nothing about
    the questions in it. An answer saved while this reads was never compared, so it isn't among them."""
    if missing := [str(run) for run in runs if not RunFolder(run).prompts.is_file()]:
        raise NotARunFolder(f"{', '.join(missing)}: no prompts.jsonl there, so not a run folder")
    _refuse_replacing(out, [register, *runs])
    _refuse_counting_twice(runs)
    _refuse_mixed_scorers(runs, scorer_version)
    asked = [registered(question) for run in runs for question in asked_in_run(RunFolder(run))]
    # Against every use, not the closed ones alone: how rare a word is comes from the whole register, as in a check.
    read = read_register(register)
    compared = overlap_report(asked, read.uses, tests=(), register_sha256=read.sha256)
    matched = {prompt_id: verdict for prompt_id, verdict in compared.worst().items() if verdict != "harmless"}
    free = set(compared.question_ids) - matched.keys()
    kept = tuple(answer for run in runs for answer in saved_answers(run, free, scorer_version))
    atomic_write(out, "".join(answer.model_dump_json() + "\n" for answer in kept).encode())
    left_out = Counter(matched[one.prompt_id] for run in runs for one in settled(run) if one.prompt_id in matched)
    return FreeAnswers(answers=kept, compared=compared, closed=left_out["invalid"], near_closed=left_out["weaker"])
