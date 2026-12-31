"""The questions a command is about, read from what holds them. What a folder holds decides, never its name."""

from collections.abc import Collection
from pathlib import Path

from pydantic import BaseModel, ValidationError

from webench.datasets import load_prompts, load_suite
from webench.errors import InvalidPrompt, NoQuestionsToCheck, QuestionsNotFound
from webench.field_errors import invalid_fields
from webench.questions.register import Question
from webench.store import RunFolder, read_jsonl


class _Response(BaseModel):
    """The one field of a run's response read here: which question it answers, never what it says."""

    prompt_id: str


def _question[Q: Question](line: str, where: str, model: type[Q]) -> Q:
    try:
        return model.model_validate_json(line)
    except ValidationError as error:
        # from None: the cause quotes the row.
        raise InvalidPrompt(f"{where}: not a question ({invalid_fields(error)}); it needs an id and a query") from None


def questions_in_file[Q: Question](path: Path, model: type[Q]) -> list[Q]:
    """Every row of a question file as ``model``. InvalidPrompt names the first that doesn't fit, by line and field."""
    # Split on "\n" only: a question may hold U+2028 or U+0085 unescaped, where ``str.splitlines`` also breaks.
    try:
        lines = enumerate(path.read_text(encoding="utf-8").split("\n"), 1)
    except UnicodeDecodeError as error:
        raise InvalidPrompt(f"{path}: not UTF-8 ({error.reason})") from error
    return [_question(line, f"{path}, line {number}", model) for number, line in lines if line.strip()]


def _asked_in_run(folder: RunFolder) -> list[Question]:
    """The questions a run has a response to: its ``prompts.jsonl`` holds the whole suite, asked or not. CorruptRecord
    when the last response was cut short: which question it answers is lost."""
    asked = {response.prompt_id for response in read_jsonl(folder.responses, _Response, appended=False)}
    questions = [question for question in questions_in_file(folder.prompts, Question) if question.id in asked]
    if unknown := asked - {question.id for question in questions}:
        raise QuestionsNotFound(f"{folder.prompts} lacks {len(unknown)} of the questions its run answered")
    return questions


def _held_by(ref: str, data_sets: Path) -> list[Question]:
    """A dataset's files without ``tools`` in its manifest aren't question files, here as in every command."""
    path = Path(ref)
    if path.suffix == ".jsonl" and path.is_file():
        return questions_in_file(path, Question)
    if (folder := RunFolder(path)).prompts.is_file():
        return _asked_in_run(folder)
    prompts = load_prompts(load_suite(ref, data_sets), data_sets=data_sets)
    return [
        _question(prompt.model_dump_json(by_alias=True), f"{ref}, question {number}", Question)
        for number, prompt in enumerate(prompts, 1)
    ]


def read_questions(
    refs: Collection[str], *, data_sets: Path, split: str | None = None, ids: Collection[str] | None = None
) -> list[Question]:
    """The questions of every ref: a ``.jsonl`` question file, a run folder, or a suite or dataset location, kept to
    ``split`` and ``ids`` when given. NoQuestionsToCheck names a ref that has none, which a check of the others would
    otherwise pass; QuestionsNotFound counts the ids that none of them holds."""
    found = []
    for ref in refs:
        held = [question for question in _held_by(ref, data_sets) if split is None or question.split == split]
        if not held:
            raise NoQuestionsToCheck(
                f"no question in {ref}" + (f" with split {split}" if split else ": none was asked")
            )
        found += held
    if ids is None:
        return found
    if not ids:
        raise NoQuestionsToCheck("the ids files name no question")
    if missing := set(ids) - {question.id for question in found}:
        raise QuestionsNotFound(
            f"{len(missing)} of the {len(ids)} ids aren't in {', '.join(refs)}, or not in the split"
        )
    return [question for question in found if question.id in ids]
