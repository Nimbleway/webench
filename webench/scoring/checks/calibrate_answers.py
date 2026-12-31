"""The answers a calibration judges: the rows of a cases file, or copies planted in a run's good answers."""

from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

from pydantic import ValidationError

from webench.errors import InvalidCalibration
from webench.hashing import canonical_json, sha256_hex
from webench.models import Prompt, Record, Response
from webench.rules import NOT_IN_QUALITY
from webench.scoring.checks import planted_errors
from webench.scoring.checks.calibrate import Case, Planting
from webench.scoring.checks.calibrate_lines import RIGHT_WRONG, UNDAMAGED
from webench.scoring.repeat import NOISE_DIMS, Repeat, pick_sample
from webench.scoring.web_evals import scores_schema
from webench.store import RunFolder, read_manifest
from webench.vendors.keys import VENDOR_KEYS

DIMENSIONS = (*NOISE_DIMS["research"], NOT_IN_QUALITY)


class Answer(Record):
    """A case, and when its question was asked (a planted copy's: its original's; None: when the calibration
    started). A question's ``{today}`` is read as of that day."""

    case: Case
    asked_on: datetime | None = None


def answers_sha256(answers: Sequence[Answer]) -> str:
    return sha256_hex(canonical_json([answer.model_dump(mode="json") for answer in answers]))


def read_cases(path: Path) -> list[Answer]:
    """Every row of the file, checked. InvalidCalibration names the file, with the line or the case id."""
    if not path.is_file():
        raise InvalidCalibration(f"{path} doesn't exist: `cases` names a JSONL file, one answer a line")
    cases = [
        _parsed(line, f"{path}, line {number}")
        for number, line in enumerate(path.read_bytes().split(b"\n"), 1)
        if line.strip()
    ]
    by_id: dict[str, Case] = {}
    for case in cases:
        if case.id in by_id:
            raise InvalidCalibration(f"{path}: two cases have the id {case.id}")
        by_id[case.id] = case
    for case in cases:
        if (problem := _problem(case, by_id)) is not None:
            raise InvalidCalibration(f"{path}, case {case.id}: {problem}")
    return [Answer(case=case) for case in cases]


def _vendor_name(case: Case) -> str:
    """As the evidence vendors are named: a vendor's hosted MCP server is that vendor."""
    return case.vendor.strip().lower().removesuffix("-mcp")


def _parsed(line: bytes, where: str) -> Case:
    try:
        return Case.model_validate_json(line)
    except ValidationError as error:
        raise InvalidCalibration(f"{where}: {error}") from error


def _problem(case: Case, by_id: Mapping[str, Case]) -> str | None:
    if not case.answer.strip():
        return "its answer is blank"
    if case.dimension is not None and case.dimension not in DIMENSIONS:
        return f"no dimension is called {case.dimension!r}: use one of {', '.join(DIMENSIONS)}, or none"
    if case.vendor.strip() and _vendor_name(case) not in VENDOR_KEYS:
        return (
            f"no vendor is called {case.vendor!r}, so nothing would keep it from checking its own answer: use one of "
            f"{', '.join(sorted(VENDOR_KEYS))}, or leave it out when another wrote the answer"
        )
    if case.original is None:
        return None if case.error is None else "it has an error but no original, the id of the answer it is a copy of"
    if case.error is None:
        return "it has an original but no error, the kind of error planted in it"
    return _copy_problem(case, case.error, by_id.get(case.original))


def _copy_problem(case: Case, error: str, original: Case | None) -> str | None:
    if error in (UNDAMAGED, RIGHT_WRONG):
        return f"an error can't be called {error}: a line of the report has that name"
    if case.label is not None:
        return "a copy can't have a label: label its original"
    if original is None:
        return f"its original, {case.original}, isn't in the file"
    if original.original is not None:
        return f"its original, {case.original}, is itself a copy"
    if original.question != case.question:
        return f"its original, {case.original}, answers another question"
    if case.dimension == NOT_IN_QUALITY and not (
        scores_schema(case.output_schema) and scores_schema(original.output_schema)
    ):
        return (
            f"{NOT_IN_QUALITY} is scored only against an output_schema with properties, or of type array: give one to "
            f"it and to {case.original}"
        )
    return None


def planted_answers(folder: RunFolder, planting: Planting, scorer_version: str, seed: int) -> list[Answer]:
    """Copies planted in ``folder``'s good answers, picked and planted as ``planted-errors`` does, each original's
    after its unchanged copy. An answer no kind applies to is left out. Writes nothing."""
    vendors = {config_hash: entry.vendor for config_hash, entry in read_manifest(folder).vendor_configs.items()}
    repeat = Repeat(size=planting.size, seed=seed)
    ids = pick_sample(folder, scorer_version, repeat, planted_errors.good_answers(vendors.__getitem__))
    made = planted_errors.copies_of(folder, ids, (planted_errors.CONTROL, *planting.kinds), seed)
    prompts = {prompt.id: prompt for prompt in made.prompts}
    responses = {response.response_id: response for response in made.responses}
    unchanged = {copy.original_id: copy.response_id for copy in made.index if copy.kind == planted_errors.CONTROL}
    damaged = {copy.original_id for copy in made.index if copy.kind != planted_errors.CONTROL}
    answers = []
    for copy in made.index:
        if copy.original_id not in damaged:
            continue
        response = responses[copy.response_id]
        prompt = prompts[response.prompt_id]
        is_copy = copy.kind != planted_errors.CONTROL
        case = Case(
            id=copy.response_id,
            question=prompt.text,
            answer=response.text or "",
            citations=response.citations,
            output_schema=prompt.output_schema,
            vendor=vendors[response.vendor_config_hash],
            error=copy.kind if is_copy else None,
            original=unchanged[copy.original_id] if is_copy else None,
            dimension=planted_errors.TARGET_DIM[copy.kind] if is_copy else None,
        )
        answers.append(Answer(case=case, asked_on=response.asked_on()))
    return answers


def as_prompt(answer: Answer) -> Prompt:
    case = answer.case
    return Prompt(id=case.id, vertical="research", text=case.question, output_schema=case.output_schema, split="test")


def as_response(answer: Answer, started_at: datetime) -> Response:
    """The answer as the judge reads a run's: its vendor's name stands for its vendor config."""
    case = answer.case
    vendor = _vendor_name(case)
    return Response(
        response_id=case.id,
        prompt_id=case.id,
        vendor_config=vendor,
        vendor_config_hash=vendor,
        started_at=answer.asked_on or started_at,
        status="ok",
        attempts=1,
        text=case.answer,
        citations=case.citations,
    )
