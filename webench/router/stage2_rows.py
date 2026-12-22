"""The rows the search-or-research model trains on, in order, each with its label and weight.

Two kinds of row: the V1 dataset's rows, picked as the tool table picks them (``rows.training_rows``), and the
question runs' rows (``v2/<run>/kept.jsonl``), labelled with the tool each question was written for. A question run's
row is left out when it repeats a held-out question, or a question an earlier row already holds: questions compare
lower-cased, with every run of non-word characters as one space.

Each row weighs ``rows / (configured labels × rows with its label)``, so every label weighs the same in all, times the
release's ``question_weight`` for a question run's row. As in ``rows``, no error holds a row's content.
"""

import re
from collections import Counter

from pydantic import ConfigDict

from webench.errors import NoTrainingRows, UnknownTrainingLabel
from webench.models import Record
from webench.release import Stage2Release
from webench.router.rows import (
    TrainingInput,
    TrainingRow,
    parse_row,
    pinned_inputs,
    read_lines,
    training_inputs,
    training_rows,
)
from webench.storage import Dataset

QUESTION_FILE = "v2/{run}/kept.jsonl"
"""Where a question run's rows are in the dataset."""
_NON_WORD = re.compile(r"\W+")


class QuestionRow(Record):
    """One row of a question run. The files carry more fields; only these are read."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    query: str
    tool: str
    """The tool the question was written for: its label."""


class Stage2Row(Record):
    query: str
    label: str
    question: bool
    """Whether it came from a question run (and so weighs ``question_weight``) rather than the V1 dataset."""


class WeightedRow(Record):
    query: str
    research: bool
    """Whether its label is the release's ``research_label``."""
    weight: float


class Stage2Inputs(Record):
    """The input files of one build: the V1 files, then the question runs', then the held-out runs'."""

    rows: tuple[TrainingInput, ...]
    questions: tuple[TrainingInput, ...]
    test_questions: tuple[TrainingInput, ...]

    @property
    def all(self) -> tuple[TrainingInput, ...]:
        return (*self.rows, *self.questions, *self.test_questions)


def question_file(run: str) -> str:
    return QUESTION_FILE.format(run=run)


def stage2_inputs(dataset: Dataset, config: Stage2Release) -> Stage2Inputs:
    """The files the release names in ``dataset``; MissingTrainingInput naming each its manifest doesn't pin."""
    rows = training_inputs(dataset, config, "stage2.inputs")
    questions = pinned_inputs(dataset, tuple(map(question_file, config.question_runs)), "stage2.question_runs")
    tests = pinned_inputs(dataset, tuple(map(question_file, config.test_question_runs)), "stage2.test_question_runs")
    return Stage2Inputs(rows=rows, questions=questions, test_questions=tests)


def same_question(query: str) -> str:
    """The form two questions are compared in: lower-cased, each run of non-word characters one space."""
    return _NON_WORD.sub(" ", query.lower()).strip()


def _questions(training_input: TrainingInput, config: Stage2Release) -> list[QuestionRow]:
    rows = []
    for number, line in read_lines(training_input):
        row = parse_row(line, training_input.path, number, QuestionRow)
        if row.tool not in config.labels:
            raise UnknownTrainingLabel(path=str(training_input.path), line=number, field="tool", labels=config.labels)
        rows.append(row)
    return rows


def question_rows(inputs: Stage2Inputs, config: Stage2Release) -> list[Stage2Row]:
    """The question runs' rows that train, run by run in the release's order, each in file order."""
    held_out = {same_question(row.query) for test in inputs.test_questions for row in _questions(test, config)}
    seen: set[str] = set()
    kept = []
    for training_input in inputs.questions:
        for row in _questions(training_input, config):
            if (key := same_question(row.query)) in held_out or key in seen:
                continue
            seen.add(key)
            kept.append(Stage2Row(query=row.query, label=row.tool, question=True))
    return kept


def v1_rows(inputs: Stage2Inputs, config: Stage2Release) -> tuple[TrainingRow, ...]:
    """The V1 rows that train, as the tool table picks them; none when the release keeps none, since a model can be
    fitted on the question runs alone."""
    try:
        return training_rows(inputs.rows, config)
    except NoTrainingRows:
        return ()


def stage2_rows(inputs: Stage2Inputs, config: Stage2Release) -> tuple[Stage2Row, ...]:
    """The V1 rows that train (benchmark, then extra sets), then the question runs'. NoTrainingRows when none is."""
    v1 = [Stage2Row(query=row.query, label=row.vertical, question=False) for row in v1_rows(inputs, config)]
    rows = (*v1, *question_rows(inputs, config))
    if not rows:
        raise NoTrainingRows()
    return rows


def weighted_rows(rows: tuple[Stage2Row, ...], config: Stage2Release) -> tuple[WeightedRow, ...]:
    """Each row with its weight (``rows / (configured labels × rows with its label)``, times ``question_weight`` for a
    question run's row) and whether it needs research."""
    counts = Counter(row.label for row in rows)
    return tuple(
        WeightedRow(
            query=row.query,
            research=row.label == config.research_label,
            weight=len(rows)
            / (len(config.labels) * counts[row.label])
            * (config.question_weight if row.question else 1.0),
        )
        for row in rows
    )
