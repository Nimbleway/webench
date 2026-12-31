"""Made-up questions, and what holds them, for the tests of ``webench questions``."""

from collections.abc import Sequence
from pathlib import Path

from tests.fixtures import response
from webench.api.questions import QuestionSelection, check_questions
from webench.cli import __main__ as cli
from webench.models import Prompt
from webench.questions.overlap import OverlapReport
from webench.store import RunFolder, append_jsonl, prompts_bytes

ROOT = Path(__file__).resolve().parents[2]
TABLE = "method_table.json"
LIGHTHOUSE = "Which lighthouse on the Varnholt coast was rebuilt after the storm of 1911, and by which architect?"
LIGHTHOUSE_REWORDED = "Which Varnholt coast lighthouse was rebuilt after the 1911 storm, and by what architect?"
BRIDGES = "List every bridge over the river Ostrel that carries trams, with its opening year."
BUDGET = "How much did the town of Kellmark spend on libraries last year?"
REPORT_PAGE = "https://example.org/reports/coast-1911"


def webench(*argv: str | Path) -> int:
    return cli.run(["questions", *map(str, argv)], root=ROOT)


def question_file(path: Path, questions: Sequence[Prompt]) -> Path:
    path.write_bytes(prompts_bytes(questions))
    return path


def run_folder(root: Path, questions: Sequence[Prompt], answered: Sequence[str]) -> Path:
    root.mkdir(parents=True)
    question_file(RunFolder(root).prompts, questions)
    for prompt_id in answered:
        append_jsonl(RunFolder(root).responses, response(prompt_id))
    return root


def checked(register: Path, questions: Sequence[Prompt], tests: Sequence[str] = (TABLE,)) -> OverlapReport:
    asked = question_file(register.parent / "asked.jsonl", questions)
    selection = QuestionSelection(refs=(str(asked),), data_sets=ROOT / "data_sets")
    return check_questions(register, selection, repo=ROOT, tests=tests)
