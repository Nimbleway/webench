"""``webench questions``: what a register keeps of a question, and which earlier uses refuse it. Made-up questions."""

import json
import unicodedata
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import prompt, response
from tests.v2_root import V2_ROOT, install_v2, v2_rows
from webench.api import questions as questions_api
from webench.api.questions import QuestionSelection, check_questions, exit_code_for_questions, record_questions
from webench.cli import __main__ as cli
from webench.cli import env
from webench.cli.settings import Webench
from webench.errors import ReportOverwritesInput
from webench.hashing import file_sha256, sha256_hex
from webench.models import Prompt
from webench.questions.overlap import CLOSE, FEED_QUESTIONS, SIMILAR, OverlapReport
from webench.questions.register import Question, QuestionUse, read_register
from webench.questions.sources import read_questions
from webench.store import RunFolder, append_jsonl, prompts_bytes

ROOT = Path(__file__).resolve().parents[1]
TABLE = "method_table.json"
LIGHTHOUSE = "Which lighthouse on the Varnholt coast was rebuilt after the storm of 1911, and by which architect?"
LIGHTHOUSE_REWORDED = "Which Varnholt coast lighthouse was rebuilt after the 1911 storm, and by what architect?"
BRIDGES = "List every bridge over the river Ostrel that carries trams, with its opening year."
BUDGET = "How much did the town of Kellmark spend on libraries last year?"
REPORT_PAGE = "https://example.org/reports/coast-1911"


@pytest.fixture(autouse=True)
def _no_key_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})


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


@pytest.fixture
def register(tmp_path: Path) -> Path:
    """The lighthouse and bridge questions built the table; the budget question is closed."""
    path = tmp_path / "register.jsonl"
    built = question_file(
        tmp_path / "built.jsonl",
        [prompt("light", text=LIGHTHOUSE, source_url=REPORT_PAGE), prompt("bridge", text=BRIDGES)],
    )
    closed = question_file(tmp_path / "closed.jsonl", [prompt("budget", text=BUDGET)])
    assert webench("record", "--register", path, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    assert webench("record", "--register", path, "--use", "closed", "--subject", "final", "--questions", closed) == 0
    return path


def checked(register: Path, questions: Sequence[Prompt], tests: Sequence[str] = (TABLE,)) -> OverlapReport:
    asked = question_file(register.parent / "asked.jsonl", questions)
    return check_questions(register, QuestionSelection(refs=(str(asked),), data_sets=ROOT / "data_sets"), tests=tests)


def test_a_run_with_closed_questions_in_a_harmlessly_named_folder_is_refused(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = [prompt("easy-1", text="What is a tram?"), prompt("easy-2", text=BUDGET.upper())]
    run = run_folder(tmp_path / "runs" / "everyday-development", asked, ["easy-1", "easy-2"])
    assert webench("check", "--register", register, "--questions", run) == 1
    out = capsys.readouterr().out
    assert "invalid   closed final" in out and "1 by same wording: easy-2" in out
    assert "REFUSED" in out


def test_a_run_is_held_to_the_questions_it_asked_whatever_its_folder_is_called(register: Path, tmp_path: Path) -> None:
    suite = [prompt("free", text="What is a tram?"), prompt("budget", text=BUDGET)]
    run = run_folder(tmp_path / "closed-final-held-out", suite, ["free"])
    assert webench("check", "--register", register, "--questions", run) == 0


@pytest.mark.parametrize(
    ("asked", "kind", "verdict"),
    [
        (prompt("light", text="Another text altogether?"), "id", "invalid"),
        (prompt("new", text=LIGHTHOUSE.lower().replace(",", "")), "same wording", "invalid"),
        (prompt("new", text=LIGHTHOUSE_REWORDED), "close wording", "invalid"),
        (
            prompt(
                "new",
                text="Who drew the harbour map?",
                sources=[{"at": "http://www.example.org/reports/coast-1911/#p2"}],
            ),
            "source page",
            "weaker",
        ),
    ],
)
def test_a_question_that_built_what_is_tested_is_found_by(
    register: Path, asked: Prompt, kind: str, verdict: str
) -> None:
    (overlap,) = checked(register, [asked]).overlaps
    (match,) = overlap.matches
    assert (match.kind, match.verdict) == (kind, verdict)


def test_a_near_copy_is_found_when_its_id_was_given_to_another_question_too(register: Path, tmp_path: Path) -> None:
    twice = [prompt("q1", text=LIGHTHOUSE), prompt("q1", text="Which storm closed the Ostrel ferry in 1911?")]
    built = question_file(tmp_path / "twice.jsonl", twice)
    assert webench("record", "--register", register, "--use", "built", "--subject", "judge", "--questions", built) == 0
    report = checked(register, [prompt("new", text=LIGHTHOUSE_REWORDED)], tests=["judge"])
    assert report.worst() == {"new": "invalid"}


def test_a_near_copy_is_found_in_any_batch(register: Path, tmp_path: Path) -> None:
    closed = [prompt("cfo", text="Who is the current chief financial officer of Kellmark Foods?"), prompt("free")]
    file = question_file(tmp_path / "more.jsonl", closed)
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    copy = prompt("copy", text="Name the chief financial officer of Kellmark Foods.")
    batch = [prompt(f"b{i}", text=f"What did Kellmark Foods tell its chief officer on day {i}?") for i in range(30)]
    alone, among = checked(register, [copy]), checked(register, [copy, *batch])
    assert alone.worst() == {"copy": "invalid"} and among.worst()["copy"] == "invalid"


def test_a_page_is_no_feed_because_the_batch_names_it_often(register: Path) -> None:
    batch = [prompt(f"q{i}", source_url=REPORT_PAGE) for i in range(FEED_QUESTIONS + 1)]
    assert set(checked(register, batch).worst().values()) == {"weaker"}


def job(prompt_id: str, instructions: str, task: str) -> Prompt:
    return prompt(prompt_id, text=f"{instructions} {task}", instructions=instructions, task=task)


def test_a_job_is_compared_by_its_task_not_by_the_instructions_around_it(register: Path, tmp_path: Path) -> None:
    rules = "Answer as a table with one row per finding, cite every source by name, and leave out what is not certain."
    built = question_file(tmp_path / "job.jsonl", [job("mill", rules, "Who runs the mill?")])
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = [job("job", rules, BUDGET), job("new", rules, "List all harbour cranes.")]
    assert checked(register, asked).worst() == {"job": "invalid"}


def test_a_task_never_hides_the_rest_of_its_question(register: Path, tmp_path: Path) -> None:
    table = job("job", "Answer as a table with one row per finding, and cite every source by name.", LIGHTHOUSE)
    labelled = prompt("labelled", text="Which research ship did Ostrel launch in 1954?", task="research")
    file = question_file(tmp_path / "jobs.jsonl", [table, labelled])
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    asked = [
        prompt("whole", text=table.text),
        prompt("task", text=LIGHTHOUSE),
        prompt("copy", text="In 1954, Ostrel launched which research ship?"),
        prompt("other", text="Who pays for research on moss?", task="research"),
    ]
    assert checked(register, asked, tests=()).worst() == dict.fromkeys(["whole", "task", "copy"], "invalid")


@pytest.mark.parametrize("closed_flat", [False, True])
def test_a_near_copy_of_a_job_is_found_when_one_of_the_two_names_no_task(tmp_path: Path, closed_flat: bool) -> None:
    rules = "Answer as a table with one row per finding, cite every source by name, and leave out what is not certain."
    split = job("split", rules, BUDGET)
    flat = prompt("flat", text=f"{rules.replace('Answer as', 'Reply with')} {BUDGET.replace('last year', 'in 2025')}")
    closed, asked = (flat, split) if closed_flat else (split, flat)
    file = question_file(tmp_path / "jobs.jsonl", [closed, *(prompt(f"o{i}", text=f"office{i}?") for i in range(200))])
    register = tmp_path / "register.jsonl"
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    assert checked(register, [asked], tests=()).worst() == {asked.id: "invalid"}


@pytest.mark.parametrize("dated_copy", [False, True])
def test_the_date_a_run_adds_to_a_question_is_no_part_of_its_wording(tmp_path: Path, dated_copy: bool) -> None:
    plain = prompt("plain", text="Who runs Kellmark?")
    dated = prompt("dated", text=f"{plain.text}\n\n(Asked as of 2026-11-20.)")
    closed, asked = (plain, dated) if dated_copy else (dated, plain)
    file = question_file(tmp_path / "all.jsonl", [closed, *(prompt(f"o{i}", text=f"office{i}?") for i in range(200))])
    register = tmp_path / "register.jsonl"
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    ((match,),) = [overlap.matches for overlap in checked(register, [asked], tests=()).overlaps]
    assert (match.kind, match.verdict) == ("same wording", "invalid")


def test_an_accent_written_another_way_is_the_same_wording(register: Path, tmp_path: Path) -> None:
    text = "Quel h\u00f4tel a br\u00fbl\u00e9 \u00e0 K\u00e9lmark en f\u00e9vrier ?"
    closed = question_file(tmp_path / "accents.jsonl", [prompt("nfc", text=text)])
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", closed) == 0
    assert checked(register, [prompt("nfd", text=unicodedata.normalize("NFD", text))]).worst() == {"nfd": "invalid"}


def test_two_questions_that_differ_in_a_short_name_are_not_the_same_question(tmp_path: Path) -> None:
    offices = [prompt(f"o{i}", text=f"Who is the head{i} of the office{i} in town{i}?") for i in range(40)]
    file = question_file(tmp_path / "ceo.jsonl", [prompt("gm", text="Who is the CEO of GM?"), *offices])
    register = tmp_path / "register.jsonl"
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    asked = [prompt("bp", text="Who is the CEO of BP?"), prompt("copy", text="Who is GM's CEO?")]
    worst = checked(register, asked, tests=()).worst()
    assert worst["copy"] == "invalid" and worst.get("bp") != "invalid"


@pytest.mark.parametrize(
    ("closed", "copy", "other"),
    [
        ("富士山の高さは何メートルですか？", "富士山は何メートルの高さですか？", "最新の路面電車はどこを走りますか？"),
        ("上海迪士尼乐园周日几点开门？", "周日上海迪士尼乐园几点开门？", "哪些城市有新的地铁线路？"),
        ("พิพิธภัณฑ์แห่งชาติเปิดวันอาทิตย์กี่โมง", "วันอาทิตย์พิพิธภัณฑ์แห่งชาติเปิดกี่โมง", "ใครเป็นผู้ว่าการธนาคารกลางของลาว"),
    ],
    ids=["Japanese", "Chinese", "Thai"],
)
def test_a_reworded_copy_is_found_in_a_script_without_spaces(
    register: Path, tmp_path: Path, closed: str, copy: str, other: str
) -> None:
    file = question_file(tmp_path / "unspaced.jsonl", [prompt("closed", text=closed)])
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    asked = [prompt("copy", text=copy), prompt("other", text=other)]
    assert checked(register, asked, tests=()).worst() == {"copy": "invalid"}


def test_thai_words_that_differ_in_a_vowel_mark_are_not_the_same_wording(register: Path, tmp_path: Path) -> None:
    file = question_file(tmp_path / "thai.jsonl", [prompt("eat", text="กิน")])
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    assert checked(register, [prompt("prevent", text="กัน")], tests=()).overlaps == ()


@pytest.mark.parametrize("between", ["\n", ", ", " ", "; ", ","])
def test_every_page_in_a_list_written_as_text_counts(register: Path, between: str) -> None:
    pages = between.join(["https://example.org/a", REPORT_PAGE, "https://example.org/b"])
    assert checked(register, [prompt("new", sources=pages)]).worst() == {"new": "weaker"}


def test_the_other_pages_of_a_question_joined_from_several_count(register: Path) -> None:
    joined = prompt("new", source_url="https://example.org/a", linked_urls=["https://example.org/b", REPORT_PAGE])
    assert checked(register, [joined]).worst() == {"new": "weaker"}


def test_a_question_may_test_what_it_did_not_build(register: Path, tmp_path: Path) -> None:
    assert webench(
        "record", "--register", register, "--use", "built", "--subject", "stage2.json",
        "--none-because", "copied from the last release",
    ) == 0  # fmt: skip
    report = checked(register, [prompt("light", text=LIGHTHOUSE)], tests=["stage2.json"])
    assert report.worst() == {"light": "harmless"}
    assert exit_code_for_questions(report) == 0


def test_unrelated_questions_match_nothing(register: Path) -> None:
    report = checked(register, [prompt("new", text="Which glaciers feed the Ostrel?")])
    assert report.overlaps == ()


def test_the_worst_verdict_counts(register: Path) -> None:
    page_only = prompt("budget", text="Who drew the harbour map?", source_url=REPORT_PAGE)
    assert checked(register, [page_only]).worst() == {"budget": "invalid"}


def test_testing_something_the_register_knows_no_builder_of_is_refused(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--tests", "method_tabel.json") == 2
    assert "method_tabel.json (it knows: method_table.json)" in capsys.readouterr().err


@pytest.mark.parametrize("empty", ["", ",", " , "])
@pytest.mark.parametrize("flag", ["--questions", "--tests"])
def test_a_flag_that_names_nothing_is_refused_not_dropped(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], flag: str, empty: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("light", text=LIGHTHOUSE)])
    given = {"--questions": str(asked), "--tests": TABLE} | {flag: empty}
    argv = [word for item in given.items() for word in item]
    assert webench("check", "--register", register, *argv) == 2
    assert "names nothing" in capsys.readouterr().err


def test_a_page_too_many_questions_name_is_a_feed(register: Path, tmp_path: Path) -> None:
    feed = "https://example.org/news/latest"
    many = [
        prompt(f"m{i}", text=f"question number{i} about topic{i}", source_url=feed) for i in range(FEED_QUESTIONS + 1)
    ]
    built = question_file(tmp_path / "many.jsonl", many)
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    report = checked(register, [prompt("new", text="Who opened the ferry line?", source_url=feed)])
    assert (report.overlaps, report.feeds) == ((), 1)


def test_copies_of_a_question_do_not_make_its_page_a_feed(register: Path, tmp_path: Path) -> None:
    copies = [
        prompt(f"q{i}-copy{n}", text=f"question number{i} about topic{i}", source_url="https://example.org/a")
        for i in range(FEED_QUESTIONS // 2)
        for n in range(3)
    ]
    built = question_file(tmp_path / "copies.jsonl", copies)
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = prompt("new", text="Who opened the ferry line?", source_url="https://example.org/a")
    assert checked(register, [asked]).worst() == {"new": "weaker"}


def test_two_items_of_one_site_are_not_one_page(register: Path, tmp_path: Path) -> None:
    video = "https://example.org/watch?v="
    built = question_file(tmp_path / "video.jsonl", [prompt("a", text="Who sings?", source_url=f"{video}A&t=3")])
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = [
        prompt("same", text="Why?", source_url=f"{video}A&t=3&utm_source=x"),
        prompt("new", text="How?", source_url=f"{video}B"),
    ]
    assert checked(register, asked).worst() == {"same": "weaker"}


@pytest.mark.parametrize(
    ("page", "other"),
    [
        ("https://example.org/PIIS0140-6736(20)30183-5", "https://example.org/PIIS0140-6736(20)30211-7"),
        ("https://example.org/wiki/Moore's_law", "https://example.org/wiki/Moore's_paradox"),
        ("https://example.org/list[a]one", "https://example.org/list[a]two"),
    ],
)
@pytest.mark.parametrize("written", ["{}", "Report: {}", "['{}', 'https://example.org/b']", "[report]({})"])
def test_pages_whose_addresses_hold_brackets_or_quotes_are_told_apart(
    register: Path, tmp_path: Path, page: str, other: str, written: str
) -> None:
    built = question_file(tmp_path / "pages.jsonl", [prompt("a", text="Who sings?", source_url=page)])
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = [
        prompt("same", text="Why?", sources=written.format(page)),
        prompt("new", text="How?", sources=written.format(other)),
    ]
    assert checked(register, asked).worst() == {"same": "weaker"}


def test_an_address_alone_in_its_field_is_never_cut(register: Path, tmp_path: Path) -> None:
    built = question_file(tmp_path / "pages.jsonl", [prompt("a", text="Who?", source_url="https://example.org/a)one")])
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = [
        prompt("same", text="Why?", sources={"first": ["https://example.org/a)one"]}),
        prompt("new", text="How?", sources={"first": ["https://example.org/a)two"]}),
    ]
    assert checked(register, asked).worst() == {"same": "weaker"}


def test_one_item_of_a_feed_is_a_page_of_its_own(register: Path, tmp_path: Path) -> None:
    feed = "https://example.org/item?id="
    many = [prompt(f"m{i}", text=f"question number{i} on topic{i}", source_url=f"{feed}{i}") for i in range(40)]
    built = question_file(tmp_path / "many.jsonl", many)
    assert webench("record", "--register", register, "--use", "built", "--subject", TABLE, "--questions", built) == 0
    asked = [
        prompt("same", text="Who sings?", source_url=f"{feed}7"),
        prompt("new", text="Why?", source_url=f"{feed}99"),
    ]
    assert checked(register, asked).worst() == {"same": "weaker"}


def test_a_page_is_the_same_with_a_tracking_tag(register: Path) -> None:
    asked = [prompt("new", source_url=f"{REPORT_PAGE}/?utm_source=letter#top")]
    assert checked(register, asked).worst() == {"new": "weaker"}


def test_a_check_says_which_closed_sets_it_compared_with(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    file, register = question_file(tmp_path / "q.jsonl", [prompt("q")]), tmp_path / "register.jsonl"
    argv: list[str | Path] = ["--register", register, "--questions", file]
    assert webench("record", *argv, "--use", "built", "--subject", TABLE) == 0
    assert webench("check", *argv) == 0
    assert "closed sets compared with: none" in capsys.readouterr().out
    assert webench("record", *argv, "--use", "closed", "--subject", "final set") == 0
    assert webench("check", *argv) == 1
    assert "closed sets compared with: final set" in capsys.readouterr().out


def test_questions_that_name_no_page_are_counted_on_both_sides(register: Path) -> None:
    report = checked(register, [prompt("new")])
    assert (report.page_unknown, report.earlier_page_unknown) == (1, 2)


def test_a_suite_given_as_two_runs_counts_each_question_once(register: Path, tmp_path: Path) -> None:
    runs = [run_folder(tmp_path / name, [prompt("a"), prompt("b")], ["a", "b"]) for name in ("one", "two")]
    selection = QuestionSelection(refs=tuple(map(str, runs)), data_sets=ROOT / "data_sets")
    assert len(record_questions(register, selection, use="read", subjects=["x"], repo=ROOT).questions) == 2
    report = check_questions(register, selection)
    assert (report.question_ids, report.page_unknown) == (("a", "b"), 2)


def test_the_register_holds_no_question_text(register: Path) -> None:
    held = register.read_text().lower()
    assert not [word for word in ("lighthouse", "varnholt", "kellmark", "example.org") if word in held]


@pytest.mark.parametrize("damage", ["", '{"use": "clo'])
def test_a_register_with_nothing_or_a_cut_line_passes_no_question(register: Path, tmp_path: Path, damage: str) -> None:
    register.write_text((register.read_text() if damage else "") + damage)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked) == 2
    assert webench("check", "--register", tmp_path / "none.jsonl", "--questions", asked) == 2


def test_a_cut_register_is_not_mended_by_dropping_its_last_use(register: Path, tmp_path: Path) -> None:
    register.write_bytes(cut := register.read_bytes()[:-40])
    asked = question_file(tmp_path / "asked.jsonl", [prompt("free")])
    assert webench("record", "--register", register, "--use", "read", "--subject", "x", "--questions", asked) == 2
    assert register.read_bytes() == cut


def test_a_question_file_given_as_the_register_is_left_alone_and_not_quoted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = question_file(tmp_path / "closed.jsonl", [prompt("budget", text=BUDGET)])
    before = file.read_bytes()
    assert webench("check", "--register", file, "--questions", file) == 2
    assert webench("record", "--register", file, "--use", "read", "--subject", "x", "--questions", file) == 2
    assert file.read_bytes() == before and "Kellmark" not in capsys.readouterr().err
    file.write_text(json.dumps({BUDGET: "library"}) + "\n")
    assert webench("check", "--register", file, "--questions", file) == 2
    assert "Kellmark" not in capsys.readouterr().err


def test_a_check_of_no_question_does_not_pass(register: Path, tmp_path: Path) -> None:
    never_asked = run_folder(tmp_path / "planned", [prompt("budget", text=BUDGET)], [])
    assert webench("check", "--register", register, "--questions", never_asked) == 2


def test_a_run_whose_answers_have_no_question_is_refused(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "mixed", [prompt("free")], ["free", "budget"])
    assert webench("check", "--register", register, "--questions", run) == 2


def test_no_source_is_dropped_because_another_has_questions(register: Path, tmp_path: Path) -> None:
    asked = run_folder(tmp_path / "asked", [prompt("free")], ["free"])
    planned = run_folder(tmp_path / "planned", [prompt("budget", text=BUDGET)], [])
    assert webench("check", "--register", register, "--questions", asked, planned) == 2


def test_a_run_whose_last_response_was_cut_is_refused(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "cut", [prompt("free"), prompt("budget", text=BUDGET)], ["free", "budget"])
    responses = RunFolder(run).responses
    responses.write_bytes(responses.read_bytes()[:-20])
    assert webench("check", "--register", register, "--questions", run) == 2


def test_every_ids_file_counts_and_a_split_may_drop_none_of_them(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("a"), prompt("b", split="pick"), prompt("c")])
    (tmp_path / "one.csv").write_text("id\na\n")
    (tmp_path / "two.csv").write_text("id\nb\n")
    named: list[str | Path] = ["--ids", tmp_path / "one.csv", "--ids", tmp_path / "two.csv"]
    argv: list[str | Path] = ["--register", register, "--questions", asked, *named]
    assert webench("record", *argv, "--use", "read", "--subject", "x") == 0
    assert [question.id for question in read_register(register).uses[-1].questions] == ["a", "b"]
    assert webench("check", *argv, "--split", "pick") == 2


def test_an_ids_file_that_names_none_does_not_pass(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("budget", text=BUDGET)])
    (tmp_path / "ids.csv").write_text("id\n")
    assert webench("check", "--register", register, "--questions", asked, "--ids", tmp_path / "ids.csv") == 2


def test_an_id_no_list_holds_is_refused(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    (tmp_path / "ids.csv").write_text("id\nnew\ntypo\n")
    assert webench("check", "--register", register, "--questions", asked, "--ids", tmp_path / "ids.csv") == 2


def test_a_bad_row_is_named_without_its_text(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "asked.jsonl").write_text(json.dumps({"query": LIGHTHOUSE}) + "\n")
    assert webench("check", "--register", register, "--questions", tmp_path / "asked.jsonl") == 2
    said = capsys.readouterr().err
    assert "asked.jsonl, line 1: not a question (id: Field required)" in said and "lighthouse" not in said


def test_a_dataset_row_or_a_response_that_cannot_be_read_is_not_quoted(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    run = run_folder(tmp_path / "run", [prompt("budget", text=BUDGET)], [])
    RunFolder(run).responses.write_text(json.dumps({"id": "budget", "text": BUDGET}) + "\n")
    dataset = tmp_path / "dataset"
    dataset.mkdir()
    row = json.dumps({"id": "budget", "query": BUDGET, "split": "test"}).encode() + b"\n"
    (dataset / "q.jsonl").write_bytes(row)
    file = f'name = "q.jsonl"\nsha256 = "{sha256_hex(row)}"\nsource = "x"\nlicense = "x"\ntools = ["research"]\n'
    (dataset / "manifest.toml").write_text(f"[[files]]\n{file}")
    for source, reason in ((run, "prompt_id: Field required"), (dataset, "tool: Field required")):
        assert webench("check", "--register", register, "--questions", source) == 2
        said = capsys.readouterr().err
        assert reason in said and "Kellmark" not in said


def test_a_file_that_is_not_utf_8_is_named_as_such(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "asked.jsonl").write_bytes(b'{"id": "q1", "query": "Which h\xf4tel?"}\n')
    assert webench("check", "--register", register, "--questions", tmp_path / "asked.jsonl") == 2
    assert "not UTF-8" in capsys.readouterr().err


def test_every_match_is_written_to_out(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new", text=LIGHTHOUSE_REWORDED), prompt("free")])
    out = tmp_path / "overlap.json"
    argv: list[str | Path] = ["--register", register, "--questions", asked, "--tests", TABLE, "--out", out]
    assert webench("check", *argv) == 1
    report = OverlapReport.model_validate_json(out.read_bytes())
    assert report.question_ids == ("new", "free") and report.worst() == {"new": "invalid"}
    limits = (report.close_likeness, report.similar_likeness, report.feed_questions)
    assert limits == (CLOSE, SIMILAR, FEED_QUESTIONS)


def test_out_never_replaces_what_the_check_reads(register: Path, tmp_path: Path) -> None:
    run = run_folder(tmp_path / "run", [prompt("free")], ["free"])
    (tmp_path / "ids.csv").write_text("id\nfree\n")
    argv: list[str | Path] = ["--register", register, "--questions", run, "--ids", tmp_path / "ids.csv"]
    for out in (register, RunFolder(run).responses, run / "new.json", tmp_path / "ids.csv"):
        before = out.read_bytes() if out.exists() else None
        assert webench("check", *argv, "--out", out) == 2
        assert (out.read_bytes() if out.exists() else None) == before


def test_out_in_another_letter_case_never_replaces_the_register(register: Path, tmp_path: Path) -> None:
    out = tmp_path / register.name.upper()
    if not out.exists():
        pytest.skip("this disk tells letter case apart")
    before = register.read_bytes()
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert register.read_bytes() == before


def test_out_by_another_name_of_the_register_is_refused(register: Path, tmp_path: Path) -> None:
    (out := tmp_path / "linked.jsonl").hardlink_to(register)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert out.samefile(register)


@pytest.mark.parametrize("command", ["record", "check", "uses"])
def test_a_folder_given_as_the_register_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    given: list[str | Path] = [] if command == "uses" else ["--questions", asked]
    use = ["--use", "closed", "--subject", "final"] if command == "record" else []
    assert webench(command, "--register", tmp_path, *given, *use) == 2
    assert f"--register {tmp_path} is a folder" in capsys.readouterr().err


def test_a_folder_given_as_out_is_refused(register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    (out := tmp_path / "reports").mkdir()
    assert webench("check", "--register", register, "--questions", asked, "--out", out) == 2
    assert f"--out {out} is a folder" in capsys.readouterr().err


def test_a_register_inside_the_repo_is_not_recorded_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (repo := tmp_path / "repo").mkdir()
    (elsewhere := tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(elsewhere)
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    use = ["--questions", str(asked), "--use", "closed", "--subject", "final"]
    for given in ("register.jsonl", str(repo / "new" / "register.jsonl")):
        assert cli.run(["questions", "record", "--register", given, *use], root=repo) == 2
        assert "is inside this repo" in capsys.readouterr().err
    assert list(repo.iterdir()) == []


def test_out_never_replaces_a_suite_given_by_name_or_its_files(register: Path, tmp_path: Path) -> None:
    install_v2(data_sets := tmp_path / "data_sets")
    selection = QuestionSelection(refs=("v2-research",), data_sets=data_sets)
    for name in ("suites/v2-research.toml", "webrouter-v2/scale_r21.toml", "webrouter-v2/scale_r21.questions.jsonl"):
        before = (data_sets / name).read_bytes()
        with pytest.raises(ReportOverwritesInput):
            check_questions(register, selection, out=data_sets / name)
        assert (data_sets / name).read_bytes() == before


def test_the_report_names_the_register_it_compared_with(
    register: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A use recorded while the questions load isn't compared with, so its register's hash can't be the report's."""
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    selection = QuestionSelection(refs=(str(asked),), data_sets=ROOT / "data_sets")
    compared = file_sha256(register)

    def read_while_another_use_is_recorded(*args: Any, **kwargs: Any) -> list[Question]:
        append_jsonl(register, QuestionUse(use="closed", subjects=("late",), on=date(2026, 1, 5), none_because="x"))
        return read_questions(*args, **kwargs)

    monkeypatch.setattr(questions_api, "read_questions", read_while_another_use_is_recorded)
    report = check_questions(register, selection)
    assert (report.closed_sets, report.register_sha256) == (("final",), compared)


@pytest.mark.parametrize("command", ["record", "check", "uses"])
def test_a_register_in_s3_is_refused_not_written_to_a_local_folder(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    given = [] if command == "uses" else ["--questions", asked]
    use = ["--use", "closed", "--subject", "final"] if command == "record" else []
    argv = ["questions", command, "--register", "s3://bucket/register.jsonl", *map(str, given), *use]
    assert cli.run(argv, root=tmp_path) == 2
    assert "--register s3://bucket/register.jsonl" in capsys.readouterr().err
    assert [path.name for path in tmp_path.iterdir()] == ["asked.jsonl"]


@pytest.mark.parametrize("given", [["--split", ""], ["--split="], ["--on", ""], ["--ids", ""], ["--note", ""]])
def test_a_record_with_an_empty_flag_is_refused_not_widened(
    register: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str], given: list[str]
) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("a"), prompt("b", split="pick")])
    before = register.read_bytes()
    use = ["--use", "read", "--subject", "x"]
    assert webench("record", "--register", register, "--questions", asked, *use, *given) == 2
    assert f"after {given[0].rstrip('=')} names nothing" in capsys.readouterr().err
    assert register.read_bytes() == before


def test_a_check_with_an_empty_out_or_source_is_refused(register: Path, tmp_path: Path) -> None:
    asked = question_file(tmp_path / "asked.jsonl", [prompt("new")])
    assert webench("check", "--register", register, "--questions", asked, "--out", "") == 2
    assert webench("check", "--register", register, "--questions", asked, "") == 2


def test_other_commands_still_read_one_value_after_a_flag_that_is_a_list_here() -> None:
    settings = Webench(_cli_parse_args=cli.join_lists(["run", "--ids", "ids.csv", "research"]))
    assert settings.run is not None and settings.run.ids == Path("ids.csv")


def test_only_the_named_split_of_a_suite_is_recorded(tmp_path: Path) -> None:
    register = tmp_path / "register.jsonl"
    picked = QuestionSelection(refs=("v2-research",), data_sets=V2_ROOT / "data_sets", split="pick")
    record_questions(register, picked, use="read", subjects=["a first look"], repo=ROOT, on=date(2026, 1, 5))
    (use,) = read_register(register).uses
    rows = [*v2_rows("scale_r21"), *v2_rows("scale_r22")]
    assert [question.id for question in use.questions] == [row["id"] for row in rows if row["split"] == "pick"]
    assert use.on == date(2026, 1, 5)


def test_uses_lists_what_was_recorded(register: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert webench("uses", "--register", register) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split("  ", 1)[1] for line in lines] == [f"built   {TABLE}: 2 questions", "closed  final: 1 questions"]


@pytest.mark.parametrize(
    "given", [[], ["--use", "tested", "--none-because", "x"], ["--questions", "a.jsonl", "--none-because", "x"]]
)
def test_a_use_needs_its_questions_or_why_there_are_none(tmp_path: Path, given: list[str]) -> None:
    argv: list[str | Path] = [
        "--register",
        tmp_path / "register.jsonl",
        "--subject",
        TABLE,
        *([] if "--use" in given else ["--use", "built"]),
    ]
    assert webench("record", *argv, *given) == 2
    assert not (tmp_path / "register.jsonl").exists()
