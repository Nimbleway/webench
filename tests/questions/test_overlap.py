"""Which earlier uses of a question ``webench questions check`` finds, and what each does to a result."""

import unicodedata
from pathlib import Path

import pytest

from tests.fixtures import prompt
from tests.questions.helpers import (
    BUDGET,
    LIGHTHOUSE,
    LIGHTHOUSE_REWORDED,
    REPORT_PAGE,
    TABLE,
    checked,
    question_file,
    webench,
)
from webench.api.questions import exit_code_for_questions
from webench.models import Prompt
from webench.questions.matching import FEED_QUESTIONS
from webench.questions.register import Question, registered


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


def closed_among_others(tmp_path: Path, text: str) -> Path:
    """A register that closes ``text`` among enough others for its common words to weigh little."""
    others = [prompt(f"o{i}", text=f"Which is the best tool{i} for a beginner to learn in town{i}?") for i in range(40)]
    file = question_file(tmp_path / "closed.jsonl", [prompt("closed", text=text), *others])
    register = tmp_path / "register.jsonl"
    assert webench("record", "--register", register, "--use", "closed", "--subject", "x", "--questions", file) == 0
    return register


@pytest.mark.parametrize("other", ["C#", "C"])
def test_two_questions_that_differ_in_a_names_symbol_are_not_the_same_question(tmp_path: Path, other: str) -> None:
    text = "Which is the best {} tool for a beginner to learn?"
    register = closed_among_others(tmp_path, text.format("C++"))
    asked = [prompt("other", text=text.format(other)), prompt("copy", text=text.format("c ++"))]
    worst = checked(register, asked, tests=()).worst()
    assert worst["copy"] == "invalid" and worst.get("other") != "invalid"


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Is C++ fast?", "Is C# fast?"),
        ("Is C++ fast?", "Is C fast?"),
        ("Who sold it for $5?", "Who sold it for \u20ac5?"),
        ("Did rents rise by 5%?", "Did rents rise by 5?"),
        ("Which firms have >50 staff?", "Which firms have <50 staff?"),
    ],
)
def test_a_symbol_with_a_meaning_is_part_of_the_wording(one: str, other: str) -> None:
    first, second = (registered(Question(id="q", query=text)) for text in (one, other))
    assert first.wording_sha256 != second.wording_sha256


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("Is C++ fast?", "is  c ++ FAST"),
        ("Who sold it for 5%, and why?", "who sold it for 5 % - and why"),
        ("# Task\n\n> Who runs `Kellmark`?", "Task: who runs **Kellmark**?"),
        ('Who runs R&D at "Kellmark"?', "Who runs R & D at Kellmark?"),
        ("Who runs Kellmark\uff1f", "who runs kellmark"),
    ],
)
def test_case_spacing_and_ordinary_punctuation_are_no_part_of_the_wording(one: str, other: str) -> None:
    first, second = (registered(Question(id="q", query=text)) for text in (one, other))
    assert (first.wording_sha256, first.words) == (second.wording_sha256, second.words)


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


def pages(named: object) -> set[str]:
    return set(registered(Question(id="q", query="Why?", source_url=named)).page_sha256)


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("https://example.org/caf\u00e9/a(b)", "https://example.org/caf%C3%A9/a%28b%29"),
        ("https://example.org/a%c3%a9", "https://example.org/a%C3%A9"),
        ("https://example.org/find?q=new+york", "https://example.org/find?q=new%20york"),
        ("https://example.org/go?to=https://a.org/1", "https://example.org/go?to=https%3A%2F%2Fa.org%2F1"),
        ("https://example.org/a", "https://example.org:443/a"),
        ("http://example.org/a", "http://example.org:80/a"),
        ("https://example.org/a", "HTTPS://WWW.Example.ORG/a"),
    ],
)
def test_one_page_written_two_ways_is_one_page(one: str, other: str) -> None:
    assert pages(one) & pages(other)


@pytest.mark.parametrize(
    "text", ["| {} |", "|{}|Title|", "`{}`", "See {}: it says why.", "{}|https://example.org/b", "**{}**", "Read {}!"]
)
def test_what_follows_an_address_in_a_text_is_no_part_of_it(text: str) -> None:
    assert pages(REPORT_PAGE) <= pages(text.format(REPORT_PAGE))


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ("https://r.example/url?q=https://a.org/1", "https://r.example/url?q=https://b.org/2"),
        ("https://archive.example/2020/https://a.org/1", "https://archive.example/2020/https://b.org/2"),
        ("https://example.org/watch?v=aBc", "https://example.org/watch?v=AbC"),
        ("https://example.org/aBc", "https://example.org/AbC"),
        ("https://example.org/a%2Fb", "https://example.org/a/b"),
        ("https://example.org/f?a=1%26b=2", "https://example.org/f?a=1&b=2"),
        ("https://example.org/f?q=c%2B%2B", "https://example.org/f?q=c++"),
        ("https://example.org/caf%E9", "https://example.org/caf%E8"),
        ("https://example.org/a", "https://example.org:8443/a"),
        ("http://example.org/a", "http://example.org:443/a"),
    ],
)
@pytest.mark.parametrize("written", ["{}", "Report: {}"])
def test_different_pages_stay_different(one: str, other: str, written: str) -> None:
    first, second = pages(written.format(one)), pages(written.format(other))
    assert first and second and not first & second


def test_a_link_that_leads_nowhere_names_only_itself() -> None:
    assert not pages("https://a.example/?to=https://") & pages("https://b.example/?to=https://")


def test_the_page_a_link_leads_to_counts_too() -> None:
    assert pages(f"https://r.example/url?q={REPORT_PAGE}") > pages(REPORT_PAGE)


@pytest.mark.parametrize("target", [REPORT_PAGE, "https%3A%2F%2Fexample.org%2Freports%2Fcoast-1911"])
def test_a_redirect_query_names_its_target_without_its_own_flags(target: str) -> None:
    redirect = f"https://r.example/url?q={target}&sa=D"
    assert pages(REPORT_PAGE) <= pages(redirect)
    assert not pages(f"{REPORT_PAGE}&sa=D") & pages(redirect)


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


def test_questions_that_name_no_page_are_counted_on_both_sides(register: Path) -> None:
    report = checked(register, [prompt("new")])
    assert (report.page_unknown, report.earlier_page_unknown) == (1, 2)
