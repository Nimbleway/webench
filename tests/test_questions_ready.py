"""``webench questions ready``: one good made-up set, then one planted fault at a time, failing its own check only."""

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from webench.cli import __main__ as cli
from webench.cli import env
from webench.hashing import sha256_hex

ROOT = Path(__file__).resolve().parents[1]
TOWNS = ["Varnholt", "Ostrel", "Kellmark", "Brisk", "Tarnby", "Loxwell", "Undermere", "Pellow", "Quarrin", "Sandvik"]
THINGS = [
    "bridges",
    "libraries",
    "ferries",
    "orchards",
    "tunnels",
    "windmills",
    "theatres",
    "quarries",
    "harbours",
    "chapels",
]
LIMITS = """
[overlap]
refuse = ["id", "same wording", "close wording", "source page"]

[dates]
oldest_days = 30

[difficulty]
hard_below = 0.8
min_hard = 0.3
max_unfound = 0.2

[mix]
points = 0.05
median_words = [3, 20]

[mix.shares]
kind = { list = 0.5, fact = 0.5 }
category = { travel = 0.5, shopping = 0.5 }

[mix.traits.quotes]
pattern = '"'
share = 0.0
points = 0.1
"""
Row = dict[str, Any]
Fault = Callable[[list[Row]], None]


@pytest.fixture(autouse=True)
def _no_key_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})


def _checked(row: Row) -> Row:
    """``row`` as its checker leaves it: with the hash of the question and answer they read."""
    read = json.dumps([row["query"], row["answer"]], ensure_ascii=False)
    return row | {"checked_sha256": sha256_hex(read.encode())}


def good_set() -> list[Row]:
    return [
        _checked(
            {
                "id": f"m{number}",
                "kind": "list" if number % 2 else "fact",
                "category": "travel" if number < 5 else "shopping",
                "query": f"Which {thing} were built around {town} before 1900?",
                "answer": [f"{town} {thing} one", f"{town} {thing} two"],
                "source_url": f"https://example.org/{thing}",
                "written_by": "writer",
                "checked_by": "checker",
                "verdict": "ok",
                "found_share": 0.5 if number < 4 else 1.0,
                "read_on": "2030-01-20",
                "expires": "never",
            }
        )
        for number, (town, thing) in enumerate(zip(TOWNS, THINGS, strict=True))
    ]


class Desk:
    """A folder with a register, the limits and the set, and the command over them."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.register = folder / "register.jsonl"
        (folder / "limits.toml").write_text(LIMITS)
        self.record({"id": "old", "query": "How much did the town of Fernby spend on roads last year?"}, use="tested")

    def rows(self, name: str, rows: list[Row]) -> Path:
        path = self.folder / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    def record(self, row: Row, use: str) -> None:
        earlier = self.rows("earlier.jsonl", [row])
        argv = ["--register", self.register, "--use", use, "--subject", "table", "--questions", earlier]
        assert cli.run(["questions", "record", *map(str, argv)], root=ROOT) == 0

    def ready(self, rows: list[Row], *more: str, use_on: str = "2030-01-31") -> int:
        argv = ["--register", self.register, "--limits", self.folder / "limits.toml", "--use-on", use_on]
        return cli.run(
            ["questions", "ready", "--questions", str(self.rows("set.jsonl", rows)), *map(str, argv), *more], root=ROOT
        )

    def failed(self, rows: list[Row], use_on: str = "2030-01-31") -> set[str]:
        out = self.folder / "ready.json"
        code = self.ready(rows, "--out", str(out), use_on=use_on)
        report = json.loads(out.read_text())
        failed = {check["name"] for check in report["checks"] if not check["passed"]}
        assert len(report["checks"]) == 5
        assert (code, report["passed"]) == ((1, False) if failed else (0, True))
        return failed


@pytest.fixture
def desk(tmp_path: Path) -> Desk:
    return Desk(tmp_path)


def test_a_good_set_is_ready(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    assert desk.failed(good_set()) == set()
    assert "READY: 10 questions" in capsys.readouterr().out


def change(number: int, **fields: object) -> Fault:
    """A change made after the check."""

    def plant(rows: list[Row]) -> None:
        rows[number].update(fields)

    return plant


def rewrite(*numbers: int, **fields: object) -> Fault:
    """A change that was there before the check, so that only what is wrong with it can fail."""

    def plant(rows: list[Row]) -> None:
        for number in numbers:
            rows[number] = _checked(rows[number] | fields)

    return plant


def every(**fields: object) -> Fault:
    return lambda rows: [row.update(fields) for row in rows].clear()


def quoting(rows: list[Row]) -> None:
    for number in range(4):
        rows[number] = _checked(rows[number] | {"query": rows[number]["query"] + ' "1890"'})


def weather_twice(rows: list[Row]) -> None:
    """One taken from each category, so that only the third one is off."""
    for number in (0, 9):
        rows[number].update(category="weather")


def long_winded(rows: list[Row]) -> None:
    for number, row in enumerate(rows):
        rows[number] = _checked(row | {"query": f"{row['query']} Please {'do ' * 15}tell."})


@pytest.mark.parametrize(
    ("plant", "check"),
    [
        pytest.param(rewrite(1, query="Before 1900, which bridges were built around Varnholt?"), "overlap", id="twin"),
        pytest.param(change(1, id="m0"), "overlap", id="one id twice"),
        pytest.param(change(2, checked_by=None), "agreement", id="nobody checked it"),
        pytest.param(change(2, checked_by="writer"), "agreement", id="its writer checked it"),
        pytest.param(change(2, written_by=None), "agreement", id="no writer"),
        pytest.param(change(2, verdict="an item is missing"), "agreement", id="refused"),
        pytest.param(change(2, answer=["a repaired answer"]), "agreement", id="answer changed since"),
        pytest.param(change(2, query="Which ferries were built near Kellmark by 1900?"), "agreement", id="reworded"),
        pytest.param(change(2, checked_sha256=None), "agreement", id="what was checked is unknown"),
        pytest.param(change(4, expires="2030-01-31"), "dates", id="expires on the day of use"),
        pytest.param(change(4, expires=None), "dates", id="no end"),
        pytest.param(change(4, expires="soon"), "dates", id="an end nobody can read"),
        pytest.param(change(4, read_on="2030-01-00"), "dates", id="no such day"),
        pytest.param(change(4, read_on="2029-12-31"), "dates", id="read 31 days before"),
        pytest.param(change(4, read_on="2030-02-01"), "dates", id="read after the use"),
        pytest.param(change(4, read_on=None), "dates", id="never read"),
        pytest.param(rewrite(4, query="Which tunnels near Tarnby have the cheapest toll now?"), "dates", id="moves"),
        pytest.param(every(found_share=1.0), "difficulty", id="all easy"),
        pytest.param(every(found_share=0.0), "difficulty", id="found by nobody"),
        pytest.param(change(5, found_share=None), "difficulty", id="not tried"),
        pytest.param(every(kind="list"), "mix", id="one kind"),
        pytest.param(change(2, category=None), "mix", id="no category"),
        pytest.param(every(category="weather"), "mix", id="a category real use lacks"),
        pytest.param(quoting, "mix", id="quotes"),
        pytest.param(weather_twice, "mix", id="two of a category real use lacks"),
        pytest.param(long_winded, "mix", id="longer than real use"),
    ],
)
def test_each_fault_fails_its_own_check_only(desk: Desk, plant: Fault, check: str) -> None:
    rows = good_set()
    plant(rows)
    assert desk.failed(rows) == {check}


@pytest.mark.parametrize(
    ("earlier", "refused"),
    [
        ({"id": "m0", "query": "What is a tram?"}, True),
        ({"id": "x", "query": "which BRIDGES were built around Varnholt before 1900"}, True),
        ({"id": "x", "query": "What is a tram?", "source_url": "http://www.example.org/bridges/"}, True),
        ({"id": "x", "query": "What is a tram?"}, False),
    ],
)
def test_a_set_that_repeats_an_earlier_use_is_not_ready(desk: Desk, earlier: Row, refused: bool) -> None:
    desk.record(earlier, use="read")
    assert desk.failed(good_set()) == ({"overlap"} if refused else set())


def test_a_shared_page_never_hides_a_wording_the_limits_refuse(desk: Desk) -> None:
    (desk.folder / "limits.toml").write_text(re.sub(r"refuse = .*", 'refuse = ["similar wording"]', LIMITS))
    similar = "Which bridges were built around Oldenport after 1950?"
    desk.record({"id": "x", "query": similar}, use="read")
    assert desk.failed(good_set()) == {"overlap"}
    desk.register.unlink()
    desk.record({"id": "x", "query": similar, "source_url": "https://example.org/bridges"}, use="read")
    assert desk.failed(good_set()) == {"overlap"}


def test_a_match_the_limits_allow_still_refuses_a_closed_question(desk: Desk) -> None:
    (desk.folder / "limits.toml").write_text(
        LIMITS.replace('["id", "same wording", "close wording", "source page"]', "[]")
    )
    desk.record({"id": "m0", "query": "What is a tram?"}, use="read")
    assert desk.failed(good_set()) == set()
    desk.record({"id": "m1", "query": "What is a ferry?"}, use="closed")
    assert desk.failed(good_set()) == {"overlap"}


def test_dates_just_inside_the_limits_are_fine(desk: Desk) -> None:
    rows = good_set()
    rewrite(4, query="Which tunnels near Tarnby have the cheapest toll now?")(rows)
    change(4, expires="2030-02-01")(rows)
    change(5, read_on="2030-01-01")(rows)
    change(6, read_on="2030-01-31")(rows)
    assert desk.failed(rows) == set()


def test_a_share_may_miss_by_one_question(desk: Desk) -> None:
    rows = good_set()
    change(0, kind="list")(rows)
    assert desk.failed(rows) == set()
    change(2, kind="list")(rows)
    assert desk.failed(rows) == {"mix"}


def test_no_question_or_answer_is_ever_shown(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    rows = good_set()
    every(verdict="Varnholt is wrong", kind="other", expires=None, found_share=0.0)(rows)
    assert desk.ready(rows, "--out", str(desk.folder / "ready.json")) == 1
    shown = capsys.readouterr().out + (desk.folder / "ready.json").read_text()
    assert "m0" in shown and "NOT READY" in shown
    assert not [word for word in (*TOWNS, *THINGS) if word in shown]


def test_a_set_without_a_question_or_with_a_broken_row_is_refused(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    assert desk.ready([]) == 2
    assert desk.ready([*good_set(), {"id": "m10", "query": "Which Varnholt?", "found_share": "half"}]) == 2
    printed = capsys.readouterr()
    assert "found_share" in printed.err and "Varnholt" not in printed.err


@pytest.mark.parametrize(
    ("good", "bad"),
    [
        ("oldest_days = 30", "oldest_day = 30"),
        ("min_hard = 0.3", "min_hard = 30"),
        ("median_words = [3, 20]", "median_words = [20, 3]"),
        ("fact = 0.5", "fact = 0.6"),
        ("pattern = '\"'", "pattern = '('"),
        ('"source page"', '"same page"'),
        ("[dates]", "[dates"),
    ],
)
def test_limits_that_make_no_sense_are_refused_by_file(
    desk: Desk, capsys: pytest.CaptureFixture[str], good: str, bad: str
) -> None:
    assert good in LIMITS
    (desk.folder / "limits.toml").write_text(LIMITS.replace(good, bad))
    assert desk.ready(good_set()) == 2
    assert "limits.toml" in capsys.readouterr().err


def test_what_the_set_is_about_to_test_is_checked_and_never_left_out_unseen(
    desk: Desk, capsys: pytest.CaptureFixture[str]
) -> None:
    (desk.folder / "limits.toml").write_text(re.sub(r"refuse = .*", "refuse = []", LIMITS))
    desk.record({"id": "m0", "query": "What is a tram?"}, use="built")
    assert desk.ready(good_set()) == 0
    assert desk.ready(good_set(), "--tests", "table") == 1
    assert desk.ready(good_set(), "--tests", "tabel") == 2
    assert desk.ready(good_set(), "--tests", "") == 2
    assert "tests" in capsys.readouterr().err


def test_the_report_never_replaces_what_it_was_made_from(desk: Desk) -> None:
    for name in ("limits.toml", "register.jsonl", "set.jsonl"):
        before = (
            desk.rows("set.jsonl", good_set()).read_bytes()
            if name == "set.jsonl"
            else (desk.folder / name).read_bytes()
        )
        assert desk.ready(good_set(), "--out", str(desk.folder / name)) == 2
        assert (desk.folder / name).read_bytes() == before


@pytest.mark.parametrize("flag", ["--register", "--out"])
def test_a_folder_or_an_s3_location_is_no_file_to_read_or_write(
    desk: Desk, capsys: pytest.CaptureFixture[str], flag: str
) -> None:
    for given in (str(desk.folder), "s3://bucket/file.jsonl"):
        assert desk.ready(good_set(), flag, given) == 2
        assert f"{flag} {given}" in capsys.readouterr().err


def test_two_jobs_of_one_set_that_share_their_instructions_are_not_the_same_question(desk: Desk) -> None:
    rules = "Answer as a table with one row per finding, cite every source by name, and leave out what is uncertain."
    rows = good_set()
    for row in rows[:2]:
        row.update(instructions=rules, task=row["query"], query=f"{rules} {row['query']}")
    assert desk.failed([_checked(row) for row in rows]) == set()
    copy = f"{rules.replace('uncertain', 'doubtful')} {rows[0]['task']}"
    rows[1] = {**rows[1], "query": copy, "instructions": None, "task": None}
    assert desk.failed([_checked(row) for row in rows]) == {"overlap"}


def test_a_question_as_the_generator_writes_it_passes_the_checks_of_its_making(desk: Desk) -> None:
    """The file is what `question-generation` writes, byte for byte (its own test holds it to that). ``found_share``
    is added by its `hard` step."""
    written = json.loads((ROOT / "tests/data/generated_question.jsonl").read_text())
    row = written | {"found_share": 0.5, "kind": "fact"}
    assert desk.failed([row], use_on=written["reference_date"]) == set()


def test_a_question_asked_as_of_a_day_needs_no_expiry_but_still_ages(desk: Desk) -> None:
    pinned = [_checked(row | {"query": f"{row['query'][:-1]} at the latest count?"}) for row in good_set()]
    for row in pinned:
        del row["expires"]
    assert desk.failed(pinned) == {"dates"}
    pinned = [row | {"reference_date": "2030-01-20"} for row in pinned]
    assert desk.failed(pinned) == set()
    assert desk.failed(pinned, use_on="2030-03-31") == {"dates"}


def test_a_result_inside_the_repo_is_not_written(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    out = ROOT / "ready-never-written.json"
    assert desk.ready(good_set(), "--out", str(out)) == 2
    assert "is inside this repo" in capsys.readouterr().err and not out.exists()


def test_a_tested_subject_with_a_comma_stays_one(desk: Desk, capsys: pytest.CaptureFixture[str]) -> None:
    assert desk.ready(good_set(), "--tests", "search table, medium") == 2
    assert "which questions built search table, medium (it knows" in capsys.readouterr().err
