"""A method table that names the arm to try first: how `compare-providers` reads it and `plan-providers` writes it.

Every row, score, price and time here is made up: none is a measurement of the provider it stands next to."""

import json
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from tests.method_table_fakes import CARRIED, ROOT
from tests.method_table_fakes import RESEARCH as RESEARCH_AGAIN
from tests.method_table_fakes import SEARCH as SEARCH_AGAIN
from tests.test_compare_providers import BETWEEN, HIGH, LOW, RULE, _request, _row, _rows, _run, _setting
from tests.test_router_build_method_table import request_files  # noqa: F401  (a fixture)
from webench import api
from webench.cli.__main__ import run as cli
from webench.errors import NoProviderVerdict, UnreadablePreviousTable
from webench.hashing import sha256_hex
from webench.models import Vertical
from webench.router.candidate import Artifact, write_candidate
from webench.router.method_table import METHOD_TABLE_FILE
from webench.router.pick_grid import pick, whole_line
from webench.router.provider_rule import load_provider_rule


@pytest.fixture
def rule_path(tmp_path: Path) -> Path:
    path = tmp_path / "rule.toml"
    path.write_text(RULE)
    return path


# One pick. The named arm is the dearest and slowest row of its tool and never the plain pick, and another row of the
# same provider stands beside it.

BEST = "parallel.search@high"
QUICK, DEEP = "parallel.research@low", "parallel.research@high"
NAMED = {"search": HIGH, "research": DEEP}
ROWS = {
    "search": _rows(
        _row(LOW, 0.40, 0.001, 0.6),
        _row(BETWEEN, 0.50, 0.008, 0.2),
        _row(BEST, 0.63, 0.010, 0.5),
        _row(HIGH, 0.45, 0.020, 0.9),
    ),
    "research": _rows(
        _row(QUICK, 0.60, 0.01, 30.0), _row("parallel.research@medium", 0.55, 0.05, 60.0), _row(DEEP, 0.50, 0.10, 90.0)
    ),
}


def _picked(tool: Vertical, first: str, asked: Mapping[str, Any]) -> str | None:
    row = pick(ROWS[tool], tool, **{"prefer": None, "cap": None, "limit_s": None, **asked}, first=first)
    return None if row is None else row.point.id


@pytest.mark.parametrize(
    ("tool", "asked", "expected"),
    [
        ("search", {}, HIGH),
        ("search", {"prefer": "accurate"}, HIGH),
        ("search", {"limit_s": 0.9}, HIGH),
        ("search", {"limit_s": 0.89}, BEST),
        ("search", {"prefer": "accurate", "limit_s": 0.9}, HIGH),
        ("search", {"prefer": "accurate", "limit_s": 0.89}, BEST),
        ("search", {"limit_s": 0.25}, BETWEEN),
        ("search", {"limit_s": 0.0}, None),
        ("search", {"cap": 1.0}, BEST),
        ("search", {"cap": 0.02}, BEST),
        ("search", {"cap": 0.005}, LOW),
        ("search", {"cap": 0.0}, None),
        ("search", {"cap": 1.0, "limit_s": 0.9}, BEST),
        ("search", {"prefer": "accurate", "cap": 1.0}, BEST),
        ("search", {"prefer": "cheap"}, LOW),
        ("search", {"prefer": "cheap", "limit_s": 0.9}, LOW),
        ("search", {"prefer": "fast"}, BETWEEN),
        ("search", {"prefer": "fast", "limit_s": 0.9}, BETWEEN),
        ("research", {}, DEEP),
        ("research", {"prefer": "accurate", "limit_s": 90.0}, DEEP),
        ("research", {"limit_s": 89.0}, QUICK),
        ("research", {"cap": 1.0}, QUICK),
        ("research", {"prefer": "cheap"}, QUICK),
    ],
)
def test_the_named_arm_is_picked_only_for_the_best_answer_without_a_cost_limit_and_in_time(
    tool: Vertical, asked: dict[str, Any], expected: str | None
) -> None:
    assert _picked(tool, NAMED[tool], asked) == expected


@pytest.mark.parametrize("absent", ["nobody.search@base", "exa.search@medium", DEEP])
@pytest.mark.parametrize(
    ("asked", "plain"),
    [
        ({}, BEST),
        ({"prefer": "accurate"}, BEST),
        ({"limit_s": 0.25}, BETWEEN),
        ({"cap": 0.005}, LOW),
        ({"prefer": "cheap"}, LOW),
    ],
)
def test_a_named_arm_without_a_row_leaves_the_plain_pick(absent: str, asked: dict[str, Any], plain: str) -> None:
    assert _picked("search", absent, asked) == plain


# The whole line. The rule's time limits are 0.5 and 1.0 seconds.


@pytest.mark.parametrize(
    ("points", "seconds", "limits_changed", "word"),
    [
        (70, 1.0, {None, 1.0}, "PASSES"),
        (70, 1.01, {None}, "PASSES"),
        (70, 0.5, {None, 0.5, 1.0}, "PASSES"),
        (50, 1.0, {None, 1.0}, "FAILS"),
    ],
    ids=["better, as slow as a limit", "better, just over a limit", "better, in time for both limits", "worse"],
)
def test_a_new_name_is_judged_on_the_picks_it_changes_and_no_others(
    rule_path: Path, points: float, seconds: float, limits_changed: set[float | None], word: str
) -> None:
    rows = _rows(_row(LOW, 0.60, 0.005, 0.4), _row(BETWEEN, 0.63, 0.010, 0.45), _row(HIGH, 0.55, 0.020, seconds))
    measured = {LOW: _setting(LOW, 60), BETWEEN: _setting(BETWEEN, 60), HIGH: _setting(HIGH, points)}
    line = whole_line(rows, rows, measured, load_provider_rule(rule_path), "search", new_first=HIGH)
    assert line.word == word
    assert {(one.old, one.new) for one in line.changed} == {(LOW, HIGH)}
    assert {(one.cap_usd, one.limit_s) for one in line.changed} == {(None, limit) for limit in limits_changed}
    assert {one.prefer for one in line.changed} <= {None, "accurate"}


def test_the_same_rows_and_the_same_name_change_no_pick(rule_path: Path) -> None:
    rows = _rows(_row(LOW, 0.60, 0.005, 0.4), _row(HIGH, 0.55, 0.020, 0.9))
    measured = {LOW: _setting(LOW, 60), HIGH: _setting(HIGH, 70)}
    rule = load_provider_rule(rule_path)
    line = whole_line(rows, rows, measured, rule, "search", old_first=HIGH, new_first=HIGH)
    assert (line.word, line.changed) == ("NOTHING CHANGES", [])


# Whole run folders. Without a name today's choice is LOW; HIGH is dearer, slower and, by its row, worse.

THREE_ROWS = [_row(LOW, 0.60, 0.005, 0.4), _row(BETWEEN, 0.63, 0.010, 0.5), _row(HIGH, 0.55, 0.020, 0.9)]


def _table(path: Path, rows: Sequence[Mapping[str, Any]], **fields: Any) -> Path:
    path.write_text(json.dumps({"rows": list(rows), **fields}))
    return path


def _candidate(folder: Path, rows: Sequence[Mapping[str, Any]], **fields: Any) -> Path:
    """A candidate folder whose method table holds ``rows`` and ``fields``."""
    folder.mkdir()
    table = _table(folder / METHOD_TABLE_FILE, rows, measured="made up", **fields)
    built = Artifact(
        file=METHOD_TABLE_FILE,
        version="0.0.1",
        trained_at=date(2026, 11, 24),
        inputs={},
        release_sha256="ef" * 32,
        web_router_version="0.20.0",
        webench_commit=None,
        webench_dirty=None,
    )
    digest = sha256_hex(table.read_bytes())
    write_candidate(folder=folder, previous=None, name="method_table", artifact=built, sha256=digest)
    return folder


@pytest.mark.parametrize("label", [{"measured": "made up"}, {}], ids=["labelled", "without the measured label"])
def test_the_arm_todays_table_names_is_todays_choice_and_has_to_be_in_the_run(
    tmp_path: Path, rule_path: Path, label: dict[str, str]
) -> None:
    rows = [*THREE_ROWS, _row(QUICK, 0.60, 0.01, 30.0)]
    table = _table(tmp_path / "previous.json", rows, **label, first={"research": QUICK, "search": HIGH})
    report = api.compare_providers(_request(rule_path, table, _run(tmp_path / "run", {LOW: 60, HIGH: 66})))
    assert (report.today, [one.rival for one in report.rivals]) == (HIGH, [LOW])
    lacks_it = _run(tmp_path / "lacks it", {LOW: 60, BETWEEN: 66})
    with pytest.raises(NoProviderVerdict, match=HIGH):
        api.compare_providers(_request(rule_path, table, lacks_it))


def test_a_named_arm_the_callers_cannot_run_is_not_todays_choice(tmp_path: Path, rule_path: Path) -> None:
    table = _table(tmp_path / "previous.json", THREE_ROWS, measured="made up", first={"search": BETWEEN})
    run = _run(tmp_path / "run", {LOW: 60, BETWEEN: 66})
    assert api.compare_providers(_request(rule_path, table, run)).today == BETWEEN
    rule_path.write_text('without_key = ["tavily"]\n' + RULE)
    assert api.compare_providers(_request(rule_path, table, run)).today == LOW
    no_backend = {**_row(LOW, 0.55, 0.020, 0.9), "arm": "made-up.search@base", "provider": "made-up", "mode": None}
    rows = [*THREE_ROWS, no_backend]
    table = _table(tmp_path / "no backend.json", rows, measured="made up", first={"search": "made-up.search@base"})
    assert api.compare_providers(_request(rule_path, table, run)).today == LOW


def test_a_new_table_is_read_with_the_arm_it_names(tmp_path: Path, rule_path: Path) -> None:
    """Today's table names HIGH. The new one has its rows: naming BETWEEN gains points, naming none loses them."""
    today = _table(tmp_path / "previous.json", THREE_ROWS, measured="made up", first={"search": HIGH})
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66, BETWEEN: 72})
    renamed = _candidate(tmp_path / "renamed", THREE_ROWS, first={"search": BETWEEN})
    nameless = _candidate(tmp_path / "nameless", THREE_ROWS)
    with_name = api.compare_providers(_request(rule_path, today, run, candidate=renamed)).table
    without_name = api.compare_providers(_request(rule_path, today, run, candidate=nameless)).table
    assert with_name is not None and without_name is not None
    assert (with_name.line.word, without_name.line.word) == ("PASSES", "FAILS")
    assert {(one.limit_s, one.old, one.new) for one in with_name.line.changed} == {
        (None, HIGH, BETWEEN),
        (0.5, LOW, BETWEEN),
        (1.0, HIGH, BETWEEN),
    }
    assert {(one.limit_s, one.old, one.new) for one in without_name.line.changed} == {
        (None, HIGH, LOW),
        (1.0, HIGH, LOW),
    }


@pytest.mark.parametrize("place", ["today's table", "a candidate folder"])
@pytest.mark.parametrize(
    "first",
    [
        {"search": "nobody.search@base"},
        {"search": LOW, "research": "nobody.research@base"},
        {"search": "example.extract@base"},
        LOW,
        None,
    ],
    ids=["no row", "no row, for a tool not compared", "another method", "a string", "null"],
)
def test_a_table_whose_first_choice_the_router_would_refuse_is_refused_by_file(
    tmp_path: Path, rule_path: Path, first: Any, place: str
) -> None:
    rows = [*THREE_ROWS, CARRIED]
    run = _run(tmp_path / "run", {LOW: 60, HIGH: 66})
    if place == "today's table":
        refused = _table(tmp_path / "previous.json", rows, measured="made up", first=first)
        request = _request(rule_path, refused, run)
    else:
        today = _table(tmp_path / "previous.json", rows, measured="made up")
        folder = _candidate(tmp_path / "candidate", rows, first=first)
        refused = folder / METHOD_TABLE_FILE
        request = _request(rule_path, today, run, candidate=folder)
    with pytest.raises(UnreadablePreviousTable) as err:
        api.compare_providers(request)
    assert str(refused) in str(err.value)


# The build. The release measures search and research again and carries extract.

CARRIED_ARM, RETIRED_ARM = "example.extract@base", "retired.search@base"
GOLDEN = (ROOT / "tests/data/router/golden_method_table.json").read_bytes()
OTHER_CARRIED = CARRIED | {"arm": "other.extract@base", "provider": "other", "quality": 0.40}
RETIRED = CARRIED | {"arm": RETIRED_ARM, "method": "search", "provider": "retired"}


def test_the_build_keeps_the_named_arm_of_a_carried_tool(request_files: api.BuildMethodTableRequest) -> None:  # noqa: F811
    assert request_files.previous
    _table(request_files.previous, [CARRIED, OTHER_CARRIED], first={"extract": "other.extract@base"})
    built = json.loads(api.build_method_table(ROOT, request_files).file.read_bytes())
    assert built.get("first") == {"extract": "other.extract@base"}
    assert built["rows"][-2:] == [CARRIED, OTHER_CARRIED]


@pytest.mark.parametrize(
    ("first", "kept", "left_out"),
    [
        ({"search": RETIRED_ARM}, {}, [RETIRED_ARM]),
        ({"search": SEARCH_AGAIN}, {}, [SEARCH_AGAIN]),
        (
            {"search": SEARCH_AGAIN, "extract": CARRIED_ARM, "research": RESEARCH_AGAIN},
            {"first": {"extract": CARRIED_ARM}},
            [SEARCH_AGAIN, RESEARCH_AGAIN],
        ),
        ({"extract": CARRIED_ARM}, {"first": {"extract": CARRIED_ARM}}, []),
    ],
    ids=["its row is gone", "its row was measured again", "two of three", "none"],
)
def test_the_build_leaves_out_and_prints_the_named_arms_of_tools_it_measured_again(
    request_files: api.BuildMethodTableRequest,  # noqa: F811
    capsys: pytest.CaptureFixture[str],
    first: dict[str, str],
    kept: dict[str, Any],
    left_out: list[str],
) -> None:
    req = request_files
    assert req.previous
    rows = [CARRIED, RETIRED, _row(SEARCH_AGAIN, 0.7, 0.01, 1.0), _row(RESEARCH_AGAIN, 0.7, 0.01, 1.0)]
    flags = ["--boards", *req.boards, "--out", str(req.out), "--release", str(req.release)]
    said = []
    for names in ({}, {"first": first}):
        _table(req.previous, rows, **names)
        assert cli(["router", "build", "plan-providers", *flags, "--previous", str(req.previous)], ROOT) == 0
        said.append(re.sub("[0-9a-f]{64}", "<sha256>", capsys.readouterr().out))
    without_names, with_names = said
    assert json.loads((req.out / METHOD_TABLE_FILE).read_bytes()) == json.loads(GOLDEN) | kept
    arms = [CARRIED_ARM, RETIRED_ARM, SEARCH_AGAIN, RESEARCH_AGAIN]
    assert [arm for arm in arms if arm in with_names] == left_out
    assert (with_names == without_names) == (not left_out)


@pytest.mark.parametrize("names", [{}, {"first": {}}], ids=["no first", "an empty first"])
def test_a_build_from_a_table_that_names_no_arm_writes_the_golden_bytes(
    request_files: api.BuildMethodTableRequest,  # noqa: F811
    names: dict[str, Any],
) -> None:
    assert request_files.previous
    _table(request_files.previous, [CARRIED], **names)
    assert api.build_method_table(ROOT, request_files).file.read_bytes() == GOLDEN
