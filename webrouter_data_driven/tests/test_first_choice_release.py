"""A release's method table file names first choices: what the file may say, and that a router obeys it.

Every row, name and number here is made up.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from web_router import RouteDecision, RouteRequest
from web_router.routing.contract import Candidate

from scripts.release_files import method_entry
from tests.helpers import WireRouter
from webrouter_data_driven import table as table_module
from webrouter_data_driven.constants import DATA_DRIVEN_DATA_DIR, DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.methods import checked_methods, shipped_methods
from webrouter_data_driven.providers import shipped_providers
from webrouter_data_driven.stage2 import shipped_stage2
from webrouter_data_driven.table import shipped_table

LOADERS = (shipped_table, shipped_providers, shipped_methods, shipped_stage2)

FIELDS = ("arm", "method", "provider", "effort", "mode", "cost", "cost_p90", "latency", "quality")
ROWS = (
    ("tavily.search@base", "search", "tavily", None, None, 0.010, None, 2.0, 0.80),
    ("exa.search@base", "search", "exa", None, None, 0.004, None, 1.0, 0.78),
    ("you.search@base", "search", "you", None, None, 0.008, None, 3.0, 0.70),
    ("keenable.search@pro", "search", "keenable", None, "pro", 0.009, None, 2.5, 0.65),
    ("parallel.research@medium", "research", "parallel", "medium", None, 0.025, None, 200.0, 0.85),
    ("nimble.research@high", "research", "nimble", "high", None, 0.50, None, 230.0, 0.88),
    ("you.research@high", "research", "you", "high", None, 0.10, None, 40.0, 0.70),
    ("exa.extract@base", "extract", "exa", None, None, 0.002, None, 1.0, 0.90),
    ("house.search@base", "extract", "tavily", None, None, 0.004, None, 2.0, 0.80),  # an id that misleads
    ("steel.browse@base", "browse", "steel", None, None, 0.07, 0.12, 44.5, 0.75),
)
ONE_PER_METHOD = {
    "search": "you.search@base",
    "research": "you.research@high",
    "extract": "house.search@base",
    "browse": "steel.browse@base",
}

BAD_FIRST: dict[str, tuple[Any, str | None]] = {
    "null": (None, None),
    "false": (False, None),
    "empty-list": ([], None),
    "list-of-pairs": ([["search", "you.search@base"]], None),
    "empty-string": ("", None),
    "string": ("you.search@base", None),
    "method-not-measured": ({"answer": "you.search@base"}, "answer"),
    "method-miswritten": ({"Search": "you.search@base"}, "Search"),
    "second-method-unknown": ({"search": "you.search@base", "live_data": "exa.extract@base"}, "live_data"),
    "arm-of-no-row": ({"search": "you.search@pro"}, "you.search@pro"),
    "candidate-id": ({"search": "search:you"}, "search:you"),
    "second-arm-of-no-row": ({"search": "you.search@base", "research": "acme.research@low"}, "acme.research@low"),
    "arm-is-empty": ({"search": ""}, "search|''"),
    "arm-is-null": ({"extract": None}, "extract|None"),
    "arm-is-a-number": ({"extract": 7}, "extract|7"),
    "arm-is-a-list": ({"extract": ["exa.extract@base"]}, "extract"),
    "arm-is-an-object": ({"extract": {"arm": "exa.extract@base"}}, "extract"),
    "arm-of-another-method": ({"research": "you.search@base"}, "you.search@base"),
    "arm-whose-id-says-this-method": ({"search": "house.search@base"}, "house.search@base"),
    "second-arm-of-another-method": ({"search": "you.search@base", "browse": "exa.extract@base"}, "exa.extract@base"),
}
"""Each ``first`` a method table is refused for, with what the message has to name: nothing when ``first`` itself is
no object. An arm that isn't a string has no id, so its method will do."""
bad_first = pytest.mark.parametrize(("first", "offender"), BAD_FIRST.values(), ids=BAD_FIRST)

DELIVERED = b"""{"measured": "Made-up", "first": {"search": "you.search@base"},
 "rows": [{"arm": "you.search@base", "method": "search", "provider": "you", "quality": 0.7,
   "cost": 0.008, "latency": 3}]}
"""
DELIVERED_SHA256 = "49dae934849b49afd438dc483346a31a255c7142efeb5c0f7b68ec9bb8561e9e"

BuildRouter = Callable[..., WireRouter]


def _row(arm: str) -> dict[str, Any]:
    (values,) = (row for row in ROWS if row[0] == arm)
    return dict(zip(FIELDS, values, strict=True))


def _method_table(**named: Any) -> dict[str, Any]:
    """A method table's file with every made-up row, and ``first`` only when the test gives one."""
    return {"measured": "Made-up", "rows": [_row(str(row[0])) for row in ROWS], **named}


@pytest.fixture
def build_router(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[BuildRouter]:
    """Build a router from a release folder whose method table holds what the test gives it."""
    folder = tmp_path.joinpath(*DATA_DRIVEN_DATA_DIR)
    folder.mkdir(parents=True)
    monkeypatch.setattr(table_module.resources, "files", lambda package: tmp_path)

    def write(name: str, data: dict[str, Any]) -> dict[str, str]:
        content = json.dumps(data).encode()
        (folder / name).write_bytes(content)
        return {"file": name, "sha256": hashlib.sha256(content).hexdigest()}

    def build(**named: Any) -> WireRouter:
        tools = {"features": [], "labels": ["search"], "min_count": 1, "tables": [{"": [1, 1]}]}
        manifest = {
            "schema": 1,
            "version": "9.9.9",
            "tool_table": write("tools.json", tools),
            "method_table": write("methods.json", _method_table(**named)) | {"measured": "Made-up"},
        }
        (folder / DATA_DRIVEN_MANIFEST_FILE).write_text(json.dumps(manifest), encoding="utf-8")
        _forget_releases()
        return WireRouter()

    yield build
    _forget_releases()


def _forget_releases() -> None:
    for loader in LOADERS:
        loader.cache_clear()


def _first_run(decision: RouteDecision) -> str:
    """What the decision runs first: a candidate's id, or the first named provider with the effort it runs at."""
    if decision.attempts:
        return decision.attempts[0]
    method, names = next(iter((decision.providers or {}).items()))
    effort = (decision.params or {}).get(method, {}).get("effort")
    return f"{method}:{names[0]}" + (f"@{effort}" if effort else "")


@pytest.mark.parametrize(
    ("named", "first"),
    [({"first": ONE_PER_METHOD}, ONE_PER_METHOD), ({}, {}), ({"first": {}}, {})],
    ids=["one-per-method", "no-first", "empty-first"],
)
def test_a_method_table_file_gives_its_label_its_rows_and_the_first_choices_it_names(
    named: dict[str, Any], first: dict[str, str]
) -> None:
    table = checked_methods(_method_table(**named))
    assert table.measured == "Made-up"
    assert table.first == first
    read = [
        (row.point.id, row.method, row.provider, row.effort, row.mode, row.cost, row.cost_p90, row.point.p50_s)
        for row in table.rows
    ]
    assert read == [row[:8] for row in ROWS]


@bad_first
def test_a_first_choice_that_names_no_arm_of_its_method_is_refused_by_name(first: Any, offender: str | None) -> None:
    with pytest.raises(ReleaseError, match=offender):
        checked_methods(_method_table(first=first))


@pytest.mark.parametrize("named", [{}, {"first": {"search": "you.search@base"}}], ids=["no-first", "good-first"])
@pytest.mark.parametrize(
    ("row", "offender"),
    [
        (_row("exa.extract@base") | {"arm": "acme.extract@base", "quality": 1.5}, "acme.extract@base"),
        (_row("exa.extract@base") | {"arm": "acme.extract@base", "provider": None}, "acme.extract@base"),
        (_row("exa.extract@base") | {"provider": "acme"}, "exa.extract@base"),
    ],
    ids=["quality-above-1", "no-provider", "arm-named-twice"],
)
def test_a_row_that_is_not_usable_or_repeats_an_arm_is_still_refused(
    row: dict[str, Any], offender: str, named: dict[str, Any]
) -> None:
    data = _method_table(**named)
    data["rows"].append(row)
    with pytest.raises(ReleaseError, match=offender):
        checked_methods(data)


@pytest.mark.parametrize(
    ("first", "call", "named_run", "plain_run"),
    [
        ({"search": "you.search@base"}, {}, "search:you", "search:exa"),
        ({"search": "tavily.search@base"}, {}, "search:tavily", "search:exa"),
        ({"research": "you.research@high"}, {}, "research:you@high", "research:parallel@medium"),
        ({"extract": "house.search@base"}, {"urls": ("https://example.com/p",)}, "extract:tavily", "extract:exa"),
    ],
    ids=["search", "another-search-arm", "research", "extract"],
)
def test_a_router_tries_the_arm_its_release_names_first_and_not_without_the_name(
    build_router: BuildRouter, first: dict[str, str], call: dict[str, Any], named_run: str, plain_run: str
) -> None:
    offered = {(str(row[1]), str(row[2])) for row in ROWS if row[1] != "browse" and row[4] is None}
    request = RouteRequest(
        prompt="who won the 2022 world cup",
        candidates=tuple(Candidate(tool=tool, provider=name) for tool, name in sorted(offered)),  # type: ignore[arg-type]
        deadline_s=1.0,
        pinned_tool=next(iter(first)),  # type: ignore[arg-type]
        **call,
    )
    assert _first_run(build_router(first=first).route(request)) == named_run
    assert _first_run(build_router().route(request)) == plain_run


@bad_first
def test_a_release_with_a_bad_first_choice_fails_to_load(
    build_router: BuildRouter, first: Any, offender: str | None
) -> None:
    with pytest.raises(ReleaseError, match=offender):
        build_router(first=first)


@bad_first
def test_a_delivered_method_table_gets_its_manifest_entry_only_with_a_good_first_choice(
    first: Any, offender: str | None
) -> None:
    with pytest.raises(ReleaseError, match=offender):
        method_entry(json.dumps(_method_table(first=first)).encode())
    entry = {"file": "method_table.json", "sha256": DELIVERED_SHA256, "measured": "Made-up"}
    assert method_entry(DELIVERED) == entry
