"""The arrival times a provider build copies from its boards into the method table."""

import json
from pathlib import Path

import pytest

from tests.method_table_fakes import RESEARCH, ROOT, SEARCH, board_file, build_request, metric
from webench import api
from webench.errors import MethodTableRefused
from webench.router.method_table import METHOD_TABLE_FILE

TIMES = [*map(float, range(1, 20)), None]
OTHER_SEARCH = "parallel.search@low"


def test_a_boards_arrival_times_become_the_rows(tmp_path: Path) -> None:
    request = build_request(tmp_path)
    board_file(Path(request.boards[0]) / "board.json", "search", [metric(SEARCH, arrivals_s=TIMES)])
    api.build_method_table(ROOT, request)
    rows = {row["arm"]: row for row in json.loads((request.out / METHOD_TABLE_FILE).read_bytes())["rows"]}
    assert rows[SEARCH]["arrivals_s"] == TIMES
    assert "arrivals_s" not in rows[RESEARCH]


def test_arrival_times_on_only_some_of_a_tools_rows_are_refused_naming_the_rest(tmp_path: Path) -> None:
    request = build_request(tmp_path, (RESEARCH, SEARCH, OTHER_SEARCH))
    rows = [metric(SEARCH, arrivals_s=TIMES), metric(OTHER_SEARCH)]
    board_file(Path(request.boards[0]) / "board.json", "search", rows)
    with pytest.raises(MethodTableRefused, match=f"no arrival times for {OTHER_SEARCH}"):
        api.build_method_table(ROOT, request)
    assert not (request.out / METHOD_TABLE_FILE).exists()
