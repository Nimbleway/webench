"""The coverage rule the import and the golden tests share: what the fixed requests must reach."""

from __future__ import annotations

import gzip
import json
from typing import Any

from scripts.import_release import GOLDEN
from scripts.release_coverage import uncovered
from webrouter_data_driven.stage2 import shipped_stage2
from webrouter_data_driven.table import shipped_table


def golden() -> list[list[Any]]:
    return [json.loads(line) for line in gzip.decompress(GOLDEN.read_bytes()).decode("utf-8").splitlines()]


def test_a_row_routed_to_a_method_no_release_has_is_a_gap() -> None:
    rows = golden()
    rows[0] = [*rows[0][:5], "answer"]
    assert any("methods outside" in gap for gap in uncovered(rows, shipped_table(), shipped_stage2()))


def test_a_method_no_row_reaches_is_a_gap() -> None:
    rows = [row for row in golden() if row[5] != "browse"]
    assert any("methods ['browse']" in gap for gap in uncovered(rows, shipped_table(), shipped_stage2()))
