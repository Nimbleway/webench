"""The gate at full names each limit on quality loss, cost rise and time rise that the release file doesn't set."""

import re
from itertools import combinations
from pathlib import Path
from typing import Any

import pytest

from tests.test_validation_fixed_thresholds import make_repo, set_gate
from tests.test_validation_limits import MEASURES, change, compared, diff
from tests.test_validation_notes_printed import printed_notes, validated
from tests.validation_fakes import Workers
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds

SETTINGS = {"quality": "max_quality_loss", "cost": "max_cost_rise", "time": "max_time_rise"}
"""The release file's setting for each measure's limit."""
LIMIT = 0.3
"""What each limit is set to here, when it is."""
NOTE = re.compile(
    r"[^.:]*\b(quality|cost|time)\b[^.:]* not checked: the release file sets no \[validation\.gate\] (\w+)"
)
SOME_UNSET = [chosen for size in range(len(MEASURES)) for chosen in combinations(MEASURES, size)]


def limits(*measures: str) -> dict[str, float]:
    return {SETTINGS[measure]: LIMIT for measure in measures}


def unchecked(notes: list[str]) -> list[tuple[str, str]]:
    """The measure and the setting of each note on a limit that isn't set, each said as the note on the lift is."""
    found = [NOTE.fullmatch(note) for note in notes if any(setting in note for setting in SETTINGS.values())]
    assert None not in found, notes
    return sorted((note[1], note[2]) for note in found if note)


def all_but(*chosen: str) -> list[tuple[str, str]]:
    """What ``unchecked`` gives when only the limits on the ``chosen`` measures are set."""
    return sorted((measure, setting) for measure, setting in SETTINGS.items() if measure not in chosen)


@pytest.mark.parametrize("chosen", SOME_UNSET, ids=[" and ".join(chosen) or "none" for chosen in SOME_UNSET])
def test_full_notes_each_limit_the_release_file_doesnt_set_once_and_no_other(
    tmp_path: Path, chosen: tuple[str, ...]
) -> None:
    result = gate(compared(tmp_path, "full"), Thresholds.model_validate(limits(*chosen)))
    assert unchecked(result.notes) == all_but(*chosen)
    assert [limit.measure for limit in result.limits] == [measure for measure in MEASURES if measure in chosen]


@pytest.mark.parametrize(
    ("parts", "chosen", "verdict"),
    [
        pytest.param({"cost": change(3.0, 5.0), "time": change(3.0, 5.0)}, ("quality",), "passed", id="passed"),
        pytest.param({"quality": diff(-0.08, -0.03)}, (), "failed", id="failed on a shown loss"),
        pytest.param({"cost": change(3.0, 5.0)}, ("cost",), "failed", id="failed on a set limit"),
        pytest.param({"time": change(0.1, 0.5)}, ("time",), "not_shown", id="a set limit not shown"),
    ],
)
def test_the_notes_on_unset_limits_are_there_whatever_the_verdict_and_dont_change_it(
    tmp_path: Path, parts: dict[str, Any], chosen: tuple[str, ...], verdict: str
) -> None:
    result = gate(compared(tmp_path, "full", **parts), Thresholds.model_validate(limits(*chosen)))
    assert (result.verdict, result.passed) == (verdict, verdict == "passed")
    assert unchecked(result.notes) == all_but(*chosen)


def test_full_with_every_limit_set_notes_none_as_unset(tmp_path: Path) -> None:
    result = gate(compared(tmp_path, "full"), Thresholds.model_validate(limits(*MEASURES)))
    assert result.passed and unchecked(result.notes) == []


@pytest.mark.parametrize("stage", ["pilot", "half"])
def test_before_full_no_unset_limit_is_noted(tmp_path: Path, stage: str) -> None:
    result = gate(compared(tmp_path, stage), Thresholds())
    assert (result.passed, result.notes) == (True, [])


def test_validate_full_keeps_the_notes_on_unset_limits_in_the_gate_file_and_prints_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_repo(tmp_path)
    set_gate(root, f"max_cost_rise = {LIMIT}\n")
    code, stored = validated(root, monkeypatch, "full", Workers())
    assert (code, stored["verdict"]) == (0, "passed")
    assert unchecked(stored["notes"]) == all_but("cost")
    assert printed_notes(capsys.readouterr().out) == stored["notes"]
