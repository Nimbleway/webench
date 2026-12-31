"""`webench judge-check calibrate` refuses to compare two versions whose files differ only in their name and their
description: every judge call would be the same for both. Each version is run on the models its own file names, so a
copy that names another model is compared. Offline: placeholder keys, no connection."""

from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import FakeClock
from tests.test_judge_calibrate import World
from tests.test_judge_calibrate_messages import ONE_WORD, Change, no_network
from tests.test_judge_calibrate_no_dead_end import KEYS, MADE, SHIPPED, ship
from webench import api
from webench.api import CalibrateRequest, Runtime
from webench.errors import InvalidCalibration


def _new_description(data: dict[str, Any]) -> None:
    data["description"] = "A second version, with stricter prompts."


def _other_models(**models: str) -> Change:
    """The file names these models for these roles, and the shipped version's for the others."""
    return lambda data: data["reference_models"].update(models)


def _new_description_and(change: Change) -> Change:
    def both(data: dict[str, Any]) -> None:
        _new_description(data)
        change(data)

    return both


OTHER_JUDGE_AND_VERIFIER = _other_models(judge="litellm:maker/other-model", verifier="valar:maker/other-model")


def _planned_answers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Change) -> int:
    """The answers a dry run would judge for the shipped version against a copy of its file with ``change``."""
    ship(monkeypatch, tmp_path, change)
    w = World(tmp_path / "world")
    w.kind("number", 20, 20, 30)
    w.config.update(reference=SHIPPED, candidates=[MADE])
    w.write()
    attempts = no_network(monkeypatch)
    keys = dict.fromkeys(KEYS, "placeholder")
    try:
        request = CalibrateRequest(config=w.config_path)
        return api.plan_judge_check(w.root, request, keys, runtime=Runtime(clock=FakeClock())).judge_calls
    finally:
        assert attempts == []


def test_a_copy_that_changes_only_its_name_and_description_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(InvalidCalibration) as caught:
        _planned_answers(tmp_path, monkeypatch, _new_description)
    assert SHIPPED in str(caught.value) and MADE in str(caught.value)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(_other_models(judge="valar:maker/other-model"), id="another judge model"),
        pytest.param(_other_models(verifier="litellm:maker/other-model"), id="another verifier model"),
        pytest.param(OTHER_JUDGE_AND_VERIFIER, id="other models"),
        pytest.param(_new_description_and(OTHER_JUDGE_AND_VERIFIER), id="other models and a new description"),
        pytest.param(_new_description_and(ONE_WORD), id="one prompt word and a new description"),
    ],
)
def test_a_copy_that_changes_a_model_or_a_prompt_is_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: Change
) -> None:
    # 20 pairs of two answers, each scored by both versions.
    assert _planned_answers(tmp_path, monkeypatch, change) == 80
