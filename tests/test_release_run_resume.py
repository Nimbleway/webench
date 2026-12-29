"""The same release run again: what it keeps, what it asks, and which folders and inputs it refuses."""

import json
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    RELEASE,
    HookedWheels,
    Outside,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    snapshot,
    stop_at_the_cap,
    written,
)
from tests.router_fakes import GOLDEN_TRAIN_ROWS, INPUT_FILES, row, write_jsonl, write_manifest
from tests.test_validation_commands import FOUR_PER_TOOL, PICKS, SETTINGS
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import ROWS, FakeWheels, data_sets
from webench.errors import OldRunFolder, WebenchError

BUILT = ("candidate/candidate.json", "candidate/tool_table.json", "candidate/router_eval.json")
BUDGETS = {"claude-sonnet-5-5": 0.36, "gpt-6.1-sol": 0.083}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def tomorrow(**over: Any) -> Outside:
    """The next day, with a newer WebRouter on PyPI."""
    return Outside(**{"day": NEXT_DAY, "baseline": ServedBaseline(latest="0.19.0"), **over})


def test_the_next_days_attempt_keeps_the_candidate_and_asks_only_what_is_left(root: Path) -> None:
    asked_first = stop_at_the_cap(root)
    first, kept = written(root, "release_result.json"), snapshot(root / "out")
    second = tomorrow()
    outcome = attempt(root, second, max_usd=9.0)  # the cap holds every attempt: 0.10 is spent already
    result, now = written(root, "release_result.json"), snapshot(root / "out")

    assert outcome.exit_code == 0 and result["result"] == "passed"
    assert written(root, "candidate/tool_table.json")["trained_at"] == "2027-03-01"
    assert {name: now[name] for name in BUILT} == {name: kept[name] for name in BUILT}
    assert now["release_run.json"][0] == kept["release_run.json"][0]
    assert first["candidate_release"].startswith("0.1.3+")
    assert (result["baseline"], result["candidate_release"]) == ("0.18.0", first["candidate_release"])
    assert set(second.baseline.fetched) <= {"0.18.0"}

    asked = second.asked()
    assert len(asked) == first["not_asked"] == PAIRS - len(asked_first)
    assert not set(asked) & set(asked_first) and len({*asked, *asked_first}) == PAIRS
    assert result["spent_usd"] == pytest.approx(0.01 * PAIRS)  # every attempt's answers
    assert result["budget_bound_usd"] == pytest.approx(sum(BUDGETS[name.split("@")[0]] for name, _ in asked))


def test_a_new_spend_cap_is_accepted_on_resume(root: Path) -> None:
    asked_first = stop_at_the_cap(root)
    second = tomorrow()
    assert attempt(root, second, max_usd=9.0).result.result == "passed"
    assert len(second.asked()) == PAIRS - len(asked_first)


def test_a_run_with_answers_of_ours_continues_with_the_questions_that_have_no_ok_answer(root: Path) -> None:
    assert attempt(root, Outside(workers=OneQuestionFails())).result.result == "incomplete"
    second = tomorrow()
    outcome = attempt(root, second)
    assert outcome.exit_code == 0 and written(root, "release_result.json")["result"] == "passed"
    assert sorted(second.asked()) == [
        ("claude-sonnet-5-5@alone", "s1"),
        ("claude-sonnet-5-5@base", "s1"),
        ("claude-sonnet-5-5@candidate", "s1"),
        ("gpt-6.1-sol@alone", "s1"),
        ("gpt-6.1-sol@base", "s1"),
        ("gpt-6.1-sol@candidate", "s1"),
    ]


def change_agent_configs(root: Path) -> None:
    (root / "agent_configs.toml").write_text(SETTINGS.replace("budget_usd = 0.36", "budget_usd = 0.30"))


def change_dataset(root: Path) -> None:
    rows = [*GOLDEN_TRAIN_ROWS, row("alpha", "search", "What is the capital of Peru?")]
    write_jsonl(root / "data" / "train.jsonl", rows)
    write_manifest(root / "data", [*INPUT_FILES, "test.jsonl"])


def change_release(root: Path) -> None:
    assert "pilot = 15.0" in RELEASE
    (root / "release.toml").write_text(RELEASE.replace("pilot = 15.0", "pilot = 16.0"))


def change_suite(root: Path) -> None:
    data_sets(root, [*PICKS, *FOUR_PER_TOOL, {**ROWS[0], "id": "s5"}])


def change_nothing(root: Path) -> None:
    """The change is in the request."""


def assert_refused(root: Path, names: str, **over: Any) -> None:
    """The command is refused naming the input, makes nothing, and leaves the folder as it was."""
    before, outside = snapshot(root / "out"), tomorrow()
    assert before
    with pytest.raises(WebenchError) as refused:
        attempt(root, outside, **over)
    assert snapshot(root / "out") == before
    assert (outside.started, outside.wheels.built) == (0, [])
    said = str(refused.value).replace(str(root), "").replace("release_run.json", "").lower()
    assert any(name in said for name in names.split("|"))


@pytest.mark.parametrize(
    ("change", "over", "names"),
    [
        (change_agent_configs, {}, "agent_configs"),
        (change_dataset, {}, "dataset|manifest"),
        (change_release, {}, "release"),
        (change_suite, {}, "suite"),
        (change_nothing, {"models": ["gpt-6.1-sol"]}, "models"),
        (change_nothing, {"baseline": "0.17.0"}, "baseline"),
    ],
    ids=["agent-configs", "dataset", "release-file", "suite", "models", "baseline"],
)
def test_an_input_that_changed_since_the_first_attempt_is_refused(
    root: Path, change: Callable[[Path], None], over: dict[str, Any], names: str
) -> None:
    stop_at_the_cap(root)
    change(root)
    assert_refused(root, names, **over)


def test_a_passed_run_is_not_reported_for_a_changed_dataset(root: Path) -> None:
    assert attempt(root, Outside()).result.result == "passed"
    change_dataset(root)
    assert_refused(root, "dataset|manifest")


def test_a_folder_with_other_files_is_refused_and_an_empty_one_is_used(root: Path) -> None:
    out = root / "out"
    out.mkdir()
    (out / "notes.txt").write_text("mine")
    assert_refused(root, "out")
    (out / "notes.txt").unlink()
    assert attempt(root, Outside()).result.result == "passed"


def test_an_out_that_is_a_file_is_refused(root: Path) -> None:
    (root / "out").write_text("mine")
    outside = Outside()
    with pytest.raises(WebenchError):
        attempt(root, outside)
    assert (root / "out").read_text() == "mine" and outside.started == 0


@pytest.mark.parametrize("held_at", ["wheel-build", "worker-start"])
def test_a_folder_another_run_holds_is_refused_and_that_run_finishes(root: Path, held_at: str) -> None:
    second, raised = Outside(), list[BaseException]()
    kept: list[bool] = []

    def run_second() -> None:
        try:
            attempt(root, second)
        except BaseException as error:
            raised.append(error)

    def meanwhile() -> None:
        before = snapshot(root / "out")
        thread = threading.Thread(target=run_second, daemon=True)
        thread.start()
        thread.join(timeout=20)
        kept.append(not thread.is_alive() and snapshot(root / "out") == before)

    first = Outside(wheels=HookedWheels(meanwhile)) if held_at == "wheel-build" else Outside(on_start=meanwhile)
    outcome = attempt(root, first)

    assert kept == [True]
    assert len(raised) == 1 and isinstance(raised[0], WebenchError)
    assert (second.started, second.wheels.built) == (0, [])
    assert outcome.result.result == "passed" and len(first.asked()) == PAIRS


@pytest.mark.parametrize(("verdict", "baseline"), [("passed", ServedBaseline()), ("unchanged", golden_baseline())])
def test_a_finished_run_again_gives_the_same_result_and_does_nothing(
    root: Path, verdict: str, baseline: ServedBaseline
) -> None:
    first = attempt(root, Outside(baseline=baseline))
    assert first.result.result == verdict
    before, again = snapshot(root / "out"), tomorrow()
    outcome = attempt(root, again)
    assert outcome.exit_code == 0 and outcome.result == first.result
    assert (again.started, again.scorers, again.wheels.built) == (0, 0, [])
    assert snapshot(root / "out") == before


def test_a_passed_run_again_gives_the_recorded_result_after_a_later_stage_failed_in_its_folder(root: Path) -> None:
    first = attempt(root, Outside())
    gate = root / "out" / "validation" / "stages" / "pilot" / "gate.json"
    half = {**json.loads(gate.read_bytes()), "stage": "half", "passed": False, "failures": ["half failed"]}
    gate.write_text(json.dumps(half))
    outcome = attempt(root, tomorrow())
    assert outcome.exit_code == 0 and outcome.result == first.result
    assert json.loads(gate.read_bytes()) == half


def test_a_resume_that_raises_leaves_no_earlier_result_and_the_next_one_finishes(root: Path) -> None:
    asked_first = stop_at_the_cap(root)
    candidate_release = written(root, "release_result.json")["candidate_release"]
    broken = tomorrow(wheels=FakeWheels(reports="0.1.3"))
    with pytest.raises(WebenchError):
        attempt(root, broken, cache=root / "new-cache")
    assert len(broken.wheels.built) == 1 and broken.started == 0
    assert not (root / "out" / "release_result.json").exists()

    third = tomorrow()
    outcome = attempt(root, third, cache=root / "new-cache")
    assert outcome.result.result == "passed" and outcome.result.candidate_release == candidate_release
    assert len(third.asked()) == PAIRS - len(asked_first)


def test_a_folder_from_before_validation_stages_is_refused_before_anything_is_touched(root: Path) -> None:
    attempt(root, Outside())
    result_file = root / "out" / "release_result.json"
    old = json.loads(result_file.read_text())
    old.pop("stages")
    result_file.write_text(json.dumps(old))
    with pytest.raises(OldRunFolder, match="before validation stages"):
        attempt(root, Outside())
    assert json.loads(result_file.read_text()) == old
