"""One release run attempt: the steps' order, the folder they write, and the result and exit code they end in."""

from pathlib import Path
from typing import Any

import pytest

from tests.judge_fakes import FakeJudge
from tests.release_run_fakes import (
    PAIRS,
    RELEASE,
    TEST_ROWS,
    Outside,
    ServedBaseline,
    attempt,
    make_root,
    write_test_rows,
    written,
)
from tests.router_fakes import row
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import Workers
from webench.errors import WebenchError
from webench.hashing import file_sha256

NO_GATE = "\n[validation.gate]\nmin_answered = 0\nmin_judged = 0\n"
BUILT = {"candidate/candidate.json", "candidate/tool_table.json", "candidate/router_eval.json"}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def files(out: Path) -> set[str]:
    return {str(path.relative_to(out)) for path in out.rglob("*") if path.is_file()}


def test_build_eval_and_pilot_run_in_order_into_one_folder(root: Path) -> None:
    before_asking: list[set[str]] = []
    outside = Outside(on_start=lambda: before_asking.append(files(root / "out")))
    outcome = attempt(root, outside)

    assert len(before_asking) == 1 and before_asking[0] >= BUILT | {"release_run.json"}
    assert not before_asking[0] & {
        "release_result.json",
        "validation/stages/pilot/report.json",
        "validation/stages/pilot/gate.json",
    }
    assert files(root / "out") >= BUILT | {
        "release_run.json",
        "release_result.json",
        "validation/stages/pilot/report.json",
        "validation/stages/pilot/gate.json",
    }  # fmt: skip
    assert outcome.out == root / "out"

    table = root / "out" / "candidate" / "tool_table.json"
    assert written(root, "candidate/tool_table.json")["trained_at"] == "2027-03-01"
    assert written(root, "candidate/router_eval.json")["candidate_files"] == {"tool_table.json": file_sha256(table)}
    assert outside.wheels.last_tree()["tool_table.json"] == table.read_bytes()
    assert written(root, "validation/stages/pilot/gate.json")["stage"] == "pilot"
    assert written(root, "validation/stages/pilot/report.json")["questions"] == 8


def test_a_passing_run_exits_0_and_its_result_is_filled_in(root: Path) -> None:
    outside = Outside()
    outcome = attempt(root, outside)
    result = written(root, "release_result.json")

    assert outcome.exit_code == 0 and len(outside.asked()) == PAIRS
    assert result == outcome.result.model_dump(mode="json")
    candidate_release = result.pop("candidate_release")
    assert candidate_release.startswith("0.1.3+")
    assert f'"version": "{candidate_release}"'.encode() in outside.wheels.last_tree()["manifest.json"]
    assert result.pop("spent_usd") == pytest.approx(0.48)  # 48 answers at 0.01
    assert result.pop("budget_bound_usd") == pytest.approx(10.632)  # 24 answers at 0.36 and 24 at 0.083
    assert result == {
        "schema_version": 1,
        "result": "passed",
        "failures": [],
        "stopped": None,
        "lost": 0,
        "not_asked": 0,
        "baseline": "0.18.0",
        "replaced": ["tool_table.json"],
        "kept": ["provider_table.json"],
        "stages": ["pilot"],
    }


@pytest.mark.parametrize(("asked_for", "used", "release"), [(None, "0.19.0", "0.1.4+"), ("0.17.0", "0.17.0", "0.1.2+")])
def test_the_baseline_is_the_one_given_else_the_newest_on_pypi(
    root: Path, asked_for: str | None, used: str, release: str
) -> None:
    outside = Outside(baseline=ServedBaseline(latest="0.19.0"))
    attempt(root, outside, baseline=asked_for)
    result = written(root, "release_result.json")
    assert result["baseline"] == used and result["candidate_release"].startswith(release)
    assert set(outside.baseline.fetched) == {used}


def test_a_failed_gate_with_every_question_answered_is_gate_failed(root: Path) -> None:
    outcome = attempt(root, Outside(workers=OneQuestionFails()))
    result, gate = written(root, "release_result.json"), written(root, "validation/stages/pilot/gate.json")
    assert outcome.exit_code == 1 and result["result"] == "gate_failed"
    assert any("87.5%" in failure for failure in result["failures"]) and result["failures"] == gate["failures"]
    assert (result["lost"], result["not_asked"], result["stopped"]) == (0, 0, None)


@pytest.mark.parametrize(
    ("gate_table", "gate_passes"), [("", False), (NO_GATE, True)], ids=["gate-failed", "gate-passed"]
)
def test_a_run_its_spend_cap_stopped_is_incomplete_whatever_the_gate_said(
    root: Path, gate_table: str, gate_passes: bool
) -> None:
    (root / "release.toml").write_text(RELEASE + gate_table)
    outside = Outside()
    outcome = attempt(root, outside, max_usd=0.10)
    result, gate = written(root, "release_result.json"), written(root, "validation/stages/pilot/gate.json")
    assert gate["passed"] is gate_passes and bool(gate["failures"]) is not gate_passes

    assert outcome.exit_code == 1 and result["result"] == "incomplete"
    assert result["not_asked"] > 0 and result["not_asked"] == PAIRS - len(outside.asked())
    assert "cap" in result["stopped"] and result["failures"] == gate["failures"]
    assert result["spent_usd"] == pytest.approx(0.01 * len(outside.asked()))


def test_a_run_that_lost_answers_is_incomplete(root: Path) -> None:
    (root / "release.toml").write_text(RELEASE + NO_GATE)
    outcome = attempt(root, Outside(workers=Workers(dies_after=3)))
    result = written(root, "release_result.json")
    assert outcome.exit_code == 1 and result["result"] == "incomplete"
    assert result["lost"] > 0 and result["not_asked"] == 0


def test_a_run_whose_judge_stopped_is_incomplete(root: Path) -> None:
    judge = FakeJudge()
    judge.fatal["An answer."] = "no judge model"
    outcome = attempt(root, Outside(judge=judge))
    result = written(root, "release_result.json")
    assert outcome.exit_code == 1 and result["result"] == "incomplete"
    assert "no judge model" in result["stopped"] and (result["lost"], result["not_asked"]) == (0, 0)


def assert_stopped_before_the_pilot(root: Path, outside: Outside) -> None:
    assert (outside.started, outside.wheels.built) == (0, [])
    assert not (root / "out" / "release_result.json").exists()
    assert not (root / "out" / "validation" / "stages" / "pilot" / "report.json").exists()


def test_a_dataset_file_that_isnt_the_one_its_manifest_pins_stops_the_run_at_the_build(root: Path) -> None:
    with (root / "data" / "train.jsonl").open("a") as train:
        train.write("\n")
    outside = Outside()
    with pytest.raises(WebenchError, match="train.jsonl"):
        attempt(root, outside)
    assert not (root / "out" / "candidate" / "router_eval.json").exists()
    assert_stopped_before_the_pilot(root, outside)


def test_a_scoring_error_stops_the_run_before_the_pilot(root: Path) -> None:
    unknown: dict[str, Any] = row("gamma", "search", "Who is gamma?", split="test")
    write_test_rows(root, [*TEST_ROWS, unknown])
    outside = Outside()
    with pytest.raises(WebenchError, match="gamma"):
        attempt(root, outside)
    assert (root / "out" / "candidate" / "tool_table.json").exists()
    assert_stopped_before_the_pilot(root, outside)
