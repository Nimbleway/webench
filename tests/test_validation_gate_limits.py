"""What the gate and ``webench validate`` make of the limits a release file sets."""

import re
from pathlib import Path
from typing import Any

import pytest

from tests.test_cli import RUN_DIR, VALIDATE, ValidateApi, v3
from tests.test_validation_limits import MEASURES, Measure, change, compared, diff, group, worse
from webench import api as real_api
from webench.cli import commands, env
from webench.validation.gate import GateResult, gate
from webench.validation.limits import LimitResult
from webench.validation.thresholds import Thresholds

LIMITS: dict[str, Any] = {"max_quality_loss": 0.02, "max_cost_rise": 0.02, "max_time_rise": 0.02}
STAGES = pytest.mark.parametrize("stage", ["half", "full"])
PAST_IN_A_GROUP = {"groups": [group(quality=diff(-0.08, -0.03))]}


def unshown(*measures: Measure) -> dict[str, Any]:
    """Parts of a report whose ranges run from within the 0.02 limit to past it."""
    return {name: part for measure in measures for name, part in worse(measure, -0.01, 0.05).items()}


def named(texts: list[str]) -> set[str]:
    return {measure for measure in MEASURES if any(re.search(rf"\b{measure}\b", text.lower()) for text in texts)}


def limits_of(result: GateResult) -> dict[str, str]:
    return {limit.measure: limit.verdict for limit in result.limits}


@pytest.mark.parametrize(
    ("parts", "limits", "passed"),
    [
        pytest.param(
            {"quality": diff(-0.045, -0.025), "cost": change(4.0, 6.0), "time": change(4.0, 6.0), **PAST_IN_A_GROUP},
            LIMITS,
            True,
            id="limits broken",
        ),
        pytest.param({}, {**LIMITS, "min_questions": 5}, True, id="too few questions"),
        pytest.param({"quality": diff(-0.08, -0.06)}, LIMITS, False, id="under the pilot's own floor"),
    ],
)
def test_the_pilot_ignores_the_limits(
    tmp_path: Path, parts: dict[str, Any], limits: dict[str, Any], passed: bool
) -> None:
    result = gate(compared(tmp_path, "pilot", **parts), Thresholds.model_validate(limits))
    assert (result.passed, result.verdict, result.limits) == (passed, "passed" if passed else "failed", [])
    assert bool(result.failures) != passed
    assert named(result.failures + result.notes) == set()


@pytest.mark.parametrize(
    ("parts", "failures", "notes"),
    [
        pytest.param({}, set(), set(), id="all passed"),
        pytest.param(PAST_IN_A_GROUP, {"quality"}, set(), id="quality failed"),
        pytest.param({"cost": change(0.03, 0.08)}, {"cost"}, set(), id="cost failed"),
        pytest.param({"time": change(0.03, 0.08), **unshown("cost")}, {"time"}, {"cost"}, id="time failed, cost not"),
        pytest.param(unshown("quality"), set(), {"quality"}, id="quality not shown"),
        pytest.param(unshown("quality", "cost", "time"), set(), {"quality", "cost", "time"}, id="none shown"),
    ],
)
def test_half_fails_on_a_failed_limit_and_only_notes_one_not_shown(
    tmp_path: Path, parts: dict[str, Any], failures: set[str], notes: set[str]
) -> None:
    result = gate(compared(tmp_path, "half", **parts), Thresholds.model_validate(LIMITS))
    assert (result.passed, result.verdict) == ((False, "failed") if failures else (True, "passed"))
    assert (named(result.failures), named(result.notes)) == (failures, notes)
    assert limits_of(result) == {
        m: "failed" if m in failures else "not_shown" if m in notes else "passed" for m in MEASURES
    }


OVERSPENT = {"max_web_spend_of_budget": 0.05}  # the report's answers spend 0.06 of theirs


@pytest.mark.parametrize(
    ("parts", "thresholds", "verdict", "limits"),
    [
        pytest.param({}, LIMITS, "passed", ("passed", "passed", "passed"), id="all passed"),
        *(
            pytest.param(
                unshown(measure),
                LIMITS,
                "not_shown",
                tuple("not_shown" if measure == m else "passed" for m in MEASURES),
                id=f"{measure} not shown",
            )
            for measure in MEASURES
        ),
        pytest.param({}, {**LIMITS, "min_questions": 5}, "not_shown", ("not_shown",) * 3, id="few questions"),
        pytest.param(PAST_IN_A_GROUP, LIMITS, "failed", ("failed", "passed", "passed"), id="quality failed"),
        pytest.param(
            {**unshown("quality"), "time": change(0.03, 0.08)},
            LIMITS,
            "failed",
            ("not_shown", "passed", "failed"),
            id="quality not shown and time failed",
        ),
        pytest.param(
            unshown("cost"), {**LIMITS, **OVERSPENT}, "failed", ("passed", "not_shown", "passed"), id="overspent too"
        ),
        pytest.param(unshown("quality"), {"max_cost_rise": 0.02}, "passed", (None, "passed", None), id="one limit set"),
    ],
)
def test_full_needs_every_set_limit_passed_and_is_not_shown_only_when_nothing_else_failed(
    tmp_path: Path, parts: dict[str, Any], thresholds: dict[str, Any], verdict: str, limits: tuple[str | None, ...]
) -> None:
    result = gate(compared(tmp_path, "full", **parts), Thresholds.model_validate(thresholds))
    expected = {measure: found for measure, found in zip(MEASURES, limits, strict=True) if found is not None}
    assert (result.passed, result.verdict) == (verdict == "passed", verdict)
    assert bool(result.failures) != result.passed
    assert limits_of(result) == expected
    assert named(result.failures) >= {measure for measure, found in expected.items() if found != "passed"}


OLD_RULE = "wholly below 0"


@STAGES
@pytest.mark.parametrize(
    ("low", "high", "limits", "verdict", "noted"),
    [
        pytest.param(-0.015, -0.005, {"max_quality_loss": 0.02}, "passed", True, id="worse within the limit"),
        pytest.param(-0.015, 0.0, {"max_quality_loss": 0.02}, "passed", False, id="not shown worse"),
        pytest.param(-0.05, -0.0201, {"max_quality_loss": 0.02}, "failed", None, id="worse past the limit"),
        pytest.param(-0.015, -0.005, {}, "failed", False, id="worse, no limit"),
        pytest.param(-0.015, -0.005, {"max_cost_rise": 0.02}, "failed", False, id="worse, only a cost limit"),
        pytest.param(-0.015, 0.0, {}, "passed", False, id="not shown worse, no limit"),
    ],
)
def test_a_quality_limit_replaces_the_rule_against_any_shown_loss_and_notes_the_loss(
    tmp_path: Path, stage: str, low: float, high: float, limits: dict[str, Any], verdict: str, noted: bool | None
) -> None:
    result = gate(compared(tmp_path, stage, quality=diff(low, high)), Thresholds.model_validate(limits))
    assert (result.passed, result.verdict) == (verdict == "passed", verdict)
    by_old_rule = [failure for failure in result.failures if failure.endswith(OLD_RULE)]
    assert len(by_old_rule) == (1 if verdict == "failed" and "max_quality_loss" not in limits else 0)
    assert bool(result.failures) == (verdict == "failed")
    checked = [note for note in result.notes if "not checked" not in note]
    assert noted is None or ("quality" in named(checked)) == noted
    assert set(limits_of(result)) == {setting.split("_")[1] for setting in limits}


@pytest.mark.parametrize(("passed", "failures"), [(True, []), (False, ["half: a reason"])])
def test_a_gate_result_from_before_the_limits_loads(passed: bool, failures: list[str]) -> None:
    thresholds = {"min_answered": 0.95, "min_judged": 0.95, "max_web_spend_of_budget": 1.1, "pilot_min_diff": -0.05}
    earlier = {"stage": "half", "passed": passed, "failures": failures, "thresholds": thresholds, "notes": []}
    loaded = GateResult.model_validate(earlier)
    assert (loaded.passed, loaded.failures, loaded.verdict, loaded.limits) == (passed, failures, None, [])


class LimitsApi(ValidateApi):
    """``ValidateApi`` whose validation ends with ``result``."""

    result: GateResult

    def validate(self, root: Path, req: real_api.ValidateRequest, env: Any) -> real_api.ValidateOutcome:
        outcome = super().validate(root, req, env)
        return outcome.model_copy(
            update={"stage": self.result.stage, "passed": self.result.passed, "gate": self.result, "run_dir": RUN_DIR}
        )


@pytest.fixture
def cli_api(monkeypatch: pytest.MonkeyPatch) -> LimitsApi:
    api = LimitsApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


@pytest.mark.parametrize(
    ("stage", "verdict", "limits", "printed", "code"),
    [
        ("full", "not_shown", ("passed", "not_shown", "passed"), "gate (full): NOT SHOWN", 1),
        ("full", "failed", ("not_shown", "passed", "failed"), "gate (full): FAILED", 1),
        ("full", "passed", ("passed", "passed", "passed"), "gate (full): passed", 0),
        ("half", "passed", ("not_shown", "passed", "not_shown"), "gate (half): passed", 0),
    ],
)
def test_validate_prints_the_gates_verdict_and_each_limits_and_exits_1_unless_passed(
    cli_api: LimitsApi,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    verdict: str,
    limits: tuple[str, ...],
    printed: str,
    code: int,
) -> None:
    results = [
        LimitResult.model_validate(
            {"measure": measure, "verdict": found, "limit": 0.02, "change": 0.01, "ci95": (0.0, 0.03)}
            | ({} if found == "passed" else {"reasons": ["a reason"]})
        )
        for measure, found in zip(MEASURES, limits, strict=True)
    ]
    cli_api.result = GateResult.model_validate(
        {
            "stage": stage,
            "passed": verdict == "passed",
            "failures": [] if verdict == "passed" else ["a failure"],
            "thresholds": Thresholds.model_validate(LIMITS),
            "verdict": verdict,
            "limits": results,
        }
    )
    assert v3(*VALIDATE) == code
    lines = capsys.readouterr().out.splitlines()
    assert printed in lines
    below = lines[lines.index(printed) + 1 :]
    for measure, found in zip(MEASURES, limits, strict=True):
        of_measure = [line for line in below if named([line]) == {measure}]
        assert len(of_measure) == 1 and found.replace("_", " ") in of_measure[0]
