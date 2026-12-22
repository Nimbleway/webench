"""``plan_release_run``: the free steps into the folder and the pilot's plan, and the real run that continues it."""

from pathlib import Path

import pytest

from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    snapshot,
    stop_at_the_cap,
    written,
)
from tests.release_run_targets_fakes import RESULTS, StoredOutside, add_an_untrainable_row, planned
from webench.errors import WebenchError

BUILT = ("candidate/candidate.json", "candidate/tool_table.json", "candidate/router_eval.json")


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def assert_nothing_paid_or_uploaded(outside: StoredOutside) -> None:
    assert (outside.started, outside.scorers) == (0, 0)
    assert (outside.store.written, outside.store.deleted) == ([], [])


def test_a_plan_builds_and_scores_the_candidate_and_says_what_the_pilot_would_ask(root: Path) -> None:
    outside = StoredOutside()
    plan = planned(root, outside, results=RESULTS)

    assert (plan.out, plan.baseline) == (root / "out", "0.18.0")
    assert plan.pilot is not None
    assert (plan.pilot.questions, plan.pilot.answers_to_make, plan.pilot.max_usd) == (8, PAIRS, 15.0)
    assert plan.pilot.budget_bound_usd == pytest.approx(10.632)  # 24 answers at 0.36 and 24 at 0.083
    assert (plan.pilot.baseline, plan.pilot.run_dir) == ("0.18.0", root / "out" / "validation")
    assert all((root / "out" / name).is_file() for name in (*BUILT, "release_run.json"))
    assert not (root / "out" / "release_result.json").exists()
    assert_nothing_paid_or_uploaded(outside)


def test_a_plan_says_what_half_and_full_would_ask_under_their_own_caps(root: Path) -> None:
    outside = StoredOutside()
    plan = planned(root, outside, results=RESULTS, max_usd=3.0)
    assert plan.pilot is not None and plan.pilot.max_usd == 3.0
    half, full = plan.later
    assert [(p.questions, p.max_usd, p.run_dir) for p in plan.later] == [
        (16, 80.0, root / "out" / "validation"),
        (16, 260.0, root / "out" / "validation"),
    ]
    assert half.answers_to_make == full.answers_to_make == 3 * 16 * 2
    assert not (root / "out" / "validation").exists()
    assert_nothing_paid_or_uploaded(outside)


def test_a_plan_of_an_unchanged_candidate_has_no_pilot_and_writes_no_result(root: Path) -> None:
    outside = StoredOutside(baseline=golden_baseline())
    plan = planned(root, outside, results=RESULTS)
    assert (plan.baseline, plan.pilot, plan.later) == ("0.18.0", None, [])
    assert all((root / "out" / name).is_file() for name in BUILT)
    assert not (root / "out" / "release_result.json").exists() and outside.wheels.built == []
    assert_nothing_paid_or_uploaded(outside)


def test_a_plan_after_an_incomplete_run_counts_what_is_left_and_keeps_its_result(root: Path) -> None:
    asked = stop_at_the_cap(root)
    before = snapshot(root / "out")
    outside = StoredOutside(day=NEXT_DAY, baseline=ServedBaseline(latest="0.19.0"))
    plan = planned(root, outside, results=RESULTS, max_usd=3.5)
    assert plan.pilot is not None
    assert (plan.baseline, plan.pilot.max_usd) == ("0.18.0", 3.5)
    assert plan.pilot.answers_to_make == PAIRS - len(asked)
    assert snapshot(root / "out") == before
    assert_nothing_paid_or_uploaded(outside)


def test_a_run_the_next_day_continues_from_the_planned_candidate(root: Path) -> None:
    plan = planned(root, StoredOutside())
    assert plan.pilot is not None
    before = snapshot(root / "out")
    second = StoredOutside(day=NEXT_DAY, baseline=ServedBaseline(latest="0.19.0"))
    outcome = attempt(root, second)
    after = snapshot(root / "out")

    assert {name: after[name] for name in before} == before
    assert outcome.result.result == written(root, "release_result.json")["result"] == "passed"
    assert outcome.result.candidate_release == plan.pilot.candidate_release
    assert outcome.result.baseline == "0.18.0" and len(second.asked()) == PAIRS


def test_a_plan_that_fails_uploads_nothing(root: Path) -> None:
    add_an_untrainable_row(root)
    outside = StoredOutside()
    with pytest.raises(WebenchError, match="gamma"):
        planned(root, outside, results=RESULTS)
    assert_nothing_paid_or_uploaded(outside)


def test_a_plan_with_a_pilot_cap_and_no_stage_caps_in_the_release_file_plans_the_pilot_alone(root: Path) -> None:
    release = root / "release.toml"
    release.write_text(release.read_text().split("[validation.max_usd]")[0])
    plan = planned(root, StoredOutside(), results=RESULTS, max_usd=3.0)
    assert plan.pilot is not None and plan.later == []
