"""A stage's spend: its own questions only, every attempt read back from disk, and the cap over all of them."""

import json
from pathlib import Path
from typing import Any

from tests.judge_fakes import FakeJudge, scorer
from tests.test_validation_commands import plan_of, request, root, run, runtime_of
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import Workers
from webench.validation.commands import ValidateOutcome, validate

__all__ = ["root"]


def priced(root: Path, workers: Workers, max_usd: float) -> ValidateOutcome:
    """Every verifier and judge call costs $0.02, so every verdict has a known cost."""
    judged = runtime_of(
        workers, scorer=lambda env, policy: scorer(FakeJudge(), policy=policy, price=lambda model, *tokens: 0.02)
    )
    return validate(root, request(root, max_usd=max_usd), {}, judged)


def outcome_file(outcome: ValidateOutcome, stage: str = "pilot") -> dict[str, Any]:
    return json.loads((outcome.run_dir / "stages" / stage / "outcome.json").read_text())  # type: ignore[no-any-return]


def test_a_stage_writes_its_outcome_with_its_cap_estimate_and_spend(root: Path) -> None:
    outcome = run(root, Workers(cost=0.01))
    written = outcome_file(outcome)
    assert (written["stage"], written["passed"], written["unfinished"], written["max_usd"]) == (
        "pilot",
        True,
        False,
        15.0,
    )
    assert written["spend"]["answers_usd"] == 0.48 and written["estimate_usd"] == outcome.estimate_usd
    assert outcome.estimate_usd == round(8 * 3 * (0.36 + 0.083) + 48 * 0.04, 6)


def test_the_next_attempt_reads_what_the_stage_spent_from_disk(root: Path) -> None:
    first = run(root, Workers(cost=0.01))
    again = plan_of(root, request(root))
    assert (again.answers_to_make, again.spent) == (0, first.spend)


def test_half_pays_only_for_the_questions_it_adds_to_the_pilot(root: Path) -> None:
    run(root, Workers(cost=0.01))
    assert plan_of(root, request(root, "half")).spent.answers_usd == 0
    half = run(root, Workers(cost=0.01), stage="half")
    assert (half.answered, outcome_file(half, "half")["spend"]["answers_usd"]) == (48, 0.48)


def test_a_cap_holds_judging_back_so_every_answer_it_paid_for_is_judged(root: Path) -> None:
    outcome = priced(root, Workers(cost=0.01), max_usd=0.5)
    assert outcome.stopped is not None and "cap" in outcome.stopped and outcome.not_asked
    assert outcome.answered and (outcome.scored, outcome.unscored) == (outcome.answered, 0)
    assert outcome.spend.judging_usd > 0 and outcome.spend.unknown == 0


def test_a_cap_counts_every_attempt_so_running_again_never_resets_it(root: Path) -> None:
    first = priced(root, Workers(cost=0.01), max_usd=0.5)
    second_workers = Workers(cost=0.01)
    second = priced(root, second_workers, max_usd=0.5)
    assert second_workers.asked() == set() and second.answered == 0
    assert second.stopped is not None and "cap" in second.stopped
    assert outcome_file(second)["spend"] == first.spend.model_dump(mode="json")
    raised = priced(root, Workers(cost=0.01), max_usd=15.0)
    assert raised.not_asked == 0 and raised.answered == first.not_asked


def test_the_estimate_is_the_stages_own_questions_on_every_attempt(root: Path) -> None:
    first = priced(root, Workers(cost=0.01), max_usd=0.5)
    second = priced(root, Workers(cost=0.01), max_usd=15.0)
    assert first.estimate_usd == second.estimate_usd == round(8 * 3 * (0.36 + 0.083) + 48 * 0.04, 6)


def test_half_pays_for_a_pilot_question_it_asks_again(root: Path) -> None:
    pilot = run(root, OneQuestionFails(cost=0.01))
    pilot_spend = outcome_file(pilot)["spend"]
    half = run(root, Workers(cost=0.01), stage="half")
    assert half.answered == 48 + 6
    assert outcome_file(half, "half")["spend"]["answers_usd"] == round((48 + 6) * 0.01, 6)
    assert outcome_file(half)["spend"] == pilot_spend


def test_half_on_fewer_models_subtracts_only_what_the_pilot_spent_on_its_configs(root: Path) -> None:
    run(root, Workers(cost=0.01))
    half = run(root, Workers(cost=0.01), stage="half", models=["gpt-6.1-sol"])
    assert outcome_file(half, "half")["spend"]["answers_usd"] == round(half.answered * 0.01, 6)
