"""What a validation folder keeps of tries, failed answers and late ones, and which keys it asks for once only judging
is left."""

from collections.abc import Iterable, Mapping
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn
from tests.judge_fakes import scorer
from tests.test_validation_changes import BOTH_MODELS
from tests.test_validation_commands import request, root, runtime_of
from tests.test_validation_final_failures import (
    CANDIDATE,
    EMPTY_TWICE,
    MODEL,
    OVERLOADED,
    RATE_LIMIT,
    TOO_LONG,
    Hours,
    LateCandidate,
    Scripted,
    Tries,
    a_try,
    full_marks,
    run_stage,
)
from tests.test_validation_late_cost import GPT, SONNET, questions, reported
from tests.test_validation_report import CANDIDATE as SONNET_CANDIDATE
from tests.test_validation_report import SOL
from tests.test_validation_stage_spend import outcome_file
from webench.errors import ModelKeyMissing
from webench.models import AgentConfig, Response, ResponseStatus
from webench.store import RunFolder, read_jsonl
from webench.validation.changes import Change
from webench.validation.commands import validate

__all__ = ["root"]

Used = tuple[float, float]  # dollars, seconds
ONE_TRY: Used = (0.01, 1.0)


def answered(config: AgentConfig, question: str, *tries: Used) -> list[Response]:
    """An ok answer after those tries, of which the last is the answer."""
    statuses: list[ResponseStatus] = [*["our_error"] * (len(tries) - 1), "ok"]  # type: ignore[list-item]
    return [
        agent_response(question, config, steps=[model_turn(dollars, latency_s=seconds)], status=status)
        for status, (dollars, seconds) in zip(statuses, tries, strict=True)
    ]


def test_each_model_and_each_kind_of_question_counts_every_try_as_the_whole_does(tmp_path: Path) -> None:
    thrown_away = {
        (SONNET_CANDIDATE.name, "q1"): (0.03, 4.0),
        (SOL[1].name, "q1"): (0.10, 20.0),
        (SOL[0].name, "s1"): (0.05, 9.0),
    }
    responses = [
        response
        for config in BOTH_MODELS
        for question in ("q1", "s1")
        for response in answered(config, question, *filter(None, [thrown_away.get((config.name, question))]), ONE_TRY)
    ]
    made = reported(tmp_path, BOTH_MODELS, questions(1, search=1), (responses, []))

    def used(cost: Change | None, time: Change | None) -> list[float]:
        assert cost is not None and time is not None
        return [side * change.pairs for change in (cost, time) for side in (change.base, change.candidate)]

    assert used(made.cost, made.time) == pytest.approx([0.09, 0.17, 13.0, 28.0])
    assert {group.name: used(group.cost, group.time) for group in made.groups} == {
        SONNET: pytest.approx([0.02, 0.05, 2.0, 6.0]),
        GPT: pytest.approx([0.07, 0.12, 11.0, 22.0]),
        "research": pytest.approx([0.02, 0.15, 2.0, 26.0]),
        "search": pytest.approx([0.07, 0.02, 11.0, 2.0]),
    }


ANSWERED = a_try((2.0, 0.01), text="An answer.")


@pytest.mark.parametrize(
    ("tries", "statuses"),
    [
        pytest.param((a_try((1.0, 0.01), error=RATE_LIMIT), ANSWERED), ["our_error", "ok"], id="then answered"),
        pytest.param(
            (a_try((1.0, 0.01), error=OVERLOADED), a_try((1.0, 0.01), error=RATE_LIMIT), ANSWERED),
            ["our_error", "our_error", "ok"],
            id="twice, then answered",
        ),
        pytest.param(
            (a_try((1.0, 0.01), error=RATE_LIMIT), a_try((1.0, 0.01), error=TOO_LONG)),
            ["our_error", "vendor_error"],
            id="then failed for good",
        ),
    ],
)
def test_a_try_thrown_away_on_an_error_of_ours_is_stored_as_ours(root: Path, tries: Tries, statuses: list[str]) -> None:
    made = run_stage(root, Scripted({CANDIDATE: {"s1": tries}}))
    responses = read_jsonl(RunFolder(made.run_dir).responses, Response)
    assert [r.status for r in responses if (r.vendor_config, r.prompt_id) == (CANDIDATE, "s1")] == statuses


def test_a_stages_failed_count_leaves_out_the_questions_only_a_later_stage_asks(root: Path) -> None:
    """The pilot asks s1 and s2 of search; half asks s3 too."""
    half = run_stage(root, Scripted({CANDIDATE: {"s2": EMPTY_TWICE, "s3": EMPTY_TWICE}}), "half")
    pilot = run_stage(root, Scripted())
    assert (half.failed, pilot.failed) == (2, 1)
    assert (outcome_file(half, "half")["failed"], outcome_file(pilot)["failed"]) == (2, 1)


def test_a_late_answer_is_a_call_of_unknown_cost_in_what_the_stage_spent(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three agent configs answer 8 questions for a cent each, but for the late one. Every verdict has a price."""
    hours = Hours(monkeypatch)
    runtime = runtime_of(
        LateCandidate(hours, ("s1",), after_s=1810.0),
        scorer=lambda env, policy: scorer(full_marks(), policy=policy, price=lambda model, *tokens: 0.02),
        clock=hours,
    )
    made = validate(root, request(root, models=[MODEL]), {}, runtime)
    assert (made.answered, made.failed) == (23, 1)
    assert made.spend.answers_usd == pytest.approx(0.23)
    assert made.spend.unknown == 1
    assert outcome_file(made)["spend"]["unknown"] == 1


def without_model_keys(models: Iterable[str], env: Mapping[str, str]) -> list[str]:
    return [f"KEY_OF_{model}" for model in models]


def test_validate_needs_no_models_key_when_only_judging_is_left(root: Path) -> None:
    run_stage(root, Scripted(), judge=False)
    workers = Scripted()
    runtime = runtime_of(workers, full_marks(), missing_model_keys=without_model_keys)
    judged = validate(root, request(root, models=[MODEL]), {}, runtime)
    assert (judged.scored, judged.unscored, judged.answered) == (24, 0, 0)
    assert workers.sessions == {}
    with pytest.raises(ModelKeyMissing, match=f"KEY_OF_{MODEL}"):
        validate(root, request(root, stage="half", models=[MODEL]), {}, runtime)
