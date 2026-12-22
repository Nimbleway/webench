"""Statistical tiers: the leader and every config it doesn't beat share a tier."""

from collections.abc import Mapping

import pytest

from tests.fixtures import manifest, prompt, response, verdict
from webench.report import tiers
from webench.report.board import RunData, board_of
from webench.report.tiers import assign_tiers, leader_ahead
from webench.rules import counted_verdicts, final_responses

CLEAR_LEAD = {f"q{i}": 0.9 for i in range(1, 11)}
TRAILING = {f"q{i}": 0.3 + 0.02 * (i % 3) for i in range(1, 11)}
TRAILING_TWIN = {f"q{i}": 0.3 + 0.02 * ((i + 1) % 3) for i in range(1, 11)}


def test_a_clear_leader_is_alone_in_tier_one_and_the_tied_pair_shares_tier_two() -> None:
    per_prompt = {"a": CLEAR_LEAD, "b": TRAILING, "c": TRAILING_TWIN}

    assert assign_tiers(["a", "b", "c"], per_prompt, seed=0) == {"a": 1, "b": 2, "c": 2}


def test_a_config_sharing_fewer_than_two_prompts_with_the_leader_joins_its_tier() -> None:
    per_prompt = {"a": CLEAR_LEAD, "b": {"q1": 0.0}, "c": {"other": 0.0}}

    assert not leader_ahead(CLEAR_LEAD, {"q1": 0.0}, seed=0)
    assert assign_tiers(["a", "b", "c"], per_prompt, seed=0) == {"a": 1, "b": 1, "c": 1}


def test_configs_that_cannot_be_told_apart_are_one_tier() -> None:
    per_prompt = {"a": TRAILING, "b": TRAILING_TWIN, "c": dict(TRAILING)}

    assert assign_tiers(["a", "b", "c"], per_prompt, seed=0) == {"a": 1, "b": 1, "c": 1}


def test_a_leader_is_never_compared_with_itself(monkeypatch: pytest.MonkeyPatch) -> None:
    compared: list[bool] = []

    def tied(leader: Mapping[str, float], other: Mapping[str, float], *, seed: int, resamples: int) -> bool:
        compared.append(leader is other)
        return False

    monkeypatch.setattr(tiers, "leader_ahead", tied)

    assign_tiers(["a", "b", "c"], {"a": TRAILING, "b": TRAILING_TWIN, "c": dict(TRAILING)}, seed=0)

    assert compared == [False, False]


def test_the_same_scores_and_seed_give_the_same_tiers_whatever_the_prompt_order() -> None:
    noisy = {f"q{i}": (0.5 if i % 2 else 0.8) for i in range(1, 9)}
    per_prompt = {"a": CLEAR_LEAD, "b": noisy, "c": TRAILING}
    reversed_order = {name: dict(reversed(list(scores.items()))) for name, scores in per_prompt.items()}

    first = assign_tiers(["a", "b", "c"], per_prompt, seed=7)
    assert assign_tiers(["a", "b", "c"], per_prompt, seed=7) == first
    assert assign_tiers(["a", "b", "c"], reversed_order, seed=7) == first


def test_the_leader_is_ahead_only_when_the_interval_of_its_gap_is_above_zero() -> None:
    assert leader_ahead(CLEAR_LEAD, TRAILING, seed=0)
    assert not leader_ahead(TRAILING, CLEAR_LEAD, seed=0)  # behind is not ahead: only the leader's lead counts


NAMES = ("exa.research@high", "exa.research@low", "parallel.research@low", "you.research@low")


def _run() -> RunData:
    """Ten research prompts: exa@high scores 9; exa@low 5 when it answers but fails on r1-r4 (vendor_error);
    parallel@low 5 everywhere; you@low is never scored."""
    strong, weak, twin, silent = NAMES
    ids = [f"r{i}" for i in range(1, 11)]
    responses = [response(q, strong) for q in ids]
    responses += [response(q, weak, status="vendor_error" if q in ("r1", "r2", "r3", "r4") else "ok") for q in ids]
    responses += [response(q, twin) for q in ids]
    responses += [response(q, silent) for q in ids]
    score = {strong: 9.0, weak: 5.0, twin: 5.0}
    verdicts = [verdict(r, coverage=score[r.vendor_config]) for r in responses if r.vendor_config in score]
    finals = final_responses(responses)
    scorer = "web-evals-v1.0@1.0.0"
    return RunData(
        manifest(*NAMES), [prompt(q) for q in ids], finals, scorer, counted_verdicts(verdicts, finals, scorer)
    )


def test_the_board_tiers_every_scored_config_under_both_pairings_and_sorts_the_unscored_last() -> None:
    """Under all_asked exa@low's four vendor errors count 0, so parallel@low beats it; scored only, they tie."""
    rows = board_of(_run()).tools["research"]

    assert [(r.vendor_config, r.tier, r.tier_both_scored) for r in rows] == [
        ("exa.research@high", 1, 1),
        ("parallel.research@low", 2, 2),
        ("exa.research@low", 3, 2),
        ("you.research@low", None, None),
    ]


def test_the_leader_is_the_higher_unrounded_mean_when_two_means_round_the_same() -> None:
    """Both show 0.5000, but exa@low is ahead on every prompt: led by name, exa@high could never beat it."""
    behind, ahead = "exa.research@high", "exa.research@low"
    ids = [f"r{i}" for i in range(1, 11)]
    responses = [response(q, name) for name in (behind, ahead) for q in ids]
    score = {behind: 5.0, ahead: 5.0004}
    finals = final_responses(responses)
    scorer = "web-evals-v1.0@1.0.0"
    verdicts = counted_verdicts([verdict(r, coverage=score[r.vendor_config]) for r in responses], finals, scorer)
    run = RunData(manifest(behind, ahead), [prompt(q) for q in ids], finals, scorer, verdicts)

    rows = board_of(run).tools["research"]

    assert {r.quality.mean for r in rows if r.quality} == {0.5}
    assert [(r.vendor_config, r.tier, r.tier_both_scored) for r in rows] == [(ahead, 1, 1), (behind, 2, 2)]


def test_an_unscored_board_has_no_tiers() -> None:
    run = _run()
    unscored = RunData(run.manifest, run.prompts, run.finals, None, {})

    assert {(r.tier, r.tier_both_scored) for r in board_of(unscored).tools["research"]} == {(None, None)}
