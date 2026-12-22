"""Paired comparisons."""

import pytest

from tests.fixtures import SCORER, agent_config, agent_response, config_hash, manifest, prompt, response, verdict
from webench.compare import Scored, compare, compare_pooled, default_pairs, side_pairs
from webench.hashing import agent_config_hash
from webench.models import AgentConfig
from webench.rules import counted_verdicts, final_responses


def test_all_asked_vs_both_scored() -> None:
    a, b = "exa.research@high", "you.research@high"
    ps = [prompt(f"q{i}") for i in range(1, 5)]
    a_resp = [
        response("q1", a),
        response("q2", a),
        response("q3", a, status="vendor_error"),
        response("q4", a, status="vendor_error"),
    ]
    b_resp = [response(p.id, b) for p in ps]
    finals = final_responses(a_resp + b_resp)
    verdicts = counted_verdicts(
        [verdict(r, coverage=9.0) for r in a_resp[:2]] + [verdict(r, coverage=6.0) for r in b_resp], finals, SCORER
    )
    headline = compare(config_hash(a), config_hash(b), Scored(ps, finals, verdicts), pairing="all_asked")
    assert headline.diff.n == 4 and headline.diff.mean_diff == pytest.approx(-0.15)  # a loses: its errors count 0
    second = compare(config_hash(a), config_hash(b), Scored(ps, finals, verdicts), pairing="both_scored")
    assert second.diff.n == 2 and second.diff.mean_diff == pytest.approx(0.3)  # a wins where both were scored


def test_default_pairs() -> None:
    m = manifest(
        "exa.search@low",
        "exa.search@high",
        "exa.research@low",
        "exa.research@medium",
        "exa.research@high",
        "you.research@high",
        "brave.search@base",
    )
    h = config_hash
    assert set(default_pairs(m)) == {
        (h("exa.search@low"), h("exa.search@high")),
        (h("exa.research@low"), h("exa.research@medium")),
        (h("exa.research@low"), h("exa.research@high")),
        (h("exa.research@medium"), h("exa.research@high")),
    }


def by_hash(*configs: AgentConfig) -> dict[str, AgentConfig]:
    return {agent_config_hash(config): config for config in configs}


SONNET = agent_config(side="base"), agent_config(side="candidate")
SOL = agent_config("gpt-6.1-sol", "base"), agent_config("gpt-6.1-sol", "candidate")


def scored(*answered: tuple[AgentConfig, dict[str, float]]) -> Scored:
    """Each config's ok answers, by prompt id, scored at the given 0-10 coverage; over the prompts any has."""
    made = {config: [agent_response(prompt_id, config) for prompt_id in scores] for config, scores in answered}
    finals = final_responses([answer for answers in made.values() for answer in answers])
    verdicts = [verdict(a, coverage=scores[a.prompt_id]) for config, scores in answered for a in made[config]]
    ids = sorted({prompt_id for _, scores in answered for prompt_id in scores})
    return Scored([prompt(prompt_id) for prompt_id in ids], finals, counted_verdicts(verdicts, finals, SCORER))


def test_side_pairs_pair_by_model_and_budget_and_skip_the_ambiguous() -> None:
    base_only = agent_config("gpt-6.2-astra", "base", budget_usd=0.188)
    other_budget = agent_config("gpt-6.2-astra", "candidate", budget_usd=0.5)
    two_candidates = (
        agent_config("o3", "base"),
        agent_config("o3", "candidate"),
        agent_config("o3", "candidate", release="0.2.1"),
    )
    h = agent_config_hash
    assert side_pairs(by_hash(*SOL, *SONNET, base_only, other_budget, *two_candidates)) == [
        (h(SONNET[1]), h(SONNET[0])),
        (h(SOL[1]), h(SOL[0])),
    ]


def test_compare_is_candidate_minus_base() -> None:
    (pair,) = side_pairs(by_hash(*SONNET))
    result = compare(
        *pair,
        scored((SONNET[0], {"q1": 6.0, "q2": 6.0}), (SONNET[1], {"q1": 9.0, "q2": 7.0})),
        pairing="both_scored",
        resamples=4000,
    )
    assert (result.diff.n, result.diff.mean_diff, result.diff.resamples) == pytest.approx((2, 0.2, 4000))


@pytest.mark.parametrize(
    ("answered", "n", "mean_diff"),
    [
        (  # two models with the same prompt ids: four diffs, not two
            [
                (SONNET[0], {"q1": 5.0, "q2": 5.0}),
                (SONNET[1], {"q1": 6.0, "q2": 7.0}),
                (SOL[0], {"q1": 5.0, "q2": 5.0}),
                (SOL[1], {"q1": 9.0, "q2": 4.0}),
            ],
            4,
            (0.1 + 0.2 + 0.4 - 0.1) / 4,
        ),
        (
            [(SONNET[0], {"q1": 5.0, "q2": 5.0}), (SONNET[1], {"q1": 7.0})],
            1,
            0.2,
        ),  # a prompt one side lacks is left out
    ],
)
def test_compare_pooled_takes_every_pair_and_shared_prompt(
    answered: list[tuple[AgentConfig, dict[str, float]]], n: int, mean_diff: float
) -> None:
    pairs = side_pairs(by_hash(*(config for config, _ in answered)))
    pooled = compare_pooled(pairs, scored(*answered), pairing="both_scored", resamples=500)
    assert pooled.pairs == pairs
    assert (pooled.diff.n, pooled.diff.mean_diff, pooled.diff.resamples) == pytest.approx((n, mean_diff, 500))


def test_compare_pooled_of_equal_diffs_is_a_point_and_of_nothing_shared_raises() -> None:
    ids = [f"q{i}" for i in range(1, 6)]
    pooled = compare_pooled(
        side_pairs(by_hash(*SONNET)),
        scored((SONNET[0], dict.fromkeys(ids, 5.0)), (SONNET[1], dict.fromkeys(ids, 8.0))),
        pairing="both_scored",
    )
    assert pooled.diff.ci95 == pytest.approx((0.3, 0.3)) and pooled.diff.significant
    with pytest.raises(ValueError, match="at least one key"):
        compare_pooled(side_pairs(by_hash(*SONNET)), Scored([prompt("q1")], {}, {}), pairing="all_asked")
