"""The provider check's calls are spend: --max-usd counts the check's submitted calls at their list prices before any
question is asked (one of unknown price apart), and the max_spend_usd rule adds every check kept in a run folder."""

from pathlib import Path

import pytest

from tests.harness_fakes import KEYS, WEBROUTER, FakeAgent, FakeEnvironment, checked, make_root, outcomes, plan_for
from webench.api.harness_run import ask_harness
from webench.harness.providers import ProviderResult
from webench.harness.rule_kinds import RuleSet
from webench.harness.run import load_run

RESEARCH = ProviderResult(
    method="research", provider="parallel", ok=True, note="job accepted", seconds=0.2, list_price_usd=0.6
)
BROWSE = ProviderResult(
    method="browse", provider="browserbase", ok=False, note="RuntimeError", seconds=0.2, known=True, list_price_usd=0.5
)
UNPRICED = ProviderResult(method="search", provider="brave", ok=True, note="1 results", seconds=0.1)
NOT_SERVED = ProviderResult(method="browse", provider="nimble", ok=None, note="n/a", seconds=0.0, list_price_usd=9.0)


def test_the_provider_checks_calls_count_toward_max_usd_before_anything_is_asked(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter")

    asked = ask_harness(
        root,
        plan,
        KEYS,
        run=agent,
        environment=FakeEnvironment(results=[RESEARCH, BROWSE, UNPRICED, NOT_SERVED]),
        max_usd=1.0,
    )

    assert agent.seen == []
    assert asked.tally.spent_usd == pytest.approx(1.1)
    assert asked.tally.stopped is not None
    assert "1 more call has no known cost" in asked.tally.stopped


def test_max_spend_usd_counts_every_provider_check_in_the_run_folder(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    questions = [p.text for p in plan.prompts]
    for asked in (plan_for(root, WEBROUTER, limit=1), plan):
        ask_harness(
            root,
            asked,
            KEYS,
            run=FakeAgent(questions, server="webrouter"),
            environment=FakeEnvironment(results=[RESEARCH, BROWSE, UNPRICED, NOT_SERVED]),
        )
    run = load_run(plan.folder)
    rule_set = RuleSet.model_validate(
        {
            "name": "spend",
            "description": "spend",
            "rules": [{"kind": "max_spend_usd", "max": 2.2, "judge_estimate_usd": 0.0}],
        }
    )

    [result] = checked(rule_set, [run])

    assert run.spend.provider_check_usd == pytest.approx(2.2)
    assert run.spend.provider_check_unknown == 2
    assert outcomes([result]) == [("max_spend_usd", "all runs", False)]
    assert "provider check $2.20" in result.detail
    assert "2 provider check calls of unknown price, counted 0" in result.detail
