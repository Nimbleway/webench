"""A flagged web call of unknown cost (the proxy's "upstream raised, may be billed", an unpriced job) has no price,
so the flagged_share rule can't weigh it by cost: any such call fails the rule unless it allows every share."""

from pathlib import Path

import pytest

from tests.harness_fakes import checked, harness_answer, outcomes, run_of, server_config
from webench.harness.proxy.server import MAY_BE_BILLED
from webench.harness.rule_kinds import RuleSet
from webench.harness.run import HarnessRun, WebCall


def run_with(tmp_path: Path, name: str, *calls: WebCall) -> HarnessRun:
    run = run_of(tmp_path, name, server_config("nimble-mcp", tag=f".{name}"), [harness_answer("s1")])
    return run.model_copy(update={"calls": list(calls)})


LISTED = WebCall(method="search", latency_s=1.0, cost_usd=4.0)
MAY_BE_BILLED_CALL = WebCall(method="research", latency_s=1.0, cost_usd=None, flagged=True, error=MAY_BE_BILLED)
FREE_STAND_IN = WebCall(method="extract_templates_generate", latency_s=1.0, cost_usd=0.0, flagged=True)


@pytest.mark.parametrize(("allowed", "passed"), [(0.10, False), (1.0, True)])
def test_a_flagged_call_of_unknown_cost_fails_flagged_share_unless_every_share_is_allowed(
    tmp_path: Path, allowed: float, passed: bool
) -> None:
    run = run_with(tmp_path, "unknown", LISTED, MAY_BE_BILLED_CALL)
    rule_set = RuleSet.model_validate(
        {"name": "flagged", "description": "flagged", "rules": [{"kind": "flagged_share", "max": allowed}]}
    )

    [result] = checked(rule_set, [run])

    assert outcomes([result]) == [("flagged_share", run.folder.name, passed)]
    assert "1 flagged call of unknown cost" in result.detail


def test_a_run_without_flagged_calls_passes_flagged_share(tmp_path: Path) -> None:
    run = run_with(tmp_path, "listed", LISTED)
    rule_set = RuleSet.model_validate(
        {"name": "flagged", "description": "flagged", "rules": [{"kind": "flagged_share", "max": 0.0}]}
    )

    assert outcomes(checked(rule_set, [run])) == [("flagged_share", run.folder.name, True)]


def test_a_flagged_stand_in_known_to_cost_nothing_is_not_an_unknown_cost(tmp_path: Path) -> None:
    run = run_with(tmp_path, "free", LISTED, FREE_STAND_IN)
    rule_set = RuleSet.model_validate(
        {"name": "flagged", "description": "flagged", "rules": [{"kind": "flagged_share", "max": 0.10}]}
    )

    [result] = checked(rule_set, [run])

    assert outcomes([result]) == [("flagged_share", run.folder.name, True)]
    assert "unknown cost" not in result.detail
