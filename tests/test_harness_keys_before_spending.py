"""A paid harness run checks the model key and the server's key before the billed provider check or any question:
a missing one stops it with every missing name."""

from pathlib import Path

import pytest

from tests.harness_fakes import KEYS, NIMBLE, WEBROUTER, FakeAgent, FakeEnvironment, make_root, plan_for
from webench.api.harness_run import ask_harness
from webench.errors import MissingKeys
from webench.harness.arms import HarnessArm

CODEX = HarnessArm(harness="codex", server="nimble-mcp")
NIMBLE_ONLY = HarnessArm(harness="claude-code", server="webrouter-nimble-only")


def without(*names: str) -> dict[str, str]:
    return {name: value for name, value in KEYS.items() if name not in names}


@pytest.mark.parametrize(
    ("arm", "model", "env", "missing"),
    [
        (NIMBLE, "claude-sonnet-5-5", without("ANTHROPIC_API_KEY"), "ANTHROPIC_API_KEY"),
        (CODEX, "gpt-6.2-astra", without("OPENAI_API_KEY"), "OPENAI_API_KEY"),
        (NIMBLE, "claude-sonnet-5-5", without("NIMBLE_API_KEY"), "NIMBLE_API_KEY"),
        (NIMBLE_ONLY, "claude-sonnet-5-5", without("NIMBLE_API_KEY"), "NIMBLE_API_KEY"),
        (WEBROUTER, "claude-sonnet-5-5", without("EXA_API_KEY", "NIMBLE_API_KEY"), "EXA_API_KEY or NIMBLE_API_KEY"),
    ],
    ids=["model key", "codex model key", "nimble key", "nimble-only key", "a webrouter build key"],
)
def test_a_missing_key_stops_the_run_before_the_provider_check(
    tmp_path: Path, arm: HarnessArm, model: str, env: dict[str, str], missing: str
) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, arm, model=model, limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], server="webrouter", codex=arm.harness == "codex")
    environment = FakeEnvironment(key_names=("EXA_API_KEY", "NIMBLE_API_KEY"))

    with pytest.raises(MissingKeys) as refused:
        ask_harness(root, plan, env, run=agent, environment=environment)

    assert refused.value.names == (missing,)
    assert environment.checks == [] and agent.seen == []


def test_a_codex_login_stands_in_for_the_openai_key(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, CODEX, model="gpt-6.2-astra", limit=1)
    agent = FakeAgent([p.text for p in plan.prompts], codex=True)
    auth = tmp_path / "auth.json"
    auth.write_text('{"login": "codex-session"}')

    asked = ask_harness(
        root, plan, without("OPENAI_API_KEY"), run=agent, environment=FakeEnvironment(), codex_auth=auth
    )

    assert asked.tally.answered == 1
