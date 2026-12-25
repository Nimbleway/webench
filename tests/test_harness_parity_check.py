"""A harness run compares its WebRouter server with a default installation before anything is asked."""

from pathlib import Path

import pytest

from tests.harness_fakes import KEYS, NIMBLE, FakeAgent, FakeEnvironment, make_root, plan_for
from tests.validation_fakes import checkout
from webench.api.harness_run import PARITY_FILE, HarnessAsked, HarnessRunPlan, ask_harness, plan_harness
from webench.errors import InvalidAgentConfigs, InvalidHarnessSettings, ServerDiffersFromDefault
from webench.harness.arms import HarnessArm
from webench.harness.environment import UvEnvironment
from webench.harness.parity import PER_QUESTION
from webench.parity.check import ParityReport
from webench.validation.config import SideBuild
from webench.validation.environments import CandidateInstall

WEBROUTER = HarnessArm(harness="claude-code", server="webrouter-mcp")
NIMBLE_ONLY = HarnessArm(harness="claude-code", server="webrouter-nimble-only")
CLIENT = {"client.own_web_tools", "client.resources", "client.timeout_s"}


def _agent(plan: HarnessRunPlan) -> FakeAgent:
    return FakeAgent([p.text for p in plan.prompts], server="webrouter")


def _asked(root: Path, plan: HarnessRunPlan, environment: FakeEnvironment) -> HarnessAsked:
    return ask_harness(root, plan, KEYS, run=_agent(plan), environment=environment)


def _named(plan: HarnessRunPlan) -> set[str]:
    report = ParityReport.model_validate_json((plan.folder / PARITY_FILE).read_text())
    return {each.difference.name for each in report.judged}


def test_a_default_run_starts_the_server_with_no_setting_behind_the_proxy(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=1)
    environment = FakeEnvironment()

    _asked(root, plan, environment)

    assert [ask.settings for ask in environment.probed] == [{}]
    proxy = environment.probed[0].proxy
    assert proxy is not None and "webench.harness.proxy" in proxy
    assert _named(plan) == CLIENT


def test_an_unnamed_difference_stops_the_run_before_the_provider_check(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=1)
    agent = _agent(plan)
    environment = FakeEnvironment(of_run={"reply.max_chars": "2500"})

    with pytest.raises(ServerDiffersFromDefault, match="reply.max_chars: 2500"):
        ask_harness(root, plan, KEYS, run=agent, environment=environment)

    assert environment.checks == []
    assert agent.seen == []


def test_a_budget_shows_as_a_named_difference(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    arm = HarnessArm(harness="claude-code", server="webrouter-mcp", time_budget="told")
    told = plan_for(root, WEBROUTER, limit=1).model_copy(update={"arm": arm})
    environment = FakeEnvironment(of_run={"setting.WEB_ROUTER_MCP_TIME_LIMIT_S": "600.0"})

    _asked(root, told, environment)

    report = ParityReport.model_validate_json((told.folder / PARITY_FILE).read_text())
    found = {each.difference.name: each.difference.run for each in report.judged}
    assert found["setting.WEB_ROUTER_MCP_TIME_LIMIT_S"] == PER_QUESTION


def test_the_nimble_only_arm_names_its_provider_limit(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE_ONLY, limit=1)
    _asked(root, plan, FakeEnvironment())
    assert "client.providers" in _named(plan)


def test_nimbles_own_server_is_compared_with_nothing(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, NIMBLE, limit=1)
    environment = FakeEnvironment()
    ask_harness(root, plan, KEYS, run=FakeAgent([p.text for p in plan.prompts]), environment=environment)
    assert environment.probed == []


def test_an_earlier_setup_is_picked_by_name_and_changes_the_config(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    default = plan_for(root, WEBROUTER, limit=1)
    earlier = plan_for(root, WEBROUTER, limit=1, server_setup="planned-methods")

    assert default.settings.webrouter.served == []
    assert earlier.settings.webrouter.served
    assert default.config.harness and earlier.config.harness
    assert default.config.harness.settings_sha256 != earlier.config.harness.settings_sha256
    with pytest.raises(InvalidHarnessSettings, match="planned-methods"):
        plan_for(root, WEBROUTER, limit=1, server_setup="nope")
    with pytest.raises(InvalidAgentConfigs, match="has its own"):
        plan_for(root, NIMBLE_ONLY, limit=1, server_setup="planned-methods")


def test_a_candidate_checkout_can_be_planned_and_installed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = make_root(tmp_path)
    commit = checkout(tmp_path / "wr")[:12]
    build = SideBuild(webrouter=f"git:{commit}", release="0.2.0")
    plan = plan_harness(
        root, model="claude-sonnet-5-5", arm=WEBROUTER, suite="fresh", build=build,
        candidate=CandidateInstall(checkout=tmp_path / "wr"),
        version=lambda harness: "2.1.341 (Claude Code)",
    )  # fmt: skip
    ran: list[tuple[str, ...]] = []
    environment = UvEnvironment(root, {}, plan.candidate)
    monkeypatch.setattr(environment, "_run", lambda command, **_: ran.append(tuple(command)))

    environment.install(build.webrouter, tmp_path / "env")

    assert any(f"{tmp_path / 'wr'}[all]" in part for part in ran[-1])
    assert "--editable" in ran[-1]
