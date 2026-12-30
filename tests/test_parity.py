"""The parity check: how a run's server differs from a default installation, and what stops the run."""

import json
import sys
from pathlib import Path

import pytest

from tests.test_validation_commands import request, root, runtime_of  # noqa: F401
from tests.validation_fakes import REPO_ROOT, FakeProbe
from webench.errors import InvalidParityRules, ParityCheckFailed, ServerDiffersFromDefault
from webench.parity.check import default_install, run_probe
from webench.parity.facts import Difference, ProbeAsk, differences
from webench.parity.rules import PARITY_RULES, judged, load_parity_rules
from webench.validation.commands import plan_validation, validate


def test_a_tool_only_one_server_has_is_one_difference() -> None:
    default = {"tool.web_run": "served", "tool.fetch_raw": "served", "tool.fetch_raw.required": "handle"}
    found = differences({"tool.web_run": "served", "setting.MAX": "9"}, default)
    assert [(d.name, d.run, d.default) for d in found] == [
        ("setting.MAX", "9", "none"),
        ("tool.fetch_raw", "none", "served"),
    ]


def test_a_rule_covers_its_difference_at_its_value_only(tmp_path: Path) -> None:
    rules = '[[allowed]]\nrun = "validate"\ndifference = "reply.max_chars"\nvalue = "4000"\nreason = "a test of it"\n'
    (tmp_path / PARITY_RULES).write_text(rules)
    allowed = load_parity_rules(tmp_path / PARITY_RULES, "validate")
    found = [Difference(name="reply.max_chars", run=run, default="8000") for run in ("4000", "2500")]
    assert [each.reason for each in judged("base", found, allowed)] == ["a test of it", None]
    assert load_parity_rules(tmp_path / PARITY_RULES, "harness") == []


@pytest.mark.parametrize("missing", ["value", "reason"])
def test_a_rule_without_its_value_or_reason_is_refused(tmp_path: Path, missing: str) -> None:
    lines = {"run": "validate", "difference": "reply.max_chars", "value": "4000", "reason": "why"}
    kept = "\n".join(f'{name} = "{value}"' for name, value in lines.items() if name != missing)
    (tmp_path / PARITY_RULES).write_text(f"[[allowed]]\n{kept}\n")
    with pytest.raises(InvalidParityRules, match=missing):
        load_parity_rules(tmp_path / PARITY_RULES, "validate")


@pytest.mark.parametrize(
    ("build", "as_users_do"),
    [
        ("webrouter[all]==0.18.0", "webrouter[mcp]==0.18.0"),
        ("webrouter==0.18.0", "webrouter[mcp]==0.18.0"),
        ("webrouter[all] @ file:///a/webrouter-1.whl", "webrouter[mcp] @ file:///a/webrouter-1.whl"),
        ("/src/webrouter[all]", "/src/webrouter[mcp]"),
        ("webrouter-data-driven @ file:///a/b.whl", "webrouter-data-driven @ file:///a/b.whl"),
        ("--with", "--with"),
    ],
)
def test_the_default_installation_is_the_documented_one(build: str, as_users_do: str) -> None:
    assert default_install(build) == as_users_do


def test_validate_reads_each_side_as_it_runs_and_as_a_user_installs_it(root: Path) -> None:  # noqa: F811
    probe = FakeProbe()
    plan = plan_validation(root, request(root), runtime_of(probe=lambda root: probe))
    assert len(probe.asked) == 4 and sum("[mcp]" in " ".join(install) for install, _ in probe.asked) == 2
    assert all(ask == ProbeAsk() for _, ask in probe.asked)
    assert "the candidate changes: router.release" in plan.parity
    assert sum("client.max_calls: 60" in line for line in plan.parity) == 2
    assert sum(line.startswith("providers of ") for line in plan.parity) == 2


@pytest.mark.parametrize("dry", [True, False])
def test_a_difference_the_rules_dont_name_stops_the_run_before_a_question(root: Path, dry: bool) -> None:  # noqa: F811
    runtime = runtime_of(probe=lambda root: FakeProbe({"reply.max_chars": "2500"}))
    with pytest.raises(ServerDiffersFromDefault, match=r"reply.max_chars: 2500 \(default installation: 8000\)"):
        plan_validation(root, request(root), runtime) if dry else validate(root, request(root), {}, runtime)
    assert not (root / "runs").exists()


def test_a_server_planning_with_another_release_is_never_allowed(root: Path) -> None:  # noqa: F811
    runtime = runtime_of(probe=lambda root: FakeProbe({"router.release": "none"}))
    with pytest.raises(ServerDiffersFromDefault, match="names data-driven 0.1.3, but web_run plans with: none"):
        plan_validation(root, request(root), runtime)


def test_a_router_that_ships_off_can_be_turned_on_by_name(root: Path) -> None:  # noqa: F811
    config = root / "agent_configs.toml"
    config.write_text(config.read_text() + '\n[server]\nsettings = { WEB_ROUTER_MCP_ROUTER = "data-driven" }\n')
    on = {"setting.WEB_ROUTER_MCP_ROUTER": "data-driven", "routing.router": '"data-driven"'}
    plan = plan_validation(root, request(root), runtime_of(probe=lambda root: FakeProbe(on)))
    assert sum("setting.WEB_ROUTER_MCP_ROUTER: data-driven" in line for line in plan.parity) == 2
    assert all("opt-in in WebRouter 0.19.0" in line for line in plan.parity if "WEB_ROUTER_MCP_ROUTER" in line)


def test_the_check_is_kept_beside_the_answers_and_noted_before_them(root: Path) -> None:  # noqa: F811
    noted: list[str] = []
    outcome = validate(root, request(root), {}, runtime_of(note=noted.append))
    kept = json.loads((outcome.run_dir / "stages" / "pilot" / "parity.json").read_text())
    assert {each["difference"]["name"] for each in kept["judged"]} >= {"client.max_calls", "client.max_turns"}
    assert len(noted) == len(kept["providers"]) + len(kept["judged"]) + len(kept["candidate_changes"])


def test_our_own_web_tool_reads_no_server_and_says_what_it_is(root: Path) -> None:  # noqa: F811
    probe = FakeProbe()
    plan = plan_validation(root, request(root, web_tool="direct"), runtime_of(probe=lambda root: probe))
    assert probe.asked == [] and all("client.web_tool: direct" in line for line in plan.parity)


def test_the_repos_rules_give_every_reason() -> None:
    for run in ("validate", "harness"):
        assert all(rule.reason for rule in load_parity_rules(REPO_ROOT / PARITY_RULES, run))


def test_a_probe_that_fails_says_why() -> None:
    failing = [sys.executable, "-c", "raise SystemExit('the server stopped')"]
    with pytest.raises(ParityCheckFailed, match="the server stopped"):
        run_probe(failing, ProbeAsk(), {})
