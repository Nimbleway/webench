"""The harness dry run: it bounds what a run may spend and take (the questions, the total of their web budgets or that
web spend is unbounded, the longest time limit), says what the billed provider check does for the arm, and checks the
judge and evidence keys as ``webench agent --dry-run`` does."""

import subprocess
from pathlib import Path
from typing import Any

import pytest
from pydantic_settings import get_subcommand

from tests.harness_fakes import FakeAgent, HarnessApi, harness_command, reference
from tests.v2_root import V2_ROOT
from webench.api.harness_run import plan_harness
from webench.cli.commands import Commands
from webench.cli.settings import AgentRun, Webench
from webench.harness.arms import HarnessArm, time_limit_s
from webench.harness.plan import cli_version
from webench.harness.settings import load_harness_settings
from webench.models import Harness
from webench.validation.config import SideBuild
from webench.vendors.keys import JUDGE_KEYS

ROOT = V2_ROOT
ENV = {**{key: "set-123456789" for key in JUDGE_KEYS}, "ANTHROPIC_API_KEY": "sk-ant-123456789"}
TIMEOUT_S = load_harness_settings(ROOT / "harness_configs.toml").timeout_s


def dry_run_lines(capsys: pytest.CaptureFixture[str], *flags: str) -> list[str]:
    Commands(HarnessApi(FakeAgent(["never asked"])), ROOT, ENV).agent(harness_command(*flags, "--dry-run"))
    return capsys.readouterr().out.splitlines()


def test_the_dry_run_bounds_a_limited_run_by_the_budgets_the_run_asks_with(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The run draws budgets over the whole test split, so every stage gets the same ones: the dry run of a
    ``--limit`` run bounds it by those, not by a draw over its few questions."""
    ref = reference(tmp_path / "ref")
    name = "harness-bound-test-51ab"
    run = plan_harness(
        ROOT,
        model="claude-sonnet-5-5",
        arm=HarnessArm(harness="claude-code", server="nimble-mcp", cost_budget="told", time_budget="told"),
        suite="v2-search",
        build=SideBuild(webrouter="webrouter[all]==0.18.0", release="0.18.0"),
        limit=2,
        name=name,
        budgets_from=ref,
        version=lambda harness: "2.1.341 (Claude Code)",
    )
    total = sum(budget.cost_usd or 0.0 for budget in run.budgets.values())
    longest = max(time_limit_s(budget, run.settings) for budget in run.budgets.values())
    told = ("--cost-budget", "told", "--time-budget", "told")

    lines = dry_run_lines(capsys, *told, "--budgets-from", str(ref), "--name", name)

    assert "2 test questions" in lines
    assert f"web budgets: ${total:.2f} in all" in lines
    assert f"longest time limit: {longest:.0f}s" in lines
    assert "provider check: not needed (nimble-mcp)" in lines


def test_an_arm_without_a_cost_budget_says_its_web_spend_is_unbounded(capsys: pytest.CaptureFixture[str]) -> None:
    lines = dry_run_lines(capsys)

    assert "web spend: unbounded (no cost budget)" in lines
    assert f"longest time limit: {TIMEOUT_S:.0f}s" in lines


def test_a_webrouter_arm_says_the_provider_checks_paid_submissions_are_unknown_offline(
    capsys: pytest.CaptureFixture[str],
) -> None:
    lines = dry_run_lines(capsys, "--arm", "webrouter-mcp")

    (line,) = [line for line in lines if line.startswith("provider check:")]
    assert "runs before asking" in line and "paid submissions: unknown" in line


NO_VALAR = {key: value for key, value in ENV.items() if key != "VALAR_API_KEY"}


FLAGS = ("--name", "harness-judge-keys-test-4b2d", "--dry-run")


def test_harness_dry_run_says_the_judge_keys_are_set(capsys: pytest.CaptureFixture[str]) -> None:
    code = Commands(HarnessApi(FakeAgent(["never asked"])), ROOT, ENV).agent(harness_command(*FLAGS))

    out = capsys.readouterr().out
    assert code == 0, out
    assert "judge keys: ok" in out.splitlines()


def test_harness_dry_run_names_a_missing_judge_key_and_exits_1(capsys: pytest.CaptureFixture[str]) -> None:
    harness_api = HarnessApi(FakeAgent(["never asked"]))

    code = Commands(harness_api, ROOT, NO_VALAR).agent(harness_command(*FLAGS))

    out = capsys.readouterr().out
    assert code == 1, out
    assert "judge keys: missing VALAR_API_KEY" in out.splitlines()
    assert "ask" not in harness_api.calls


def test_harness_dry_run_with_answers_only_needs_no_judge_keys(capsys: pytest.CaptureFixture[str]) -> None:
    code = Commands(HarnessApi(FakeAgent(["never asked"])), ROOT, NO_VALAR).agent(
        harness_command(*FLAGS, "--answers-only")
    )

    out = capsys.readouterr().out
    assert code == 0, out
    assert "judge keys" not in out


def dry_run_command(arm: str, *extra: str) -> AgentRun:
    args = ["agent", "--harness", "claude-code", "--model", "claude-sonnet-5-5", "--arm", arm]
    args += ["--suite", "v2-search", "--release", "0.18.0", "--limit", "2", "--webrouter", "webrouter[all]==0.18.0"]
    parsed = get_subcommand(Webench(_cli_parse_args=[*args, "--dry-run", *extra]), is_required=True)
    assert isinstance(parsed, AgentRun)
    return parsed


@pytest.mark.parametrize(
    ("arm", "extra", "says"),
    [
        ("nimble-mcp", (), "not needed"),
        ("webrouter-mcp", (), "runs before asking"),
        ("webrouter-mcp", ("--skip-provider-check",), "skipped"),
    ],
)
def test_the_dry_run_says_what_the_provider_check_does_for_the_arm(
    arm: str, extra: tuple[str, ...], says: str, capsys: pytest.CaptureFixture[str]
) -> None:
    env = {**{key: "set-123456789" for key in JUDGE_KEYS}, "ANTHROPIC_API_KEY": "sk-ant-123456789"}
    Commands(HarnessApi(FakeAgent(["never asked"])), ROOT, env).agent(dry_run_command(arm, *extra))
    (line,) = [line for line in capsys.readouterr().out.splitlines() if line.startswith("provider check:")]
    assert says in line, line


def missing_claude(harness: Harness) -> str:
    def not_installed(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("claude")

    return cli_version(harness, run=not_installed)


def test_the_dry_run_says_cli_no_and_exits_1_when_the_cli_is_missing(capsys: pytest.CaptureFixture[str]) -> None:
    harness_api = HarnessApi(FakeAgent(["never asked"]), version=missing_claude)

    code = Commands(harness_api, ROOT, ENV).agent(harness_command(*FLAGS))

    out = capsys.readouterr().out
    assert code == 1, out
    (line,) = [line for line in out.splitlines() if line.startswith("cli:")]
    assert line.startswith("cli: NO ") and "install claude" in line, line


def test_the_dry_run_says_budgets_no_and_exits_1_when_the_run_couldnt_set_them(
    capsys: pytest.CaptureFixture[str],
) -> None:
    harness_api = HarnessApi(FakeAgent(["never asked"]))

    code = Commands(harness_api, ROOT, ENV).agent(harness_command(*FLAGS, "--cost-budget", "told"))

    out = capsys.readouterr().out
    assert code == 1, out
    (line,) = [line for line in out.splitlines() if line.startswith("budgets:")]
    assert line.startswith("budgets: NO ") and "--budgets-from" in line, line
    assert "ask" not in harness_api.calls
