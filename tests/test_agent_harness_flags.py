"""``webench agent`` refuses the flags only ``--harness`` reads when ``--harness`` isn't given: the agent loop would
ignore them, so ``--ids`` (say) would still ask, and pay for, the whole split."""

import pytest
from pydantic import ValidationError
from pydantic_settings import get_subcommand

from webench.cli.settings import AgentRun, Webench

PLAIN = ["agent", "--model", "claude-sonnet-5-5", "--arm", "alone", "--suite", "v2-search"]
HARNESS = ["agent", "--harness", "claude-code", "--model", "claude-sonnet-5-5", "--arm", "nimble-mcp"]
HARNESS += ["--suite", "v2-search", "--webrouter", "webrouter[all]==0.18.0", "--release", "0.18.0"]
HARNESS_ONLY = [
    ("--ids", "s1,s2"),
    ("--name", "try1"),
    ("--max-usd", "5"),
    ("--concurrency", "2"),
    ("--retry-failed",),
    ("--cost-budget", "told"),
    ("--time-budget", "told"),
    ("--budgets-from", "runs/agent/ref"),
    ("--time-budgets-from", "runs/agent/ref"),
    ("--budgets-ids", "s1"),
    ("--cost-budgets-file", "cost.json"),
    ("--time-budgets-file", "time.json"),
    ("--codex-auth", "auth.json"),
    ("--skip-provider-check",),
]


def parsed(args: list[str]) -> AgentRun:
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, AgentRun)
    return command


@pytest.mark.parametrize("flag", HARNESS_ONLY, ids=[flag[0] for flag in HARNESS_ONLY])
def test_a_harness_only_flag_without_harness_is_refused_naming_it(flag: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match=flag[0]):
        parsed([*PLAIN, *flag])


@pytest.mark.parametrize("flag", HARNESS_ONLY, ids=[flag[0] for flag in HARNESS_ONLY])
def test_a_harness_only_flag_with_harness_is_taken(flag: tuple[str, ...]) -> None:
    assert parsed([*HARNESS, *flag]).harness == "claude-code"


def test_the_agent_loop_takes_its_own_flags() -> None:
    assert parsed([*PLAIN, "--limit", "3", "--dry-run", "--answers-only"]).limit == 3


def test_an_arm_that_isnt_a_harness_server_is_refused_with_harness() -> None:
    args = [arg if arg != "nimble-mcp" else "alone" for arg in HARNESS]

    with pytest.raises(ValidationError, match="--arm alone isn't a harness arm"):
        parsed(args)


@pytest.mark.parametrize("server", ["nimble-mcp", "webrouter-mcp", "webrouter-nimble-only"])
def test_each_harness_server_is_taken_as_the_arm(server: str) -> None:
    assert parsed([arg if arg != "nimble-mcp" else server for arg in HARNESS]).arm == server
