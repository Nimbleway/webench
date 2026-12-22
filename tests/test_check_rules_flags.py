"""``webench check --rules`` refuses the flags only a plain check reads: a rule set has its own thresholds, so
``--stage`` or ``--min-judged-share`` (say) would be ignored and the gate would pass on other numbers."""

import pytest
from pydantic import ValidationError
from pydantic_settings import get_subcommand

from webench.cli.settings import Check, Webench

RULES = ["check", "--rules", "gate", "--run", "runs/agent/first", "--run", "runs/agent/later"]
PLAIN = ["check", "--run", "runs/v3/one"]
CHECK_ONLY = [
    ("--stage", "pilot"),
    ("--min-answered-share", "0.9"),
    ("--min-judged-share", "0.9"),
    ("--min-effort-pairs", "5"),
    ("--effort-alpha", "0.05"),
    ("--repeat-verdicts", "repeat.jsonl"),
    ("--split", "test"),
    ("--release", "release.toml"),
]


def parsed(args: list[str]) -> Check:
    command = get_subcommand(Webench(_cli_parse_args=args), is_required=True)
    assert isinstance(command, Check)
    return command


@pytest.mark.parametrize("flag", CHECK_ONLY, ids=[flag[0] for flag in CHECK_ONLY])
def test_a_plain_check_flag_with_rules_is_refused_naming_it(flag: tuple[str, ...]) -> None:
    with pytest.raises(ValidationError, match=flag[0]):
        parsed([*RULES, *flag])


@pytest.mark.parametrize("flag", CHECK_ONLY, ids=[flag[0] for flag in CHECK_ONLY])
def test_a_plain_check_flag_without_rules_is_taken(flag: tuple[str, ...]) -> None:
    assert parsed([*PLAIN, *flag]).rules is None


def test_rules_take_the_scorer_version() -> None:
    assert parsed([*RULES, "--scorer-version", "v1"]).scorer_version == "v1"
