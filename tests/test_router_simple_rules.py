"""`webench router e2e` against rules a customer could write down: what a rule picks, and whether a router's picks add
more than the rule's do."""

import json
from pathlib import Path

import pytest

from tests.test_router_e2e import FIXED, FOUR, ROUTER_E2E, build_candidate, pair, write_run
from webench.cli import __main__ as cli
from webench.errors import UnreadableRelease
from webench.release import SimpleRule, parse_release
from webench.router.e2e import ROUTER_E2E_FILE, Side
from webench.router.simple_rules import beats_every_rule, compare_with_rules, rule_picks

REPO = Path(__file__).resolve().parents[1]
LONG = "word " * 16
RULES = """
[router_e2e.rules.long]
research_over_words = 6

[router_e2e.rules.reports]
research_patterns = ['''\\breport\\b''']
"""


@pytest.mark.parametrize(
    ("question", "wanted"),
    [
        (LONG, {"over_15_words"}),
        ("word " * 21, {"over_15_words", "more_than_one_fact"}),
        ("Who won the 1998 World Cup?", set()),
        ("COMPARE two cloud databases", {"several_sources", "more_than_one_fact"}),
        ("How do I reset a thermostat?", {"more_than_one_fact"}),
        ("Who is it?\nAnd where?", {"more_than_one_fact"}),
        ("Which company is a subcontractor of Overviewer?", set()),  # whole words only
    ],
)
def test_the_shipped_rules_send_to_research_what_they_say(question: str, wanted: set[str]) -> None:
    path = REPO / "release.toml"
    rules = parse_release(path.read_bytes(), path).router_e2e.rules
    assert {name for name, rule in rules.items() if rule.wants_research(question)} == wanted


@pytest.mark.parametrize(
    "rule", ["", "research_patterns = []", "research_patterns = ['(']", "research_over_words = -1"]
)
def test_a_rule_that_says_nothing_or_cannot_be_read_is_refused(tmp_path: Path, rule: str) -> None:
    text = (REPO / "release.toml").read_text() + "\n[router_e2e.rules.broken]\n" + rule
    path = tmp_path / "release.toml"
    with pytest.raises(UnreadableRelease, match="broken"):
        parse_release(text.encode(), path)


def test_a_gain_is_what_the_picks_add_beyond_their_research_share() -> None:
    rule: dict[str, Side] = {"q1": "search", "q2": "research", "q3": "research", "q4": "search"}
    [compared] = compare_with_rules(FOUR, {"fixed": FIXED}, {"rule:bad": rule}, seed=0, resamples=200)
    assert (compared.router, compared.rule, compared.picks_that_differ) == ("fixed", "rule:bad", 2)
    # Both send half to research, so the split at random is the same and the gain is the plain difference:
    # q1 0.9 - 0.6 and q2 0.8 - 0.7, over four questions.
    assert compared.quality.mean_diff == pytest.approx(0.1)
    assert compared.gain.mean_diff == pytest.approx(0.1)


def test_more_research_alone_wins_on_quality_and_gains_nothing() -> None:
    pairs = [pair(f"q{i}", 0.5, 0.9) for i in range(20)]
    everything: dict[str, Side] = {p.prompt_id: "research" for p in pairs}
    nothing: dict[str, Side] = {p.prompt_id: "search" for p in pairs}
    [compared] = compare_with_rules(pairs, {"router": everything}, {"rule:none": nothing}, seed=0, resamples=200)
    assert compared.quality.mean_diff == pytest.approx(0.4) and compared.quality.significant
    assert compared.gain.mean_diff == pytest.approx(0.0) and not compared.gain.significant


def test_a_router_has_to_beat_every_rule() -> None:
    pairs = [pair(f"q{i}", *((0.2, 0.9) if i % 2 else (0.9, 0.2))) for i in range(40)]
    right: dict[str, Side] = {p.prompt_id: "research" if i % 2 else "search" for i, p in enumerate(pairs)}
    wrong: dict[str, Side] = {p.prompt_id: "search" if i % 2 else "research" for i, p in enumerate(pairs)}

    def won(router: dict[str, Side], rules: dict[str, dict[str, Side]]) -> bool:
        return beats_every_rule(compare_with_rules(pairs, {"r": router}, rules, seed=0, resamples=200), "r")

    assert won(right, {"rule:wrong": wrong})
    assert not won(right, {"rule:wrong": wrong, "rule:same": right})  # it only equals one of them
    assert not won(wrong, {"rule:right": right})
    assert not won(right, {})  # nothing was beaten


def test_picks_are_named_as_rules() -> None:
    picks = rule_picks({"table": SimpleRule(research_over_words=1)}, FOUR)
    assert picks == {"rule:table": {p.prompt_id: "research" for p in FOUR}}  # "question q1" is two words


def test_the_command_scores_each_rule_and_prints_whether_the_router_beats_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    candidate, release = build_candidate(tmp_path, ROUTER_E2E + RULES)
    run = write_run(tmp_path / "run")
    argv = ["router", "e2e", "--run", str(run), "--candidate", str(candidate), "--release", str(release)]
    assert cli.run(argv, root=tmp_path) == 0
    data = json.loads((run / ROUTER_E2E_FILE).read_bytes())
    names = [policy["name"] for policy in data["policies"]]
    assert names == ["always_search", "table", "rule:long", "rule:reports", "always_research", "best"]
    assert [split["router"] for split in data["random_splits"]] == ["table", "rule:long", "rule:reports"]
    assert [(c["router"], c["rule"]) for c in data["rule_comparisons"]] == [
        ("table", "rule:long"),
        ("table", "rule:reports"),
    ]
    assert "table picks better than every simple rule: not shown" in capsys.readouterr().out
