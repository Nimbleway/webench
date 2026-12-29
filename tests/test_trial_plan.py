"""``plan_trial``: what a trial will ask, in which blocks and by which rule, and the trials it refuses."""

import re
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import FRESH_ROWS, VERSION, fake_version
from tests.trial_asking_fakes import (
    FASTER,
    Asker,
    blocks_elsewhere,
    change,
    numbered,
    project,
    rows,
    write_experiment,
    write_rule,
)
from tests.trial_fakes import OPUS, SONNET, rule
from tests.validation_fakes import data_sets
from webench.change.rule import ChangeRule
from webench.errors import InvalidExperiment, TrialChanged
from webench.hashing import agent_config_hash
from webench.models import Prompt
from webench.trial.plan import TrialPlan, plan_trial


def ids(prompts: Sequence[Prompt]) -> list[str]:
    return [prompt.id for prompt in prompts]


def block_ids(plan: TrialPlan) -> list[list[str]]:
    return [ids(block) for block in plan.blocks]


def test_sides_are_today_and_the_changes_in_file_order_with_a_config_for_each_model(tmp_path: Path) -> None:
    root = project(tmp_path, numbered(4))
    changes = [change("zebra", 21, server="webrouter-nimble-only"), change("apple", 22)]
    plan = plan_trial(root, write_experiment(root, changes=changes, models=(SONNET, OPUS)), version=fake_version)

    assert [planned.side.name for planned in plan.sides] == ["today", "zebra", "apple"]
    assert [planned.arm.server for planned in plan.sides] == ["webrouter-mcp", "webrouter-nimble-only", "webrouter-mcp"]
    builds = [("webrouter[all]==0.20.0", "0.20.0"), ("webrouter[all]==0.21.0", "0.21.0")]
    builds += [("webrouter[all]==0.22.0", "0.22.0")]
    for planned, build in zip(plan.sides, builds, strict=True):
        assert len(planned.configs) == 2
        assert {config.model for config in planned.configs.values()} == {SONNET, OPUS}
        for config_hash, config in planned.configs.items():
            assert config_hash == agent_config_hash(config)
            assert (config.name, config.webrouter, config.release) == (planned.side.name, *build)
            assert config.harness is not None
            assert (config.harness.harness, config.harness.server) == ("claude-code", planned.side.server)
            assert config.harness.cli_version == VERSION


@pytest.mark.parametrize(
    ("chosen", "expected"),
    [
        pytest.param({"ids": ("s2", "s1")}, ["s1", "s2"], id="ids, in the suite's order"),
        pytest.param({"limit": 2}, ["s1", "e1"], id="the first two, past a pick question"),
        pytest.param({"limit": 3}, ["s1", "e1", "r1"], id="the first three"),
        pytest.param({"limit": 4}, ["s1", "e1", "r1", "s2"], id="as many as there are"),
        pytest.param({"limit": 5}, ["s1", "e1", "r1", "s2"], id="more than there are"),
        pytest.param({}, ["s1", "e1", "r1", "s2"], id="all"),
    ],
)
def test_questions_are_the_named_ones_else_the_first_test_questions(
    tmp_path: Path, chosen: dict[str, Any], expected: list[str]
) -> None:
    """``FRESH_ROWS`` has the pick question ``p1`` second."""
    root = project(tmp_path, FRESH_ROWS)
    plan = plan_trial(root, write_experiment(root, **chosen), version=fake_version)
    assert ids(plan.prompts) == expected
    assert sorted(question for block in block_ids(plan) for question in block) == sorted(expected)


def test_blocks_hold_every_question_once_and_mix_its_kinds_in_an_order_of_their_seed(tmp_path: Path) -> None:
    """The suite has one kind after the other. A plain shuffle holds the first half within 6 of its share of every kind
    for two seeds in three, so for all 16 about twice in a thousand times."""
    kinds = {"search": 200, "research": 120, "extract": 81}
    questions = [
        row for tool, count in kinds.items() for row in rows(*(f"{tool}-{n}" for n in range(count)), tool=tool)
    ]
    root = project(tmp_path, questions)

    orders = []
    for seed in range(16):
        plan = plan_trial(root, write_experiment(root, at_once=4, seed=seed), version=fake_version)
        assert [len(block) for block in plan.blocks] == [4] * 100 + [1]
        order = [question for block in block_ids(plan) for question in block]
        assert Counter(order) == Counter(row["id"] for row in questions)
        half = Counter(prompt.vertical for block in plan.blocks[:50] for prompt in block)
        assert half["search"] == pytest.approx(100, abs=6)
        assert half["research"] == pytest.approx(60, abs=6)
        assert half["extract"] == pytest.approx(40, abs=6)
        orders.append(tuple(order))
    assert len(set(orders)) == 16

    path = write_experiment(root, at_once=4, seed=3)
    again = block_ids(plan_trial(root, path, version=fake_version))
    assert tuple(question for block in again for question in block) == orders[3]
    assert [blocks_elsewhere(root, path, hash_seed) for hash_seed in (1, 3)] == [again, again]


def test_the_rule_asks_for_every_question_and_nothing_is_written(tmp_path: Path) -> None:
    root = project(tmp_path, numbered(5))
    write_rule(root / "rules" / "strict.toml", rule("quality", "latency_s", alpha=0.02, min_questions=40))
    path = write_experiment(root, rule=Path("rules/strict.toml")).rename(root / "trials" / "speed-up.v2.toml")
    before = {file: file.stat().st_mtime_ns for file in root.rglob("*")}

    plan = plan_trial(root, path, version=fake_version)

    assert plan.rule == rule("quality", "latency_s", alpha=0.02, min_questions=5)
    assert plan.folder == root / "runs" / "try" / "speed-up.v2"
    assert {file: file.stat().st_mtime_ns for file in root.rglob("*")} == before


BARS = rule()


@dataclass(frozen=True)
class Described:
    """An experiment's fields, its rule and its suite."""

    fields: dict[str, Any] = field(default_factory=dict)
    bars: ChangeRule = BARS
    questions: Sequence[dict[str, str]] = tuple(numbered(4))


def changed(*changes: dict[str, Any], bars: ChangeRule = BARS) -> Described:
    return Described({"changes": list(changes)}, bars)


CHEAPER = change("cheaper", 22)


@pytest.mark.parametrize(
    ("described", "refused"),
    [
        pytest.param(changed(change("renamed", 20)), ("today", "renamed"), id="a change is today's version"),
        pytest.param(changed(FASTER, change("renamed", 21)), ("faster", "renamed"), id="two changes are the same"),
        pytest.param(changed(change("faster", 20, release="0.21.0")), None, id="another release"),
        pytest.param(changed(change("faster", 20, server="webrouter-nimble-only")), None, id="another server"),
        pytest.param(changed(change("faster", 20, server_setup="planned-methods")), None, id="another setup"),
        pytest.param(Described({"ids": ("q1", "q9")}), (), id="an id the suite doesn't have"),
        pytest.param(Described({"ids": ("q1", "picked")}), (), id="an id of the pick split"),
        pytest.param(Described({"ids": ("q1", "q4")}), None, id="ids of the test split"),
        pytest.param(Described(questions=rows("p1", "p2", split="pick")), (), id="no question left"),
        pytest.param(Described(bars=rule(contrasts=("faster vs today",))), (), id="a rule with contrasts"),
        pytest.param(Described(bars=rule("latency_s", "web_cost_usd")), (), id="a measure no trial reports"),
        pytest.param(Described(bars=rule(floors={"quality": -0.02, "latency_s": -5.0})), (), id="a floor under time"),
        pytest.param(Described(bars=rule(swaps=11_999)), (), id="too few swaps for three measures"),
        pytest.param(Described(bars=rule(swaps=12_000)), None, id="enough swaps for three measures"),
        pytest.param(changed(FASTER, CHEAPER, bars=rule(swaps=23_999)), (), id="too few swaps for two changes"),
        pytest.param(changed(FASTER, CHEAPER, bars=rule(swaps=24_000)), None, id="enough swaps for two changes"),
        pytest.param(Described({"choose_by": "quality"}, rule("latency_s")), (), id="choose_by isn't in the rule"),
        pytest.param(
            Described({"choose_by": "latency_s"}, rule("quality", "latency_s")), None, id="choose_by is in the rule"
        ),
        pytest.param(Described(bars=rule("quality", "total_cost_usd")), (), id="no gain in the rule's measures"),
        pytest.param(
            changed(FASTER, change("better", 22, best_gain={"quality": 0.03}), bars=rule("latency_s")),
            (),
            id="the second change has no gain in the rule's measure",
        ),
        pytest.param(Described(bars=rule("quality", "latency_s")), None, id="a gain in one of the rule's measures"),
    ],
)
def test_refuses_a_trial_that_could_show_nothing(
    tmp_path: Path, described: Described, refused: tuple[str, ...] | None
) -> None:
    """``refused`` holds what the message names; None: the trial is taken."""
    root = project(tmp_path, described.questions, described.bars)
    path = write_experiment(root, **described.fields)
    if refused is None:
        assert plan_trial(root, path, version=fake_version).prompts
        return
    with pytest.raises(InvalidExperiment) as error:
        plan_trial(root, path, version=fake_version)
    assert all(name in str(error.value) for name in refused)


def _other_bars(root: Path) -> None:
    write_rule(root / "change_rule.toml", rule(alpha=0.02))


def _other_words(root: Path) -> None:
    data_sets(root, [*numbered(2), {**rows("q3")[0], "query": "What was q3?"}])


def _one_more(root: Path) -> None:
    data_sets(root, numbered(4))


RULE, QUESTIONS, REPEATS, CHANCE = r"\brule\b", r"\bquestions?\b", "repeats", "min_keep_chance"


@pytest.mark.parametrize(
    ("fields", "edit", "version", "named", "unnamed"),
    [
        pytest.param({}, None, VERSION, None, "", id="nothing"),
        pytest.param({"max_usd": 25.0}, None, VERSION, None, "", id="a higher stop price"),
        pytest.param({"repeats": 2}, None, VERSION, REPEATS, f"{CHANCE}|{RULE}", id="how often it asks"),
        pytest.param(
            {"min_keep_chance": 0.4}, None, VERSION, CHANCE, f"{REPEATS}|{RULE}", id="a field no answer needs"
        ),
        pytest.param({}, _other_bars, VERSION, RULE, f"{REPEATS}|{CHANCE}|{QUESTIONS}", id="the bars"),
        pytest.param({}, _other_words, VERSION, f"{QUESTIONS}|prompt|suite", f"{REPEATS}|{CHANCE}|{RULE}", id="words"),
        pytest.param({}, _one_more, VERSION, f"{QUESTIONS}|prompt|suite", f"{REPEATS}|{CHANCE}", id="one more"),
        pytest.param(
            {},
            None,
            "2.1.342 (Claude Code)",
            r"version|program|config|\bsides?\b",
            f"{REPEATS}|{CHANCE}|{RULE}|{QUESTIONS}",
            id="the assistant",
        ),
    ],
)
def test_a_trial_that_began_takes_only_another_stop_price(
    tmp_path: Path,
    fields: dict[str, Any],
    edit: Callable[[Path], object] | None,
    version: str,
    named: str | None,
    unnamed: str,
) -> None:
    """The message names what changed (``named``) and nothing that didn't (``unnamed``)."""
    root = project(tmp_path, numbered(3))
    assert Asker().ask(plan_trial(root, write_experiment(root), version=fake_version)).finished

    path = write_experiment(root, **fields)
    if edit is not None:
        edit(root)
    if named is None:
        plan = plan_trial(root, path, version=lambda harness: version)
        assert plan.experiment.max_usd == fields.get("max_usd", 10.0)
        return
    with pytest.raises(TrialChanged, match=f"(?i){named}") as error:
        plan_trial(root, path, version=lambda harness: version)
    assert not re.search(f"(?i){unnamed}", str(error.value))
