"""``webench try``: a change is kept only when saved answers show it, by a rule written before anybody saw them."""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from webench import api, stats
from webench.api.change import CHANGE_FILE
from webench.change.rule import ChangeRule, load_rule
from webench.change.verdict import ContrastVerdict, Word, judge_change
from webench.cli import __main__ as cli
from webench.cli import env
from webench.errors import ChangeAlreadyRead, InvalidChangeRule, NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = range(50)
RULE = load_rule(ROOT / "change_rule.toml").model_copy(update={"swaps": 20_000, "resamples": 4_000})
Rows = list[dict[str, Any]]


def rows(quality: float = 0.0, time: float = 1.0, cost: float = 1.0, *, arm: str = "new", noise: float = 0.02) -> Rows:
    """Today's arm and a changed one, asked every question by two setups. The changes are the changed arm's."""
    rng = random.Random(7)
    made = []
    for question in QUESTIONS:
        hard = rng.uniform(0.5, 2.0)
        for setup in ("a", "b"):
            for name, better, slower, dearer in (("old", 0.0, 1.0, 1.0), (arm, quality, time, cost)):
                made.append(
                    {
                        "question_id": f"q{question}",
                        "arm": name,
                        "setup": setup,
                        "scores": {"quality": 0.7 + better + rng.gauss(0, noise)},
                        "web_cost_usd": 0.02 * hard * dearer * rng.uniform(0.9, 1.1),
                        "model_cost_usd": 0.1 * hard * dearer,
                        "latency_s": 40 * hard * slower * rng.uniform(0.8, 1.2),
                    }
                )
    return made


def manifest(*arms: str) -> dict[str, Any]:
    return {
        "benchmark": "Bench",
        "dataset": "made up",
        "arms": {arm: arm for arm in ("old", *arms)},
        "metrics": [{"name": "quality", "label": "Quality"}],
        "contrasts": [{"name": f"{arm} vs old", "later": arm, "reference": "old"} for arm in arms],
    }


def given(answers: Rows, *arms: str) -> ExplainInput:
    return ExplainInput(
        manifest=ExplainManifest.model_validate(manifest(*(arms or ("new",)))),
        answers=[ExplainAnswer.model_validate(answer) for answer in answers],
    )


def verdict(answers: Rows, rule: ChangeRule = RULE) -> ContrastVerdict:
    (one,) = judge_change(given(answers), rule)
    return one


def shown(one: ContrastVerdict) -> dict[str, str]:
    return {measure.measure: measure.shown for measure in one.measures}


def write(folder: Path, answers: Rows) -> Path:
    folder.mkdir(exist_ok=True)
    (folder / "manifest.json").write_text(json.dumps(manifest("new")))
    (folder / "answers.jsonl").write_text("".join(json.dumps(answer) + "\n" for answer in answers))
    return folder


@pytest.mark.parametrize(
    ("changed", "word"),
    [
        ({"time": 0.6}, "KEEP"),
        ({"quality": 0.1}, "KEEP"),
        ({"time": 1.5}, "DROP"),
        ({"quality": -0.1, "time": 0.6}, "DROP"),
        ({"time": 0.6, "cost": 1.4}, "DROP"),
        ({}, "NOT SHOWN"),
    ],
)
def test_a_change_is_kept_when_better_somewhere_and_worse_nowhere(changed: dict[str, Any], word: Word) -> None:
    assert verdict(rows(**changed)).word == word


def test_a_trade_passes_only_a_rule_that_leaves_the_worse_measure_out() -> None:
    trade = rows(time=0.6, cost=1.4)
    assert shown(verdict(trade)) == {"quality": "not shown", "latency_s": "better", "total_cost_usd": "worse"}
    accepted = RULE.model_copy(update={"measures": ("quality", "latency_s")})
    assert verdict(trade, accepted).word == "KEEP"


def test_a_faster_change_is_not_kept_while_its_quality_is_open() -> None:
    one = verdict(rows(time=0.6, noise=0.4))
    assert shown(one)["latency_s"] == "better" and not one.floors[0].holds and not one.floors[0].worse
    assert one.word == "NOT SHOWN"


def test_a_metric_that_only_has_a_floor_still_drops_a_change_that_broke_it() -> None:
    speed_alone = RULE.model_copy(update={"measures": ("latency_s",)})
    assert verdict(rows(quality=-0.1, time=0.6), speed_alone).word == "DROP"


def test_the_total_decides_and_not_the_typical_answer() -> None:
    answers = rows(time=0.7)
    for answer in answers:
        if answer["arm"] == "new" and answer["question_id"] in {f"q{n}" for n in range(0, 50, 5)}:
            answer["latency_s"] *= 8
    one = verdict(answers)
    time = next(measure for measure in one.measures if measure.measure == "latency_s")
    assert time.later_median < time.reference_median and time.later_mean > time.reference_mean
    assert one.word != "KEEP"


def test_answers_to_one_question_count_as_one_draw() -> None:
    once = {f"q{n}": [1.0 if n % 3 else -1.0] for n in range(12)}
    ten_times = {question: gaps * 10 for question, gaps in once.items()}
    assert stats.swap_p(ten_times, seed=0, swaps=20_000) == stats.swap_p(once, seed=0, swaps=20_000)


def test_the_swap_test_gives_the_chance_worked_out_by_hand() -> None:
    all_one_way = {f"q{n}": [1.0] for n in range(6)}
    assert stats.swap_p(all_one_way, seed=0, swaps=200_000) == pytest.approx(2 / 2**6, rel=0.05)
    assert stats.swap_p({"q1": [1.0], "q2": [-1.0]}, seed=0, swaps=10_000) == 1.0


def test_each_correction_lets_pass_what_its_bars_do() -> None:
    ps = [0.03, 0.001, 0.012, 0.5]
    assert stats.corrected(ps, "bonferroni") == pytest.approx([0.12, 0.004, 0.048, 1.0])
    assert stats.corrected(ps, "holm") == pytest.approx([0.06, 0.004, 0.036, 0.5])
    assert stats.corrected([0.04, 0.03], "holm") == pytest.approx([0.06, 0.06])


def test_a_second_change_in_the_test_raises_the_bar_for_both() -> None:
    weak = rows(time=0.93)
    alone = verdict(weak)
    beside = judge_change(given(weak + [r for r in rows(arm="other") if r["arm"] == "other"], "new", "other"), RULE)[0]
    assert next(m.p for m in beside.measures if m.measure == "latency_s") > next(
        m.p for m in alone.measures if m.measure == "latency_s"
    )


def test_only_the_contrasts_a_rule_names_are_judged_and_counted() -> None:
    three = rows(time=0.6) + [r for r in rows(arm="other") if r["arm"] == "other"]
    named = RULE.model_copy(update={"contrasts": ("new vs old",)})
    assert judge_change(given(three, "new", "other"), named) == [verdict(rows(time=0.6), RULE)]


@pytest.mark.parametrize(
    ("spoiled", "why"),
    [
        ({"web_cost_usd": None}, "new 1"),
        ({"calls": [{"tool": "search", "cost_usd": 0, "zero_cost": "unknown"}]}, "total_cost_usd"),
        ({"calls": [{"tool": "search"}]}, "total_cost_usd"),
        ({"latency_s": None}, "latency_s"),
        ({"scores": {"quality": None}}, "quality"),
        ({"scores": {}}, "one side only"),
        ({"question_id": "q-other"}, "the other side has none for"),
        ({"condition": "deadline"}, "several conditions"),
    ],
)
def test_one_answer_without_a_price_time_score_or_partner_leaves_no_verdict(spoiled: dict[str, Any], why: str) -> None:
    answers = rows(time=0.6)
    answers[1] |= spoiled
    with pytest.raises(NoVerdict, match=why):
        verdict(answers)


def test_a_refused_call_and_a_models_own_search_need_no_price() -> None:
    answers = rows(time=0.6)
    answers[1]["calls"] = [{"tool": "search", "status": "refused"}, {"tool": "built_in_search"}]
    assert verdict(answers).word == "KEEP"


def test_an_unknown_price_does_not_matter_to_a_rule_without_cost() -> None:
    answers = rows(time=0.6)
    answers[1]["web_cost_usd"] = None
    assert verdict(answers, RULE.model_copy(update={"measures": ("latency_s",)})).word == "KEEP"


def test_too_few_questions_leave_no_verdict() -> None:
    with pytest.raises(NoVerdict, match="50 questions with quality, and the rule needs 51"):
        verdict(rows(time=0.6), RULE.model_copy(update={"min_questions": 51}))


def test_an_answer_that_ran_out_of_time_counts_as_it_ended_and_is_told() -> None:
    answers = rows(time=0.6)
    answers[1] |= {"status": "timeout", "latency_s": 9000.0}
    one = verdict(answers)
    assert one.unfinished == {"new": {"timeout": 1}, "old": {}}
    assert one.word != "KEEP"


def test_a_result_beside_its_bar_is_called_close() -> None:
    one = verdict(rows(time=0.93))
    p = next(measure.p for measure in one.measures if measure.measure == "latency_s")
    beside, clear = (RULE.model_copy(update={"measures": ("latency_s",), "alpha": bar}) for bar in (p / 3, 0.9))
    assert verdict(rows(time=0.93), beside).close == ["Response time"]
    assert verdict(rows(time=0.93), clear).close == []


def test_a_name_the_answers_do_not_have_is_refused() -> None:
    for wrong in ({"measures": ("speed",)}, {"floors": {"latency_s": -1.0}}, {"contrasts": ("new vs older",)}):
        with pytest.raises(InvalidChangeRule):
            verdict(rows(), RULE.model_copy(update=wrong))


def test_answers_read_once_are_not_read_by_another_rule_or_after_more_were_added(tmp_path: Path) -> None:
    folder, rule = write(tmp_path / "input", rows(time=0.6)), tmp_path / "rule.toml"
    rule.write_text((ROOT / "change_rule.toml").read_text())
    first = api.try_input(folder, rule=rule)
    assert api.try_input(folder, rule=rule) == first
    rule.write_text(rule.read_text().replace("alpha = 0.025", "alpha = 0.2"))
    with pytest.raises(ChangeAlreadyRead, match="by another rule"):
        api.try_input(folder, rule=rule)
    rule.write_text((ROOT / "change_rule.toml").read_text())
    write(folder, rows(time=0.5))
    with pytest.raises(ChangeAlreadyRead, match="on other answers"):
        api.try_input(folder, rule=rule)


def test_arms_that_differ_in_more_than_one_thing_are_said_to(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    folder = write(tmp_path / "input", rows(time=0.6))
    two = manifest("new")
    two["contrasts"][0]["also_differs"] = ["the MCP server", "the CLI version"]
    (folder / "manifest.json").write_text(json.dumps(two))
    assert cli.run(["try", "--input", str(folder)], root=ROOT) == 0
    assert "NOT ONE CHANGE: the two differ in the MCP server, the CLI version" in capsys.readouterr().out


def test_the_command_says_the_word_and_its_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    unpriced = rows(time=0.6)
    unpriced[1]["web_cost_usd"] = None
    for name, answers, code in (("keep", rows(time=0.6), 0), ("drop", rows(time=1.5), 1), ("none", unpriced, 2)):
        folder = write(tmp_path / name, answers)
        assert cli.run(["try", "--input", str(folder)], root=ROOT) == code
        assert (folder / CHANGE_FILE).exists() == (code != 2)
    out, err = capsys.readouterr()
    assert out.startswith("KEEP: new vs old (50 questions, 100 pairs of answers)") and "\nDROP: new vs old" in out
    assert "new 1" in err and "KEEP" not in err
