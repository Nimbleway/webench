"""``webench try``: a change is kept only when saved answers show it, by a rule written before anybody saw them."""

import json
import random
from pathlib import Path
from typing import Any

import pytest

from tests.fixtures import agent_response, model_turn, prompt, web_call
from tests.fixtures import verdict as judged
from tests.harness_fakes import add_verdict, run_folder, server_config, store
from webench import api, stats
from webench.api.change import CHANGE_FILE
from webench.change.rule import ChangeRule, load_rule
from webench.change.verdict import ContrastVerdict, Word, judge_change
from webench.cli import __main__ as cli
from webench.cli import env
from webench.errors import ChangeAlreadyRead, InvalidChangeRule, NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest
from webench.store import append_jsonl

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = range(50)
# The repo's own rule, with time and cost decided on totals: what these tests are about.
ON_TOTALS = (ROOT / "change_rule.toml").read_text().replace('time_and_cost = "typical"', 'time_and_cost = "total"')
RULE = load_rule(ROOT / "change_rule.toml").model_copy(
    update={"swaps": 25_000, "resamples": 4_000, "time_and_cost": "total"}
)
SPEED = RULE.model_copy(update={"measures": ("latency_s",)})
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


def _pairs(answers: Rows, question: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    asked = [answer for answer in answers if answer["question_id"] == f"q{question}"]
    return list(zip(asked[::2], asked[1::2], strict=True))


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
    assert verdict(rows(quality=-0.1, time=0.6), SPEED).word == "DROP"


def test_the_shared_bar_alone_says_whether_a_measure_with_a_floor_is_worse() -> None:
    slightly_worse = rows(quality=-0.02, time=0.6, noise=0.08)
    both, floor_only = verdict(slightly_worse), verdict(slightly_worse, SPEED)
    assert shown(both)["quality"] == "not shown"
    assert (both.floors[0].holds, both.floors[0].worse, both.word) == (False, False, "NOT SHOWN")
    assert (floor_only.floors[0].worse, floor_only.word) == (True, "DROP")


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


def test_the_rules_correction_is_the_one_used() -> None:
    answers = rows(quality=0.004, time=0.93)
    holm, bonferroni = (
        verdict(answers, RULE.model_copy(update={"correction": correction})) for correction in ("holm", "bonferroni")
    )
    first, last = sorted(range(3), key=lambda n: holm.measures[n].p)[::2]
    assert holm.measures[first].p == bonferroni.measures[first].p
    assert holm.measures[last].p < bonferroni.measures[last].p


def test_a_sum_that_only_floats_tell_apart_counts_as_the_same() -> None:
    whole = {"q1": [3.0], "q2": [1.0], "q3": [2.0], "q4": [-3.0]}
    tenths = {question: [gap / 10 for gap in gaps] for question, gaps in whole.items()}
    assert stats.swap_p(tenths, seed=0, swaps=10_000) == stats.swap_p(whole, seed=0, swaps=10_000)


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
        ({"calls": [{"tool": "search", "status": "error"}]}, "total_cost_usd"),
        ({"calls": [{"tool": "search", "cost_usd": float("nan")}]}, "total_cost_usd"),
        ({"web_cost_usd": float("nan")}, "total_cost_usd: new 1"),
        ({"status": "failed", "web_cost_usd": 0, "model_cost_usd": 0}, "total_cost_usd: new 1"),
        ({"latency_s": None}, "latency_s"),
        ({"latency_s": float("inf")}, "latency_s: new 1"),
        ({"scores": {"quality": float("nan")}}, "quality: new 1"),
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


def test_an_answer_only_todays_arm_has_leaves_no_verdict() -> None:
    with pytest.raises(NoVerdict, match="the other side has none for: old 1"):
        verdict(rows(time=0.6)[:-1])


def test_no_answers_leave_no_verdict() -> None:
    with pytest.raises(NoVerdict, match="no answers"):
        verdict([])


def test_a_refused_call_and_a_models_own_search_need_no_price() -> None:
    answers = rows(time=0.6)
    answers[1]["calls"] = [{"tool": "search", "status": "refused"}, {"tool": "built_in_search"}]
    assert verdict(answers).word == "KEEP"


def test_an_answer_stopped_before_its_first_web_call_has_a_known_web_cost_of_0() -> None:
    answers = rows(time=0.6)
    answers[1] |= {"status": "timeout", "web_cost_usd": 0.0, "model_cost_usd": 0.05}
    assert verdict(answers, RULE.model_copy(update={"measures": ("web_cost_usd",)})).pairs == 100


def test_a_benchmark_todays_arm_fails_altogether_can_still_show_a_gain() -> None:
    answers = rows()
    for answer in answers:
        answer["scores"] = {"quality": 0.0 if answer["arm"] == "old" else 0.3}
    assert verdict(answers).word == "KEEP"


def test_an_unknown_price_does_not_matter_to_a_rule_without_cost() -> None:
    answers = rows(time=0.6)
    answers[1]["web_cost_usd"] = None
    assert verdict(answers, SPEED).word == "KEEP"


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
    answers = rows(time=0.94)
    p = verdict(answers, SPEED).measures[0].p
    for bar, close in ((p * 0.9, ["Response time"]), (p * 1.1, ["Response time"]), (p * 2, []), (p / 2, [])):
        assert verdict(answers, SPEED.model_copy(update={"alpha": bar, "swaps": 120_000})).close == close


def test_a_floor_beside_either_of_its_bars_is_called_close() -> None:
    answers = rows(quality=-0.02, time=0.6, noise=0.08)
    floor = verdict(answers, SPEED).floors[0]
    fell_by_chance = 1 - stats.redrawn_below(
        {
            f"q{n}": [new["scores"]["quality"] - old["scores"]["quality"] for old, new in _pairs(answers, n)]
            for n in QUESTIONS
        },
        0.0,
        seed=0,
        resamples=SPEED.resamples,
    )
    for chance in (floor.chance_below, fell_by_chance):
        for bar in (chance * 0.95, chance * 1.05):
            beside = verdict(answers, SPEED.model_copy(update={"floor_chance": bar}))
            assert beside.close == ["the floor of Quality"]
            assert beside.floors[0].holds == (bar > floor.chance_below)
    assert floor.close is False


@pytest.mark.parametrize(
    ("written", "wrong", "why"),
    [
        ("-0.02", "nan", "quality"),
        ("-0.02", "-inf", "quality"),
        ("-0.02", "0.02", "quality"),
        ("-0.02", "-2", "quality may lose 2, and no answer has more than 0.75"),
        ("min_questions = 40", "min_questions = 40\nresamples = 3_000", "resamples has to be at least 4,000"),
        ("min_questions = 40", "min_questions = 40\nswaps = 10_000", "swaps has to be at least 12,000 for 3"),
    ],
)
def test_a_rule_that_could_not_be_broken_or_rests_on_too_few_draws_is_refused(
    tmp_path: Path, written: str, wrong: str, why: str
) -> None:
    rule = tmp_path / "rule.toml"
    rule.write_text(ON_TOTALS.replace(written, wrong))
    with pytest.raises(InvalidChangeRule, match=why):
        api.try_input(write(tmp_path / "input", rows(time=0.6)), rule=rule)


def test_a_name_the_answers_do_not_have_is_refused() -> None:
    for wrong in ({"measures": ("speed",)}, {"floors": {"latency_s": -1.0}}, {"contrasts": ("new vs older",)}):
        with pytest.raises(InvalidChangeRule):
            verdict(rows(), RULE.model_copy(update=wrong))


def test_answers_read_once_are_not_read_by_another_rule_or_after_more_were_added(tmp_path: Path) -> None:
    folder, rule = write(tmp_path / "input", rows(time=0.6)), tmp_path / "rule.toml"
    rule.write_text(ON_TOTALS)
    first = api.try_input(folder, rule=rule)
    rule.write_text(rule.read_text() + "# a remark\n")
    write(folder, rows(time=0.6)[::-1])
    assert api.try_input(folder, rule=rule) == first
    rule.write_text(rule.read_text().replace("alpha = 0.025", "alpha = 0.2"))
    with pytest.raises(ChangeAlreadyRead, match="by another rule"):
        api.try_input(folder, rule=rule)
    rule.write_text(ON_TOTALS)
    write(folder, rows(time=0.5))
    with pytest.raises(ChangeAlreadyRead, match="on other answers"):
        api.try_input(folder, rule=rule)


def harness_run(tmp_path: Path, name: str, server: str, *, seconds: float, questions: int = 12) -> Path:
    config = server_config(server)
    steps = [model_turn(0.10, latency_s=seconds), web_call(cost=0.01)]
    answers = [agent_response(f"q{n}", config, steps=steps) for n in range(questions)]
    folder = run_folder(tmp_path / name, [config], answers)
    append_jsonl(folder / "prompts.jsonl", prompt("in-the-suite-and-not-asked"))
    for answer in answers:
        add_verdict(folder, judged(answer))
    return folder


@pytest.fixture
def few(tmp_path: Path) -> Path:
    rule = tmp_path / "few.toml"
    rule.write_text(ON_TOTALS.replace("min_questions = 40", "min_questions = 12"))
    return rule


def test_runs_read_together_are_not_read_again_one_by_one(tmp_path: Path, few: Path) -> None:
    today = harness_run(tmp_path, "today", "nimble-mcp", seconds=40.0)
    faster = harness_run(tmp_path, "faster", "webrouter-mcp", seconds=20.0)
    slower = harness_run(tmp_path, "slower", "webrouter-mcp", seconds=60.0)
    report = api.try_runs([today, faster, slower], rule=few)
    assert [(one.contrast, one.word) for one in report.verdicts] == [
        ("faster vs today", "KEEP"),
        ("slower vs today", "DROP"),
    ]
    assert all((folder / CHANGE_FILE).is_file() for folder in (today, faster, slower))
    again = api.try_runs([slower, today, faster], rule=few, reference="today")
    assert again.read_sha256 == report.read_sha256
    unread = harness_run(tmp_path, "unread", "webrouter-mcp", seconds=20.0)
    for pair, reference in (([today, faster], None), ([today, slower], "slower"), ([today, unread], None)):
        with pytest.raises(ChangeAlreadyRead, match="between other arms"):
            api.try_runs(pair, rule=few, reference=reference)


def test_a_run_that_lost_an_answer_leaves_no_verdict_even_when_both_sides_did(tmp_path: Path, few: Path) -> None:
    today = harness_run(tmp_path, "today", "nimble-mcp", seconds=40.0, questions=13)
    changed = harness_run(tmp_path, "changed", "webrouter-mcp", seconds=20.0, questions=13)
    for folder, server in ((today, "nimble-mcp"), (changed, "webrouter-mcp")):
        store(folder, agent_response("q0", server_config(server), status="our_error"))
    with pytest.raises(NoVerdict, match="2 answers ended our_error or pending"):
        api.try_runs([today, changed], rule=few)
    assert not (today / CHANGE_FILE).exists()


def try_command(folder: Path) -> list[str]:
    rule = folder.parent / "on-totals.toml"
    rule.write_text(ON_TOTALS)
    return ["try", "--input", str(folder), "--rule", str(rule)]


def printed(folder: Path, capsys: pytest.CaptureFixture[str]) -> str:
    cli.run(try_command(folder), root=ROOT)
    return capsys.readouterr().out


def test_the_report_tells_what_the_word_rests_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    answers = rows(time=0.5)
    for answer in answers:
        answer |= {"web_cost_usd": 0.0, "model_cost_usd": 0.1, "latency_s": 40.0 if answer["arm"] == "old" else 20.0}
    answers[1] |= {"status": "timeout", "latency_s": 220.0}
    answers[3]["calls"] = [{"tool": "search", "cost_usd": 0}, {"tool": "map", "cost_usd": 0.01, "stand_in_price": True}]
    answers[5]["calls"] = [{"tool": "search", "cost_usd": 0, "zero_cost": "free"}]
    folder = write(tmp_path / "input", answers)
    two = manifest("new")
    two["contrasts"][0]["also_differs"] = ["the MCP server", "the CLI version"]
    two["exclusions"] = [{"what": "questions", "count": 3, "reason": "the page was gone"}]
    (folder / "manifest.json").write_text(json.dumps(two))
    out = printed(folder, capsys)
    for said in (
        "NOT ONE CHANGE: the two differ in the MCP server, the CLI version",
        "Response time: better, p 0.0000. 40.0 s -> 22.0 s an answer (-45% in total), a change of -18",
        "Quality may lose 0.02: ",
        "new didn't finish every answer: 1 timeout",
        "CHECK THE PRICES of new: 1 calls at $0, not said to be free, 1 calls at a stand-in price",
        "the highest, as a multiple of the average: Response time 1.0 -> 10.0, Total cost 1.0 -> 1.0",
        "left out before: 3 questions, the page was gone",
    ):
        assert said in out
    assert "CLOSE" not in out and "of old" not in out


def test_the_report_says_what_is_close(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    out = printed(write(tmp_path / "input", rows(time=0.9475)), capsys)
    assert "CLOSE to its bar, where chance alone could have put it on the other side: Response time" in out


def test_the_command_says_the_word_and_its_exit_code(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    unpriced = rows(time=0.6)
    unpriced[1]["web_cost_usd"] = None
    for name, answers, code in (("keep", rows(time=0.6), 0), ("drop", rows(time=1.5), 1), ("none", unpriced, 2)):
        folder = write(tmp_path / name, answers)
        assert cli.run(try_command(folder), root=ROOT) == code
        assert (folder / CHANGE_FILE).exists() == (code != 2)
    out, err = capsys.readouterr()
    assert out.startswith("KEEP: new vs old (50 questions, 100 pairs of answers)") and "\nDROP: new vs old" in out
    assert "new 1" in err and "KEEP" not in err
