"""``webench try`` by a rule that decides time and cost on the typical answer: a few very long answers can't hide what
all the others gained, nor pass unnoticed when they outweigh it."""

import re
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from tests.fixtures import agent_response, model_turn, verdict, web_call
from tests.harness_fakes import add_verdict, run_folder, server_config
from tests.trial_fakes import rule
from webench.change.rule import ChangeRule, load_rule
from webench.change.verdict import ContrastVerdict, MeasureVerdict, Shown, Word, judge_change
from webench.cli import __main__ as cli
from webench.cli import env
from webench.errors import InvalidChangeRule, NoVerdict
from webench.explain.models import ExplainAnswer, ExplainInput, ExplainManifest

ROOT = Path(__file__).resolve().parents[1]
UNITS_PER_USD = 256  # a power of 2, so that sums of dollars are as exact as sums of seconds


@dataclass(frozen=True)
class Made:
    seconds: float = 40.0
    usd: float = 0.25  # a quarter of it for the web
    quality: float = 0.7


Answers = Callable[[str, int, int], Made]
"""What an arm answers to a question (its number) with a setup (its number)."""


def taking(measure: str, units: float) -> Made:
    """An answer that takes ``units`` seconds, or as many 256ths of a dollar when ``measure`` is a cost."""
    return Made(seconds=units) if measure == "latency_s" else Made(usd=units / UNITS_PER_USD)


def given(
    answers: Answers, *, arms: tuple[str, ...] = ("old", "new"), questions: int = 40, setups: int = 1
) -> ExplainInput:
    """Every arm's answers, with a contrast of each later arm against the first."""
    asked = []
    for question in range(questions):
        for setup in range(setups):
            for arm in arms:
                made = answers(arm, question, setup)
                asked.append(
                    ExplainAnswer(
                        question_id=f"q{question}",
                        arm=arm,
                        setup=f"model-{setup}",
                        scores={"quality": made.quality},
                        model_cost_usd=made.usd * 0.75,
                        web_cost_usd=made.usd * 0.25,
                        latency_s=made.seconds,
                    )
                )
    reference, *later = arms
    manifest = {
        "benchmark": "Bench",
        "dataset": "made up",
        "arms": {arm: arm for arm in arms},
        "metrics": [{"name": "quality", "label": "Quality"}],
        "contrasts": [{"name": f"{arm} vs {reference}", "later": arm, "reference": reference} for arm in later],
    }
    return ExplainInput(manifest=ExplainManifest.model_validate(manifest), answers=asked)


def judged(answers: ExplainInput, by: ChangeRule) -> ContrastVerdict:
    (one,) = judge_change(answers, by)
    return one


def measured(one: ContrastVerdict, name: str) -> MeasureVerdict:
    (found,) = [measure for measure in one.measures if measure.measure == name]
    return found


def hidden_by_two_long_answers(arm: str, question: int, setup: int) -> Made:
    """38 answers get 20% faster. Two very long ones go one up and one down by far more seconds than all the others
    gain. Quality gains as much on the bad half as it loses on the good one, where a ratio would see a gain."""
    long = {0: (2000.0, 1400.0), 1: (2000.0, 2500.0)}
    before, after = long.get(question, (40.0, 32.0))
    good = question % 2 == 1
    quality = 0.0 if question == 0 else 0.8 if good else 0.1
    if arm == "old":
        return Made(seconds=before, quality=quality)
    return Made(seconds=after, quality=quality + (-0.05 if good else 0.05))


def rule_text(setting: str = "") -> str:
    """A rule file for 40 questions or more, with ``setting`` as a line of its own."""
    return f"""
description = "Made up."
measures = ["quality", "latency_s", "total_cost_usd"]
{setting}
alpha = 0.025
correction = "holm"
floors = {{ quality = -0.02 }}
floor_chance = 0.025
min_questions = 40
swaps = 12_000
resamples = 4_000
"""


@pytest.mark.parametrize(
    ("setting", "outcome", "word"),
    [
        pytest.param('time_and_cost = "typical"', nullcontext(), "KEEP", id="typical"),
        pytest.param('time_and_cost = "total"', nullcontext(), "NOT SHOWN", id="total"),
        pytest.param("", nullcontext(), "NOT SHOWN", id="left out"),
        pytest.param('time_and_cost = "median"', pytest.raises(InvalidChangeRule), None, id="another word"),
        pytest.param('time_and_cost = "Typical"', pytest.raises(InvalidChangeRule), None, id="a capital letter"),
    ],
)
def test_a_rule_file_says_what_time_and_cost_are_decided_on(
    tmp_path: Path, setting: str, outcome: AbstractContextManager[object], word: Word | None
) -> None:
    path = tmp_path / "rule.toml"
    path.write_text(rule_text(setting))
    with outcome:
        assert judged(given(hidden_by_two_long_answers), load_rule(path)).word == word


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd", "web_cost_usd", "model_cost_usd"])
@pytest.mark.parametrize(
    ("times", "typical", "ci95", "shown", "word"),
    [
        pytest.param((0.8, 0.8), -0.2, (-0.2, -0.2), "better", "KEEP", id="all alike less"),
        pytest.param((0.5, 0.8), -0.3675, (-0.411, -0.321), "better", "KEEP", id="less"),
        pytest.param((1.25, 1.25), 0.25, (0.25, 0.25), "worse", "DROP", id="all alike more"),
        pytest.param((0.8, 1.25), 0.0, (-0.065, 0.069), "not shown", "NOT SHOWN", id="equal, with a higher total"),
    ],
)
def test_the_typical_answers_change_decides_a_time_or_cost(
    measure: str, times: tuple[float, float], typical: float, ci95: tuple[float, float], shown: Shown, word: Word
) -> None:
    """A question's three answers change alike, so the range is that of 40 redrawn questions and not of 120 answers."""

    def answers(arm: str, question: int, setup: int) -> Made:
        today = 20.0 + 20 * (question // 2 % 5)
        return taking(measure, today if arm == "old" else today * times[question % 2])

    asked = given(answers, setups=3)
    by_typical, by_total = (
        judged(asked, rule("quality", measure, time_and_cost=setting, swaps=8_000)) for setting in ("typical", "total")
    )
    one, as_total = measured(by_typical, measure), measured(by_total, measure)
    assert (one.shown, by_typical.word, one.total_rose) == (shown, word, False)
    assert one.typical is not None
    assert one.typical.n == 120
    assert one.typical.mean_diff == pytest.approx(typical, abs=1e-4)
    assert one.typical.ci95 == pytest.approx(ci95, abs=0.1 * (ci95[1] - ci95[0]) + 1e-6)

    assert (as_total.typical, as_total.total_rose) == (None, False)
    assert measured(by_typical, "quality").typical is None
    decided = {"typical", "total_rose", "p", "shown", "close"}
    assert one.model_dump(exclude=decided) == as_total.model_dump(exclude=decided)


def test_a_gain_of_all_answers_that_two_very_long_ones_hide_is_shown_by_the_typical_answer() -> None:
    asked = given(hidden_by_two_long_answers)
    by_typical, by_total = (
        judged(asked, rule("quality", "latency_s", time_and_cost=setting, correction="bonferroni"))
        for setting in ("typical", "total")
    )
    assert (measured(by_total, "latency_s").shown, by_total.word) == ("not shown", "NOT SHOWN")
    assert (measured(by_typical, "latency_s").shown, by_typical.word) == ("better", "KEEP")
    assert measured(by_typical, "quality") == measured(by_total, "quality")
    assert by_typical.floors == by_total.floors


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd"])
@pytest.mark.parametrize(
    ("longest", "total_rose", "shown", "word"),
    [
        pytest.param(1151.0, False, "better", "KEEP", id="the total fell by 1"),
        pytest.param(1152.0, False, "better", "KEEP", id="the total stayed the same"),
        pytest.param(1153.0, True, "not shown", "NOT SHOWN", id="the total rose by 1"),
        pytest.param(1500.0, True, "not shown", "NOT SHOWN", id="the total rose by far"),
    ],
)
def test_a_lower_typical_answer_is_no_gain_when_the_total_rose(
    measure: str, longest: float, total_rose: bool, shown: Shown, word: Word
) -> None:
    """38 answers take 8 less each, 304 together. Two very long ones take 152 more, or about that."""

    def answers(arm: str, question: int, setup: int) -> Made:
        before, after = {0: (1000.0, 1152.0), 1: (1000.0, longest)}.get(question, (40.0, 32.0))
        return taking(measure, before if arm == "old" else after)

    one = judged(given(answers), rule(measure, time_and_cost="typical"))
    decided = measured(one, measure)
    assert (decided.shown, decided.total_rose, one.word) == (shown, total_rose, word)
    assert decided.typical is not None
    assert decided.typical.ci95[1] < -0.1


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd"])
def test_a_higher_typical_answer_is_worse_even_when_the_total_fell(measure: str) -> None:
    def answers(arm: str, question: int, setup: int) -> Made:
        before, after = (1000.0, 700.0) if question < 2 else (40.0, 50.0)
        return taking(measure, before if arm == "old" else after)

    one = judged(given(answers), rule(measure, time_and_cost="typical"))
    decided = measured(one, measure)
    assert decided.later_mean < decided.reference_mean
    assert (decided.shown, decided.total_rose, one.word) == ("worse", False, "DROP")


def test_many_answers_to_a_few_questions_count_as_a_few_draws() -> None:
    """Six questions that all lean one way do so by chance in 2 of 2^6 swaps, however many answers each has."""

    def answers(arm: str, question: int, setup: int) -> Made:
        long = 1100.0 if question % 2 else 900.0
        before, after = (1000.0, long) if setup == 0 else (40.0, 32.0)
        return Made(seconds=before if arm == "old" else after)

    def apart(arm: str, question: int, setup: int) -> Made:
        return answers(arm, *divmod(question, 10))

    by = rule("latency_s", time_and_cost="typical")
    of_six, of_sixty = (
        measured(judged(asked, by), "latency_s")
        for asked in (given(answers, questions=6, setups=10), given(apart, questions=60))
    )
    assert of_six.p == pytest.approx(0.03125, rel=0.12)
    assert of_six.shown == "not shown"
    assert of_sixty.p < 0.001
    assert of_sixty.shown == "better"


@pytest.mark.parametrize("measure", ["latency_s", "total_cost_usd"])
@pytest.mark.parametrize(("side", "zeros"), [("new", 3), ("old", 2)])
def test_answers_that_took_or_cost_nothing_leave_no_verdict_by_the_typical_answer(
    measure: str, side: str, zeros: int
) -> None:
    def answers(arm: str, question: int, setup: int) -> Made:
        if arm == side and question < zeros:
            return taking(measure, 0.0)
        return taking(measure, 40.0 if arm == "old" else 20.0)

    asked = given(answers)
    with pytest.raises(NoVerdict) as refused:
        judge_change(asked, rule(time_and_cost="typical"))
    reason = str(refused.value).replace("new vs old", "")
    assert re.search({"latency_s": "latency_s|response time", "total_cost_usd": "total.cost"}[measure], reason, re.I)
    assert re.search(rf"\b{side}\b", reason)
    assert re.search(rf"\b{zeros}\b", reason)
    assert re.search(r"\btotals?\b(?! cost)", reason, re.I)
    assert judged(asked, rule(time_and_cost="total")).word == "KEEP"


def test_every_measure_of_every_change_shares_the_bar_of_the_typical_answer() -> None:
    """Eight questions that all lean one way: a chance of 2 in 2^8 alone, and of six times that among six."""

    def answers(arm: str, question: int, setup: int) -> Made:
        before, after = (40.0, 28.0) if setup == 0 else (1000.0, 1020.0 if question % 2 else 970.0)
        return Made(seconds=after if arm == "new" else before)

    def first(by: ChangeRule, *others: str) -> MeasureVerdict:
        one, *rest = judge_change(given(answers, arms=("old", "new", *others), questions=8, setups=2), by)
        assert [other.word for other in rest] == ["NOT SHOWN"] * len(others)
        return measured(one, "latency_s")

    time_alone, all_three = rule("latency_s", time_and_cost="typical"), rule(time_and_cost="typical")
    alone = first(time_alone)
    assert alone.p == pytest.approx(0.0078, rel=0.25)
    assert alone.shown == "better"
    for among_six in (first(time_alone, *(f"alike-{n}" for n in range(5))), first(all_three, "alike")):
        assert among_six.p == pytest.approx(0.0469, rel=0.25)
        assert among_six.shown == "not shown"


def test_the_repos_own_rule_decides_time_and_cost_on_the_typical_answer() -> None:
    own = load_rule(ROOT / "change_rule.toml")
    assert own.time_and_cost == "typical"
    one = judged(given(hidden_by_two_long_answers), own.model_copy(update={"swaps": 12_000, "resamples": 4_000}))
    assert one.word == "KEEP"


def harness_run(path: Path, server: str, measure: str, units: Sequence[float]) -> Path:
    """A run with an answer to a question for each of ``units``: its seconds, or 500ths of a dollar for a cost."""
    config, answers = server_config(server), []
    for question, taken in enumerate(units):
        seconds, usd = (taken, 0.10) if measure == "latency_s" else (40.0, taken / 500)
        steps = [model_turn(usd * 0.8, latency_s=seconds), web_call(cost=usd * 0.2, latency_s=0.0)]
        answers.append(agent_response(f"q{question}", config, steps=steps))
    run_folder(path, [config], answers)
    for answer in answers:
        add_verdict(path, verdict(answer))
    return path


Taken = tuple[tuple[float, float], ...]
"""What each question's answer took before and after."""
LESS: Taken = ((20.0, 10.0), (100.0, 80.0)) * 25
MORE: Taken = ((20.0, 40.0), (100.0, 125.0)) * 25
LESS_BUT_IN_TOTAL: Taken = ((1000.0, 1300.0),) * 2 + ((40.0, 32.0),) * 48


@dataclass(frozen=True)
class Printed:
    """What the command has to print of answers that took ``taken`` of ``measure``."""

    measure: str
    taken: Taken
    line: str  # how the line of the measure starts
    percents: tuple[float, ...]  # by the typical answer: its change, the ends of its range, and the total's change
    said: str
    exit_code: int
    setting: str = "typical"


FASTER = Printed(
    measure="latency_s",
    taken=LESS,
    line="Response time: better",
    percents=(36.8, 40.8, 32.5, 25.0),
    said="the typical answer is faster",
    exit_code=0,
)
SLOWER = Printed(
    measure="latency_s",
    taken=MORE,
    line="Response time: worse",
    percents=(58.1, 48.0, 68.9, 37.5),
    said="the typical answer is slower",
    exit_code=1,
)
ROSE = r"\btotal\b[^\n]*\brose\b"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(FASTER, id="faster"),
        pytest.param(SLOWER, id="slower"),
        pytest.param(
            replace(FASTER, measure="total_cost_usd", line="Total cost: better", said="the typical answer is cheaper"),
            id="cheaper",
        ),
        pytest.param(
            replace(SLOWER, measure="total_cost_usd", line="Total cost: worse", said="the typical answer is dearer"),
            id="dearer",
        ),
        pytest.param(
            Printed("latency_s", LESS_BUT_IN_TOTAL, "Response time: not shown", (18.4, 5.5), ROSE, 1),
            id="the total rose",
        ),
        pytest.param(
            replace(FASTER, percents=(25.0,), said="time and cost", setting="total"), id="decided on the total"
        ),
    ],
)
def test_the_command_prints_the_typical_change_beside_the_total_and_names_what_decided(
    case: Printed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(env, "run_env", lambda root: {})
    rule_file = tmp_path / "rule.toml"
    rule_file.write_text(rule_text(f'time_and_cost = "{case.setting}"'))
    today = harness_run(tmp_path / "today", "nimble-mcp", case.measure, [before for before, _ in case.taken])
    new = harness_run(tmp_path / "new", "webrouter-mcp", case.measure, [after for _, after in case.taken])
    command = ["try", "--run", str(today), "--run", str(new), "--rule", str(rule_file)]
    assert cli.run(command, root=ROOT) == case.exit_code

    out = capsys.readouterr().out.replace(str(tmp_path), "")
    assert re.search(rf"{case.line}\b[^\n]*\bp\b", out)
    assert re.search(case.said, out, re.IGNORECASE)
    numbers = [float(number) for number in re.findall(r"\d+(?:\.\d+)?", out)]
    for percent in case.percents:
        assert any(number == pytest.approx(percent, abs=1.0) for number in numbers), percent
    decided_on = re.search(r"time and cost[^\n]*? on the (typical|total)\b", out, re.IGNORECASE)
    assert decided_on is not None
    assert decided_on[1] == case.setting
    assert bool(re.search(ROSE, out)) == (case.said == ROSE)
    for word in ("faster", "slower", "cheaper", "dearer"):
        assert out.count(word) == out.count(f"typical answer is {word}")
