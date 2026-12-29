"""``price_trial``: what a trial will cost, by what earlier answers cost, and whether it is worth starting."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

from tests.harness_fakes import fake_version
from tests.trial_asking_fakes import Asker, change, numbered, write_experiment
from tests.trial_command_fakes import Before, amounts, earlier_run, lacks_shares, trial_project
from tests.trial_fakes import OPUS, SONNET
from webench.trial.estimate import price_trial
from webench.trial.plan import plan_trial

SECOND = Path("runs/agent/second")
BOTH_MODELS = {"models": (SONNET, OPUS)}


@dataclass(frozen=True)
class Trial:
    questions: int
    before: tuple[Before, ...]
    fields: Mapping[str, Any]
    second: tuple[Before, ...] = ()  # in an earlier folder of its own
    judge_usd: float = 0.04


@dataclass(frozen=True)
class Price:
    answers: int
    per_answer: Mapping[str, float] = field(default_factory=dict)  # by model
    answers_usd: float = 0.0
    judging_usd: float = 0.0
    total_usd: float = 0.0


@pytest.mark.parametrize(
    ("trial", "price"),
    [
        pytest.param(
            Trial(4, (Before(), Before(model=OPUS)), {**BOTH_MODELS, "repeats": 2}),
            Price(32, {SONNET: 0.10, OPUS: 0.10}, answers_usd=3.20, judging_usd=1.28, total_usd=4.48),
            id="4 questions, 2 sides, 2 models, twice",
        ),
        pytest.param(
            Trial(
                5,
                (
                    Before(today_usd=(0.10, 0.02), changed_usd=(0.14, 0.04)),
                    Before(today_usd=(0.30, 0.05), changed_usd=(0.40, 0.15), model=OPUS),
                ),
                {**BOTH_MODELS, "changes": [change("faster", 21), change("cheaper", 22)]},
                judge_usd=0.10,
            ),
            Price(30, {SONNET: 0.15, OPUS: 0.45}, answers_usd=9.00, judging_usd=3.00, total_usd=12.00),
            id="each model at what both of its sides cost before",
        ),
        pytest.param(
            Trial(
                4,
                (Before(), Before(today_usd=(0.25, 0.05), changed_usd=(0.25, 0.05), harness="codex", questions=4)),
                BOTH_MODELS,
            ),
            Price(16, {SONNET: 0.10, OPUS: 0.15}, answers_usd=2.00, judging_usd=0.64, total_usd=2.64),
            id="another assistant's answers count only for a model that never answered",
        ),
        pytest.param(
            Trial(
                4,
                (Before(),),
                {**BOTH_MODELS, "earlier": (Path("runs/agent/earlier"), SECOND)},
                second=(Before(today_usd=(0.20, 0.10), changed_usd=(0.20, 0.10), model=OPUS),),
            ),
            Price(16, {SONNET: 0.10, OPUS: 0.30}, answers_usd=3.20, judging_usd=0.64, total_usd=3.84),
            id="two earlier folders",
        ),
        pytest.param(
            Trial(4, (Before(unpriced=4),), {}),
            Price(8, {SONNET: 0.10}, answers_usd=0.80, judging_usd=0.32, total_usd=1.12),
            id="an answer of unknown cost isn't a cheap one",
        ),
    ],
)
def test_a_trial_is_priced_by_what_the_same_assistant_and_model_cost_before(
    tmp_path: Path, trial: Trial, price: Price
) -> None:
    root = trial_project(tmp_path, numbered(trial.questions), *trial.before, judge_usd=trial.judge_usd)
    if trial.second:
        earlier_run(root, *trial.second, name=SECOND.name)
    plan = plan_trial(root, write_experiment(root, **trial.fields), version=fake_version)

    estimate = price_trial(root, plan)

    configs = {name: config.model for planned in plan.sides for name, config in planned.configs.items()}
    assert estimate.answers == price.answers
    assert estimate.per_answer_usd.keys() == configs.keys()
    for name, model in configs.items():
        assert estimate.per_answer_usd[name] == pytest.approx(price.per_answer[model])
    assert estimate.judge_usd == trial.judge_usd
    assert estimate.answers_usd == pytest.approx(price.answers_usd)
    assert estimate.judging_usd == pytest.approx(price.judging_usd)
    assert estimate.total_usd == pytest.approx(price.total_usd)
    assert (estimate.chances.questions, estimate.chances.earlier_questions) == (trial.questions, 12)


FAR_ABOVE, FAR_BELOW = -0.5, -0.001  # gains in time, of answers that take up to 15% more or less
EIGHTH = Before(today_usd=(0.0625, 0.0625), changed_usd=(0.0625, 0.0625))
Bar = Callable[[float], float]


def half(chance: float) -> float:
    return 0.5


@pytest.mark.parametrize(
    ("gains", "bar", "max_usd", "begun", "refused"),
    [
        pytest.param({"faster": FAR_BELOW}, half, 100.0, False, "chances", id="a gain lost in the spread"),
        pytest.param({"faster": -0.3, "quicker": -0.25}, half, 100.0, False, "chances", id="neither is kept often"),
        pytest.param({"faster": FAR_BELOW, "quicker": FAR_ABOVE}, half, 100.0, False, "", id="one of two is"),
        pytest.param({"faster": -0.25}, lambda chance: chance, 100.0, False, "", id="kept just often enough"),
        pytest.param(
            {"faster": -0.25}, lambda chance: chance + 0.001, 100.0, False, "chances", id="not quite often enough"
        ),
        pytest.param({"faster": FAR_ABOVE}, half, 7.50, False, "", id="costs what it may"),
        pytest.param({"faster": FAR_ABOVE}, half, 7.49, False, "cost", id="costs a cent more"),
        pytest.param({"faster": FAR_BELOW}, half, 7.49, False, "chances and cost", id="both"),
        pytest.param({"faster": FAR_BELOW}, half, 7.49, True, "", id="both, of a trial that has begun"),
    ],
)
def test_a_trial_that_can_hardly_show_its_gain_or_costs_too_much_isnt_worth_starting(
    tmp_path: Path, gains: dict[str, float], bar: Bar, max_usd: float, begun: bool, refused: str
) -> None:
    """20 answers at $0.125, each judged for $0.25, are $7.50. ``bar`` makes ``min_keep_chance`` from the best chance
    of any change."""
    root = trial_project(tmp_path, numbered(10), EIGHTH, judge_usd=0.25)
    changes = [change(name, 21 + n, best_gain={"latency_s": gain}) for n, (name, gain) in enumerate(gains.items())]

    def written(**fields: Any) -> Any:
        return plan_trial(root, write_experiment(root, changes=changes, **fields), version=fake_version)

    before = price_trial(root, written(max_usd=100.0)).chances
    chances = {name: before.keep_at_best(name) for name in gains}
    bars = {"min_keep_chance": bar(max(chances.values()))}
    if begun:
        assert Asker().ask(written(max_usd=100.0, **bars)).finished

    refusals = price_trial(root, written(max_usd=max_usd, **bars)).refusals

    text = "\n".join(refusals)
    assert bool(refusals) == bool(refused)
    assert ("don't run" in text.lower()) == ("chances" in refused)
    if "chances" in refused:
        assert [name for name in gains if name not in text] == []
        assert lacks_shares(text, [*chances.values()]) == []
    assert ({7.50, 7.49} <= amounts(text)) == ("cost" in refused)
