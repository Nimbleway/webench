"""Whatever a lost answer really cost, as long as it is inside the assumed range, the cost limit had it right: it said
``failed`` only if every such cost fails it, and ``passed`` only if every such cost passes."""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import count
from pathlib import Path

from tests.test_validation_late_cost import GPT, LATE, SONNET, Costs, costing, questions, sides
from tests.test_validation_late_cost_limits import on_cost
from tests.test_validation_report import report
from webench.models import AgentConfig
from webench.validation.report import ValidationReport

CASES = 80
LIMITS = (0.02, 0.05, 0.12, 0.3, 0.6, 1.0, 2.0)
Spent = Mapping[tuple[AgentConfig, str], Costs]  # by agent config and kind of question


@dataclass(frozen=True)
class Range:
    """What a lost answer may have cost."""

    least: float
    most: float

    def between(self, rng: random.Random) -> float:
        return math.exp(rng.uniform(math.log(self.least), math.log(self.most)))


def random_costs(rng: random.Random) -> Spent:
    """One or two models' answers to one or two kinds of question, the candidate's a factor dearer or cheaper. On one
    side or both, one or two of each kind never came. In every other case one of each kind cost nothing. At least two
    of each kind cost something."""
    kinds = {"q": rng.randint(5, 12)} | ({"s": rng.randint(5, 9)} if rng.random() < 0.5 else {})
    factor, noise = rng.choice((0.4, 0.8, 1.0, 1.15, 1.4, 3.0)), rng.choice((0.01, 0.1, 0.5))
    losing, some_free = rng.choice((("base",), ("candidate",), ("base", "candidate"))), rng.random() < 0.5
    spent: dict[tuple[AgentConfig, str], Costs] = {}
    for model in (SONNET, GPT)[: rng.randint(1, 2)]:
        base, candidate = sides(rng.choice((0.05, 0.15, 0.50)), model)
        for kind, asked in kinds.items():
            usual = [0.10 * math.exp(rng.gauss(0, noise)) for _ in range(asked)]
            for config, times in ((base, 1.0), (candidate, factor)):
                costs: list[float | None] = [usd * times * math.exp(rng.gauss(0, noise)) for usd in usual]
                free, *lost = rng.sample(range(asked), rng.randint(2, 3))
                if some_free:
                    costs[free] = 0.0
                if config.side in losing:
                    costs = [LATE if question in lost else usd for question, usd in enumerate(costs)]
                spent[config, kind] = costs
    return spent


def assumed(config: AgentConfig, costs: Costs) -> Range:
    """The range of a kind of question, which is inside its model's."""
    paid = [usd for usd in costs if usd]
    return Range(least=min(paid), most=max(config.budget_usd, *paid))


def with_lost_ones_at(spent: Spent, cost: Callable[[AgentConfig, Range], float]) -> Spent:
    return {
        (config, kind): [cost(config, assumed(config, costs)) if usd is None else usd for usd in costs]
        for (config, kind), costs in spent.items()
    }


def known_costs(rng: random.Random, spent: Spent) -> list[Spent]:
    """``spent`` with every lost answer at a cost inside its range: at the ends that favour the candidate, at the
    others, and twice anywhere between."""
    return [
        with_lost_ones_at(spent, lambda config, found: found.most if config.side == "base" else found.least),
        with_lost_ones_at(spent, lambda config, found: found.least if config.side == "base" else found.most),
        *(with_lost_ones_at(spent, lambda _, found: found.between(rng)) for _ in range(2)),
    ]


def reported(folder: Path, spent: Spent) -> ValidationReport:
    folder.mkdir()
    asked = {kind: len(costs) for (_, kind), costs in spent.items()}
    return report(
        folder,
        *(costing(config, costs, kind) for (config, kind), costs in spent.items()),
        configs=tuple(dict.fromkeys(config for config, _ in spent)),
        prompts=questions(asked["q"], search=asked.get("s", 0)),
        stage="full",
        scorer_version=None,
        resamples=200,
    )


def as_a_whole(made: ValidationReport) -> ValidationReport:
    """The report without its groups: one that is past the limit only at some of the costs doesn't keep a pass away."""
    return made.model_copy(update={"groups": []})


def said_otherwise(limit: float, verdict: str, known: Sequence[ValidationReport]) -> list[str]:
    """What the limit says of the reports whose costs are all known, where that isn't ``verdict``."""
    told = known if verdict == "failed" else [as_a_whole(made) for made in known]
    found = [on_cost(made, max_cost_rise=limit).verdict for made in told]
    return [other for other in found if other != verdict]


def test_the_cost_limit_decides_nothing_that_a_cost_inside_the_assumed_range_would_undo(tmp_path: Path) -> None:
    """The two counts at the end keep the property from holding because nothing was ever decided."""
    rng = random.Random(20261228)
    folders = (tmp_path / str(number) for number in count())
    decided: list[str] = []
    undone: list[tuple[int, float, str, list[str]]] = []
    for case in range(CASES):
        spent = random_costs(rng)
        made = reported(next(folders), spent)
        known = [reported(next(folders), costs) for costs in known_costs(rng, spent)]
        verdicts = {limit: on_cost(made, max_cost_rise=limit).verdict for limit in LIMITS}
        for limit, verdict in verdicts.items():
            if verdict == "not_shown":
                continue
            decided.append(verdict)
            if others := said_otherwise(limit, verdict, known):
                undone.append((case, limit, verdict, others))
    assert undone == []
    assert (decided.count("failed") > 30, decided.count("passed") > 30) == (True, True)
