"""Where a cost difference comes from. Every split here is arithmetic on recorded costs: its parts add up to the
difference they split. It says which spending changed, not what the spending bought."""

import math
import statistics
from collections.abc import Sequence

from webench.explain.models import ExplainAnswer
from webench.explain.pairs import Pair, total_cost
from webench.explain.usage import Choice, choice
from webench.models import Record


class CostPart(Record):
    """One kind of web call's cost per answer in each arm. ``choice`` None: web cost no call accounts for."""

    choice: Choice | None
    later_usd: float
    reference_usd: float
    change_usd: float


class VolumeAndPrice(Record):
    """A cost change split between how many units each answer used and what a unit cost. Each part is its average over
    the two orders of changing one and then the other (the Shapley split of two factors), so they add up."""

    unit: str
    later_units: float  # per answer
    reference_units: float
    later_unit_usd: float
    reference_unit_usd: float
    from_volume_usd: float
    from_price_usd: float


class CostAccount(Record):
    """A contrast's cost change per answer, over the pairs whose costs are all known."""

    pairs: int
    left_out: int  # pairs with a cost not known
    total_change_usd: float
    web_change_usd: float
    model_change_usd: float
    web_parts: list[CostPart]  # largest change first; they add up to web_change_usd
    web_split: VolumeAndPrice | None  # None when an arm sent no working call, or knows no price
    model_split: VolumeAndPrice | None  # by model turn, else by thousand tokens; None when neither is counted


def _per_answer(answers: Sequence[ExplainAnswer]) -> dict[Choice | None, float]:
    """Web cost per answer by kind of call, and under None what the calls' own costs don't account for."""
    costs: dict[Choice | None, list[float]] = {}
    for answer in answers:
        known = [(choice(call), call.cost_usd) for call in answer.calls if call.cost_usd is not None]
        for kind, cost in known:
            costs.setdefault(kind, []).append(cost)
        costs.setdefault(None, []).append((answer.web_cost_usd or 0.0) - math.fsum(cost for _, cost in known))
    return {kind: math.fsum(values) / len(answers) for kind, values in costs.items()}


def _web_parts(later: Sequence[ExplainAnswer], reference: Sequence[ExplainAnswer]) -> list[CostPart]:
    after, before = _per_answer(later), _per_answer(reference)
    parts = [
        CostPart(
            choice=kind,
            later_usd=after.get(kind, 0.0),
            reference_usd=before.get(kind, 0.0),
            change_usd=after.get(kind, 0.0) - before.get(kind, 0.0),
        )
        for kind in {**after, **before}
    ]
    spent = [part for part in parts if max(abs(part.later_usd), abs(part.reference_usd)) > 1e-9]
    return sorted(spent, key=lambda part: (-abs(part.change_usd), str(part.choice)))


def _volume_and_price(
    unit: str, later_units: float, reference_units: float, later_usd: float, reference_usd: float
) -> VolumeAndPrice | None:
    """None when an arm used no unit: it has no unit price."""
    if not later_units or not reference_units:
        return None
    later_price, reference_price = later_usd / later_units, reference_usd / reference_units
    return VolumeAndPrice(
        unit=unit,
        later_units=later_units,
        reference_units=reference_units,
        later_unit_usd=later_price,
        reference_unit_usd=reference_price,
        from_volume_usd=(later_units - reference_units) * (later_price + reference_price) / 2,
        from_price_usd=(later_price - reference_price) * (later_units + reference_units) / 2,
    )


def _working_calls(answers: Sequence[ExplainAnswer], web_usd: float) -> float:
    """Per answer, those that were sent. None count when they cost ``web_usd`` 0 because no price is known, as a
    model's built-in searches do: $0 isn't their price."""
    sent = [call for answer in answers for call in answer.calls if call.role == "work" and call.status != "refused"]
    if not web_usd and all(call.cost_usd is None for call in sent):
        return 0.0
    return len(sent) / len(answers)


def _model_split(
    later: Sequence[ExplainAnswer], reference: Sequence[ExplainAnswer], later_usd: float, reference_usd: float
) -> VolumeAndPrice | None:
    turns = [[answer.model_turns for answer in side] for side in (later, reference)]
    tokens = [[None if a.tokens is None else a.tokens / 1000 for a in side] for side in (later, reference)]
    for unit, counted in (("model turns", turns), ("thousand tokens", tokens)):
        sides = [[value for value in side if value is not None] for side in counted]
        if all(len(side) == len(later) for side in sides):
            return _volume_and_price(
                unit, statistics.fmean(sides[0]), statistics.fmean(sides[1]), later_usd, reference_usd
            )
    return None


def cost_account(pairs: Sequence[Pair]) -> CostAccount | None:
    """None when no pair has every cost."""
    costed = [p for p in pairs if total_cost(p.later) is not None and total_cost(p.reference) is not None]
    if not costed:
        return None
    later, reference = [pair.later for pair in costed], [pair.reference for pair in costed]
    web = [statistics.fmean(answer.web_cost_usd or 0.0 for answer in side) for side in (later, reference)]
    model = [statistics.fmean(answer.model_cost_usd or 0.0 for answer in side) for side in (later, reference)]
    return CostAccount(
        pairs=len(costed),
        left_out=len(pairs) - len(costed),
        total_change_usd=(web[0] + model[0]) - (web[1] + model[1]),
        web_change_usd=web[0] - web[1],
        model_change_usd=model[0] - model[1],
        web_parts=_web_parts(later, reference),
        web_split=_volume_and_price(
            "working web calls", _working_calls(later, web[0]), _working_calls(reference, web[1]), web[0], web[1]
        ),
        model_split=_model_split(later, reference, model[0], model[1]),
    )
