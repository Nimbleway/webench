"""How much more, or less, the candidate's answers cost and take than the base's, over every model at once. One
question's answers from several models can move together, so every interval draws whole questions. An answer's cost and
time are those of all its tries, so the answers compared are ``rules.with_every_try``'s.

Two measures, because each hides something. ``typical`` averages each answer's ratio on the log scale: it is steady
enough to decide on, but a few very slow or dear answers hardly move it. ``total`` compares the sums: it shows those
answers, and swings with them.

An answer that never came has a model turn whose cost nobody told us. That turn is assumed to have cost at least what
the model's cheapest other answer on that side did, of those that cost anything, and at most its dearest or its whole
budget. The comparison is made twice around it (``Assumed``)."""

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence

from webench.compare import Scored
from webench.models import Record, Response, ResponseStatus, StepKind
from webench.stats import ratio_bootstrap

Answers = Mapping[str, Sequence[tuple[Response, Response]]]  # by question: each model's (candidate, base) answers


class Share(Record):
    """A change as a share: 0.1 is 10% more on the candidate, -0.1 is 10% less."""

    change: float
    ci95: tuple[float, float]


class Change(Record):
    questions: int
    pairs: int  # one answer on each side by one model
    base: float  # mean per answer: dollars or seconds
    candidate: float
    typical: Share
    total: Share
    typical_pairs: int = 0  # the pairs ``typical`` averages: above 0 on both sides
    unpriced_steps: int = 0  # paid steps of those answers with no known price, counted as free
    # Both are for answers that never came, and stay unset when a web call has no known price either.
    assumed: "Assumed | None" = None
    without_bounds: int = 0  # those whose model has no other answer there that cost anything; then none is assumed


class Assumed(Record):
    """The comparison with the unknown model turn of every answer that never came at either end of its range.
    ``least_usd`` and ``most_usd`` are the lowest and the highest end over the models, before what is known of an
    answer is added."""

    answers: int
    least_usd: float
    most_usd: float
    favourable: Change  # the candidate's turns at the least, the base's at the most
    unfavourable: Change


class UnknownCost(Record):
    """What keeps the cost of some answers from being compared, counted as in ``Change``."""

    unpriced_steps: int
    without_bounds: int  # 0 when a web call has no known price


class _LateAnswers(Record):
    """The answers of one agent config that never came."""

    count: int
    others: list[float]  # what each of its other answers cost, of those that cost anything


def cost_change(
    pairs: Sequence[tuple[str, str]], scored: Scored, *, budgets: Mapping[str, float], seed: int, resamples: int
) -> Change | None:
    """What an answer cost, model and web. ``pairs`` are (candidate, base) agent config hashes, ``budgets`` what each
    agent config may spend on an answer. A failed answer counts: it was paid for. None when no pair of answers cost
    something on both sides."""
    answers = _answers(pairs, scored, "ok", "vendor_error")
    unpriced = _unpriced_steps(answers)
    change = _change(answers, _cost_with({}), seed=seed, resamples=resamples, unpriced_steps=len(unpriced))
    if change is None or not unpriced or "web_call" in unpriced:
        return change
    return _around_late_answers(change, answers, pairs, budgets, seed=seed, resamples=resamples)


def unknown_cost(pairs: Sequence[tuple[str, str]], scored: Scored) -> UnknownCost | None:
    """What keeps the cost of the answers ``cost_change`` takes from being compared; None when nothing of it is unknown,
    or it can be assumed."""
    answers = _answers(pairs, scored, "ok", "vendor_error")
    unpriced = _unpriced_steps(answers)
    if "web_call" in unpriced:
        return UnknownCost(unpriced_steps=len(unpriced), without_bounds=0)
    if without_bounds := _without_bounds(_late_answers(answers)):
        return UnknownCost(unpriced_steps=len(unpriced), without_bounds=without_bounds)
    return None


def _unpriced_steps(answers: Answers) -> list[StepKind]:
    """The kind of each step with no known cost."""
    return [
        step.kind
        for answered in answers.values()
        for both in answered
        for response in both
        for step in response.steps
        if step.cost_usd is None
    ]


def _late_answers(answers: Answers) -> dict[str, _LateAnswers]:
    """By agent config, of those with an answer whose model turn has no known cost."""
    late: Counter[str] = Counter()
    others: defaultdict[str, list[float]] = defaultdict(list)
    for response in (response for answered in answers.values() for both in answered for response in both):
        costs = [step.cost_usd for step in response.steps if step.cost_usd is not None]
        if len(costs) < len(response.steps):
            late[response.vendor_config_hash] += 1
        elif (usd := math.fsum(costs)) > 0:
            others[response.vendor_config_hash].append(usd)
    return {config_hash: _LateAnswers(count=count, others=others[config_hash]) for config_hash, count in late.items()}


def _without_bounds(late: Mapping[str, _LateAnswers]) -> int:
    return sum(found.count for found in late.values() if not found.others)


def _around_late_answers(
    change: Change,
    answers: Answers,
    pairs: Sequence[tuple[str, str]],
    budgets: Mapping[str, float],
    *,
    seed: int,
    resamples: int,
) -> Change:
    """``change`` with what is ``assumed`` of the answers whose model turn has no known cost, or how many of them are
    ``without_bounds``."""
    late = _late_answers(answers)
    if without_bounds := _without_bounds(late):
        return change.model_copy(update={"without_bounds": without_bounds})
    least = {config_hash: min(found.others) for config_hash, found in late.items()}
    most = {config_hash: max(budgets[config_hash], *found.others) for config_hash, found in late.items()}
    bases = {base for _, base in pairs}
    at_best = {config_hash: (most if config_hash in bases else least)[config_hash] for config_hash in late}
    at_worst = {config_hash: (least if config_hash in bases else most)[config_hash] for config_hash in late}
    favourable = _change(answers, _cost_with(at_best), seed=seed, resamples=resamples)
    unfavourable = _change(answers, _cost_with(at_worst), seed=seed, resamples=resamples)
    assert favourable is not None and unfavourable is not None  # every answer costs at least what it does in ``change``
    assumed = Assumed(
        answers=sum(found.count for found in late.values()),
        least_usd=min(least.values()),
        most_usd=max(most.values()),
        favourable=favourable,
        unfavourable=unfavourable,
    )
    return change.model_copy(update={"assumed": assumed})


def _cost_with(unknown_usd: Mapping[str, float]) -> Callable[[Response], float]:
    """What an answer cost, with each step of unknown cost at its agent config's ``unknown_usd``, or free."""
    return lambda answer: math.fsum(
        unknown_usd.get(answer.vendor_config_hash, 0.0) if step.cost_usd is None else step.cost_usd
        for step in answer.steps
    )


def time_change(pairs: Sequence[tuple[str, str]], scored: Scored, *, seed: int, resamples: int) -> Change | None:
    """How long an answer took, less its waits on our own side. ``pairs`` are (candidate, base) agent config hashes. A
    failed answer counts: its steps took that time. None when no pair of answers took any time on both sides."""
    answers = _answers(pairs, scored, "ok", "vendor_error")
    return _change(
        answers,
        lambda answer: math.fsum(step.latency_s - (step.wait_s or 0.0) for step in answer.steps),
        seed=seed,
        resamples=resamples,
    )


def _answers(pairs: Sequence[tuple[str, str]], scored: Scored, *statuses: ResponseStatus) -> Answers:
    """The answers of the pairs whose two final responses both have one of ``statuses``."""
    answers: dict[str, list[tuple[Response, Response]]] = {}
    for prompt in scored.prompts:
        for candidate_hash, base_hash in pairs:
            candidate = scored.finals.get((prompt.id, candidate_hash))
            base = scored.finals.get((prompt.id, base_hash))
            if candidate is None or base is None:
                continue
            if candidate.status in statuses and base.status in statuses:
                answers.setdefault(prompt.id, []).append((candidate, base))
    return answers


def _change(
    answers: Answers, measure: Callable[[Response], float], *, seed: int, resamples: int, unpriced_steps: int = 0
) -> Change | None:
    """How the answers' ``measure`` changed. None when no pair is above 0 on both sides."""
    amounts = {
        question: [(measure(candidate), measure(base)) for candidate, base in answered]
        for question, answered in answers.items()
    }
    sums = {
        question: (math.fsum(candidate for candidate, _ in both), math.fsum(base for _, base in both))
        for question, both in amounts.items()
    }
    logs = {
        question: ratios
        for question, both in amounts.items()
        if (ratios := [math.log(candidate / base) for candidate, base in both if candidate > 0 and base > 0])
    }
    if not logs:
        return None
    total = ratio_bootstrap(sums, seed=seed, resamples=resamples)
    typical = ratio_bootstrap(
        {question: (math.fsum(ratios), len(ratios)) for question, ratios in logs.items()},
        seed=seed,
        resamples=resamples,
    )
    n_pairs = sum(len(both) for both in amounts.values())
    return Change(
        questions=len(amounts),
        pairs=n_pairs,
        base=math.fsum(base for _, base in sums.values()) / n_pairs,
        candidate=math.fsum(candidate for candidate, _ in sums.values()) / n_pairs,
        typical=Share(
            change=math.expm1(typical.ratio), ci95=(math.expm1(typical.ci95[0]), math.expm1(typical.ci95[1]))
        ),
        total=Share(change=total.ratio - 1, ci95=(total.ci95[0] - 1, total.ci95[1] - 1)),
        typical_pairs=sum(len(ratios) for ratios in logs.values()),
        unpriced_steps=unpriced_steps,
    )
