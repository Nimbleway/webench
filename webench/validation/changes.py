"""How much more, or less, the candidate's answers cost and take than the base's, over every model at once. One
question's answers from several models can move together, so every interval draws whole questions.

Two measures, because each hides something. ``typical`` averages each answer's ratio on the log scale: it is steady
enough to decide on, but a few very slow or dear answers hardly move it. ``total`` compares the sums: it shows those
answers, and swings with them."""

import math
from collections.abc import Callable, Mapping, Sequence

from webench.compare import Scored
from webench.models import Record, Response, ResponseStatus, Step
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


def cost_change(pairs: Sequence[tuple[str, str]], scored: Scored, *, seed: int, resamples: int) -> Change | None:
    """What an answer cost, model and web. ``pairs`` are (candidate, base) agent config hashes. A failed answer counts:
    it was paid for. None when no pair of answers cost something on both sides."""
    answers = _answers(pairs, scored, "ok", "vendor_error")
    unpriced = sum(
        step.cost_usd is None
        for answered in answers.values()
        for both in answered
        for response in both
        for step in response.steps
    )
    return _change(answers, lambda step: step.cost_usd or 0.0, seed=seed, resamples=resamples, unpriced_steps=unpriced)


def time_change(pairs: Sequence[tuple[str, str]], scored: Scored, *, seed: int, resamples: int) -> Change | None:
    """How long an answer took, less its waits on our own side. ``pairs`` are (candidate, base) agent config hashes. A
    failed answer counts: its steps took that time. None when no pair of answers took any time on both sides."""
    answers = _answers(pairs, scored, "ok", "vendor_error")
    return _change(answers, lambda step: step.latency_s - (step.wait_s or 0.0), seed=seed, resamples=resamples)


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
    answers: Answers, measure: Callable[[Step], float], *, seed: int, resamples: int, unpriced_steps: int = 0
) -> Change | None:
    """How the answers' ``measure``, summed over each one's steps, changed. None when no pair is above 0 on both
    sides."""
    amounts = {
        question: [
            (math.fsum(map(measure, candidate.steps)), math.fsum(map(measure, base.steps)))
            for candidate, base in answered
        ]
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
