"""What a trial's answers and verdicts have cost, and what the next answer of each side may cost."""

import itertools
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import fmean

from webench.models import Record, Response, Verdict
from webench.store import RunFolder, read_jsonl
from webench.validation.stage_spend import stage_spend, total

ENOUGH_ANSWERS = 5  # of a config, for their mean to say what its next one will cost


class Spending(Record):
    spent_usd: float
    per_answer_usd: dict[str, float]  # what the next answer of each config, by hash, is expected to cost


@dataclass(frozen=True)
class _AnswerCost:
    known_usd: float
    is_whole: bool  # False: a part of it, or all, isn't known


def _answer_costs(responses: Iterable[Response]) -> list[_AnswerCost]:
    """What each answer of one config cost, with the attempts thrown away before it: they are stored right before it,
    as sent at the same time. Nobody knows what a lost answer cost."""
    costs = []
    for _, attempts in itertools.groupby(responses, key=lambda one: (one.prompt_id, one.started_at)):
        answer = list(attempts)
        steps = [step.cost_usd for attempt in answer for step in attempt.steps]
        known = [usd for usd in steps if usd is not None]
        costs.append(_AnswerCost(sum(known), len(known) == len(steps) and answer[-1].status != "our_error"))
    return costs


def trial_spending(
    folders: Sequence[RunFolder],
    prompt_ids: Collection[str],
    per_answer_usd: Mapping[str, float],
    judge_usd: float,
    judge_web_usd: float,
) -> Spending:
    """Every attempt and verdict of the configs of ``per_answer_usd`` in ``folders`` counts. One whose cost isn't known
    counts as its expected cost, and never as less than what is known of it. A config's answer is expected to cost its
    ``per_answer_usd``, and once it gave enough of them what they cost on average; a verdict, ``judge_usd``. Of that,
    ``judge_web_usd`` is what no verdict's own cost holds, so it is added to a known one."""
    known = total(
        spend for folder in folders for spend in stage_spend(folder, prompt_ids, per_answer_usd.keys()).values()
    )
    responses = [response for folder in folders for response in read_jsonl(folder.responses, Response)]
    verdicts = [
        verdict
        for folder in folders
        for version in folder.scorer_versions()
        for verdict in read_jsonl(folder.verdicts(version), Verdict)
    ]
    guessed = sum(judge_usd if verdict.cost_usd is None else judge_web_usd for verdict in verdicts)
    expected = dict(per_answer_usd)
    for config_hash in expected:
        costs = _answer_costs(one for one in responses if one.vendor_config_hash == config_hash)
        whole = [cost.known_usd for cost in costs if cost.is_whole]
        if whole and len(costs) >= ENOUGH_ANSWERS:
            expected[config_hash] = fmean(whole)
        guessed += sum(max(expected[config_hash] - cost.known_usd, 0.0) for cost in costs if not cost.is_whole)
    return Spending(spent_usd=known.total_usd + guessed, per_answer_usd=expected)
