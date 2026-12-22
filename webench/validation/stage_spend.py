"""What a validation stage has spent, read back from its folder: answers and judging, every attempt included.

A stage pays for every question it asks, over every attempt, less what the stages before it recorded spending when
they ended: so it pays for the questions it adds, and for an earlier stage's question it asks again, and no money is
counted twice. Every response line is a paid attempt (a discarded one too), and so is every verdict line,
so both are summed whole, never only the final ones. The run's own agent configs only: a folder outlives a
candidate, and an earlier one's answers aren't this run's.
"""

from collections.abc import Collection, Iterable

from webench.models import Record, Response, Verdict
from webench.spend import SpendMeter
from webench.store import RunFolder, read_jsonl


class StageSpend(Record):
    """USD spent, and how many calls have no known cost (counted apart, never as 0)."""

    answers_usd: float
    judging_usd: float
    unknown: int = 0

    @property
    def total_usd(self) -> float:
        return self.answers_usd + self.judging_usd

    def plus(self, other: "StageSpend") -> "StageSpend":
        return StageSpend(
            answers_usd=round(self.answers_usd + other.answers_usd, 6),
            judging_usd=round(self.judging_usd + other.judging_usd, 6),
            unknown=self.unknown + other.unknown,
        )

    def less(self, earlier: "StageSpend") -> "StageSpend":
        """What was spent after ``earlier`` was recorded; never below nothing."""
        return StageSpend(
            answers_usd=round(max(0.0, self.answers_usd - earlier.answers_usd), 6),
            judging_usd=round(max(0.0, self.judging_usd - earlier.judging_usd), 6),
            unknown=max(0, self.unknown - earlier.unknown),
        )


ZERO = StageSpend(answers_usd=0.0, judging_usd=0.0)


def _sum(costs: Iterable[float | None]) -> SpendMeter:
    meter = SpendMeter(None)
    for cost in costs:
        meter.add(cost)
    return meter


def stage_spend(
    folder: RunFolder, prompt_ids: Collection[str], config_hashes: Collection[str]
) -> dict[str, StageSpend]:
    """What the answers and verdicts of these questions cost, over every attempt, per agent config."""
    responses = [
        response
        for response in read_jsonl(folder.responses, Response)
        if response.prompt_id in prompt_ids and response.vendor_config_hash in config_hashes
    ]
    verdicts = [
        verdict
        for version in folder.scorer_versions()
        for verdict in read_jsonl(folder.verdicts(version), Verdict)
        if verdict.prompt_id in prompt_ids and verdict.vendor_config_hash in config_hashes
    ]
    return {config_hash: _config_spend(config_hash, responses, verdicts) for config_hash in config_hashes}


def _config_spend(config_hash: str, responses: list[Response], verdicts: list[Verdict]) -> StageSpend:
    answers = _sum(
        step.cost_usd for response in responses if response.vendor_config_hash == config_hash for step in response.steps
    )
    judging = _sum(verdict.cost_usd for verdict in verdicts if verdict.vendor_config_hash == config_hash)
    return StageSpend(
        answers_usd=round(answers.spent_usd, 6),
        judging_usd=round(judging.spent_usd, 6),
        unknown=answers.unknown + judging.unknown,
    )


def total(spends: Iterable[StageSpend]) -> StageSpend:
    summed = StageSpend(answers_usd=0.0, judging_usd=0.0)
    for spend in spends:
        summed = summed.plus(spend)
    return summed


def preloaded(cap_usd: float, spent: StageSpend) -> SpendMeter:
    """A meter at ``cap_usd`` that already holds what the stage spent before this attempt."""
    meter = SpendMeter(cap_usd)
    meter.add(spent.total_usd)
    for _ in range(spent.unknown):
        meter.add(None)
    return meter
