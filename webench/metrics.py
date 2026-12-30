"""The metrics of one vendor config or one agent config. Any metric with no inputs is None, never 0."""

import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from types import MappingProxyType
from typing import Literal, get_args

from webench.agent.served import is_follow_up
from webench.models import (
    MEASURED_COST_SOURCES,
    AgentConfig,
    CostSource,
    Prompt,
    Record,
    Response,
    ResponseStatus,
    Split,
    Step,
    StepKind,
    Verdict,
)
from webench.rules import Key, headline_quality, scored_quality, select_prompts, settled_response
from webench.stats import Interval, estimate, nearest_rank, wilson


class Latency(Record):
    p50_s: float
    p95_s: float


class VendorConfigResult(Record):
    vendor_config: str
    vendor_config_hash: str
    n_asked: int
    n_answered: int
    n_vendor_error: int
    n_our_error: int
    n_unscored: int
    dropped: bool
    quality: Interval | None
    quality_scored: Interval | None
    coverage: Interval | None
    success_rate: Interval | None
    latency: Latency | None
    answer_writer_latency: Latency | None
    cost_per_query_usd: float | None
    answer_writer_cost_per_query_usd: float | None
    cost_source: CostSource | Literal["mixed"] | None
    # of the vendor steps' known cost, the share reported by the vendor or measured later; None with no known cost
    measured_cost_share: float | None = None
    tier: int | None = None  # the board's statistical tier under ``all_asked`` (report.tiers); None when unscored
    tier_both_scored: int | None = None  # the same under ``both_scored``


UNKNOWN = "unknown"  # a web call WebRouter gave no method or router for


class AgentConfigResult(Record):
    """One agent config's metrics. Costs and calls are per asked question, and a failed answer's steps count: it
    spent the money. Quality is 0-1, as everywhere."""

    agent_config: str
    agent_config_hash: str
    n_asked: int
    n_answered: int
    n_vendor_error: int
    n_our_error: int
    n_unscored: int
    quality: Interval | None
    quality_scored: Interval | None
    latency: Latency | None  # per answer: the sum of its steps, so our own waits between them aren't in it
    latency_net: Latency | None = None  # per answer: that, less each web call's wait on our own side (queue, backoff)
    cost_per_question_usd: float | None
    web_cost_per_question_usd: float | None
    model_cost_per_question_usd: float | None
    web_spend_of_budget: float | None  # web cost per question over the config's budget per question
    calls_per_question: float | None  # web calls, failed ones included
    stopped: dict[str, int] = {}  # asked questions whose answer reached each of the config's limits
    n_stopped: int = 0  # those that reached any
    failed_call_share: float | None
    methods: dict[str, float]  # share of the successful web calls per method
    routers: dict[str, int]  # successful web calls per router and release logged


def status_counts(responses: Iterable[Response]) -> dict[ResponseStatus, int]:
    """How many responses have each status (a status none has is left out)."""
    return dict(Counter(response.status for response in responses))


def total_cost_usd(responses: Iterable[Response]) -> float | None:
    """Every step's known cost, summed (to the micro-dollar); None when no step has one, never 0."""
    costs = [step.cost_usd for response in responses for step in response.steps if step.cost_usd is not None]
    return round(sum(costs), 6) if costs else None


def vendor_config_result(
    prompts: Iterable[Prompt],
    finals: Mapping[Key, Response],
    *,
    verdicts: Mapping[str, Verdict],
    vendor_config_hash: str,
    split: Split = "test",
) -> VendorConfigResult:
    """One vendor config's metrics over the reported prompts (``test`` unless ``split`` says otherwise)."""
    responses = [
        response
        for prompt in select_prompts(prompts, split=split)
        if (response := settled_response(finals, prompt.id, vendor_config_hash)) is not None
    ]
    ok = [response for response in responses if response.status == "ok"]
    n_vendor_error = sum(response.status == "vendor_error" for response in responses)
    n_our_error = sum(response.status == "our_error" for response in responses)
    headline = [quality for response in responses if (quality := headline_quality(response, verdicts)) is not None]
    scored = [quality for response in ok if (quality := scored_quality(response, verdicts)) is not None]
    coverage = [
        score / 10
        for response in ok
        if (verdict := verdicts.get(response.response_id)) is not None
        and (score := verdict.dims.get("coverage")) is not None
    ]
    vendor_steps = _steps(ok, "vendor")
    writer_steps = _steps(ok, "answer_writer")
    n_answered = len(ok)
    return VendorConfigResult(
        vendor_config=responses[0].vendor_config if responses else _name(finals, vendor_config_hash),
        vendor_config_hash=vendor_config_hash,
        n_asked=n_answered + n_vendor_error,
        n_answered=n_answered,
        n_vendor_error=n_vendor_error,
        n_our_error=n_our_error,
        n_unscored=n_answered - len(scored),
        dropped=n_our_error > 0 and n_answered == n_vendor_error == 0,
        quality=estimate(headline) if headline else None,
        quality_scored=estimate(scored) if scored else None,
        coverage=estimate(coverage) if coverage else None,
        success_rate=wilson(n_answered, n_answered + n_vendor_error) if n_answered + n_vendor_error else None,
        latency=_latency(vendor_steps),
        answer_writer_latency=_latency(writer_steps),
        cost_per_query_usd=_cost(vendor_steps),
        answer_writer_cost_per_query_usd=_cost(writer_steps),
        cost_source=_cost_source(vendor_steps),
        measured_cost_share=_measured_share(vendor_steps),
    )


def _name(finals: Mapping[Key, Response], vendor_config_hash: str) -> str:
    """The config's readable name from any of its responses; its hash when it has none."""
    return next(
        (response.vendor_config for response in finals.values() if response.vendor_config_hash == vendor_config_hash),
        vendor_config_hash,
    )


def _steps(responses: Sequence[Response], kind: StepKind) -> list[Step]:
    return [step for response in responses for step in response.steps if step.kind == kind]


def _latency(steps: Sequence[Step]) -> Latency | None:
    if not steps:
        return None
    values = sorted(step.latency_s for step in steps)
    return Latency(p50_s=round(statistics.median(values), 2), p95_s=round(nearest_rank(values, 0.95), 2))


def _cost(steps: Sequence[Step]) -> float | None:
    costs = [step.cost_usd for step in steps if step.cost_usd is not None]
    return statistics.fmean(costs) if costs else None


_SINGLE_COST_SOURCE: Mapping[frozenset[CostSource | None], CostSource] = MappingProxyType(
    {frozenset({source}): source for source in get_args(CostSource)}
)
"""Steps whose costs all came one way are that way; any other mix is ``mixed``."""


def _measured_share(steps: Sequence[Step]) -> float | None:
    """The measured part of the steps' known cost; None when they have no known cost, or it's all 0."""
    known = [step for step in steps if step.cost_usd is not None]
    total = sum(step.cost_usd or 0.0 for step in known)
    measured = sum(step.cost_usd or 0.0 for step in known if step.cost_source in MEASURED_COST_SOURCES)
    return round(measured / total, 4) if total else None


def _cost_source(steps: Sequence[Step]) -> CostSource | Literal["mixed"] | None:
    sources = frozenset(step.cost_source for step in steps if step.cost_usd is not None)
    if not sources:
        return None
    return _SINGLE_COST_SOURCE.get(sources, "mixed")


def agent_config_result(
    prompts: Iterable[Prompt],
    finals: Mapping[Key, Response],
    *,
    verdicts: Mapping[str, Verdict],
    config: AgentConfig,
    config_hash: str,
    split: Split = "test",
) -> AgentConfigResult:
    """One agent config's metrics over the reported prompts (``test`` unless ``split`` says otherwise)."""
    settled = [
        response
        for prompt in select_prompts(prompts, split=split)
        if (response := settled_response(finals, prompt.id, config_hash)) is not None
    ]
    ok = [response for response in settled if response.status == "ok"]
    asked = [response for response in settled if response.status in ("ok", "vendor_error")]
    headline = [quality for response in asked if (quality := headline_quality(response, verdicts)) is not None]
    scored = [quality for response in ok if (quality := scored_quality(response, verdicts)) is not None]
    turns, calls = _steps(asked, "model_turn"), _steps(asked, "web_call")
    served = [call for call in calls if call.error is None]
    web_cost = _per_question(calls, len(asked))
    stops = [_limits_reached(response, config) for response in asked]
    return AgentConfigResult(
        agent_config=config.name,
        agent_config_hash=config_hash,
        n_asked=len(asked),
        n_answered=len(ok),
        n_vendor_error=len(asked) - len(ok),
        n_our_error=sum(response.status == "our_error" for response in settled),
        n_unscored=len(ok) - len(scored),
        quality=estimate(headline) if headline else None,
        quality_scored=estimate(scored) if scored else None,
        latency=_answer_latency(ok),
        latency_net=_answer_latency(ok, net=True),
        cost_per_question_usd=_per_question([*turns, *calls], len(asked)),
        web_cost_per_question_usd=web_cost,
        model_cost_per_question_usd=_per_question(turns, len(asked)),
        web_spend_of_budget=None if web_cost is None else web_cost / config.budget_usd,
        calls_per_question=len(calls) / len(asked) if asked else None,
        stopped=dict(Counter(limit for reached in stops for limit in reached)),
        n_stopped=sum(bool(reached) for reached in stops),
        failed_call_share=(len(calls) - len(served)) / len(calls) if calls else None,
        methods=_shares(Counter(call.method or UNKNOWN for call in served)),
        routers=dict(Counter(call.router or UNKNOWN for call in served)),
    )


def _limits_reached(response: Response, config: AgentConfig) -> list[str]:
    """The limits of its config an answer reached: it may have ended there and not where the agent would have."""
    turns = _steps([response], "model_turn")
    calls = [step for step in _steps([response], "web_call") if not is_follow_up(step.method or "")]
    spent = sum(step.cost_usd or 0.0 for step in response.steps)
    reached = {
        "budget": spent >= config.budget_usd,
        "calls": len(calls) >= config.max_calls,
        "turns": len(turns) >= config.max_turns,
    }
    return [limit for limit, hit in reached.items() if hit]


def _per_question(steps: Sequence[Step], n_asked: int) -> float | None:
    """The steps' known costs over the questions asked; None when none of them has a cost."""
    costs = [step.cost_usd for step in steps if step.cost_usd is not None]
    return sum(costs) / n_asked if costs and n_asked else None


def _answer_latency(answers: Sequence[Response], *, net: bool = False) -> Latency | None:
    """p50 and p95 of each answer's steps added up; ``net`` leaves out each step's wait on our own side."""
    if not answers:
        return None
    values = sorted(
        sum(step.latency_s - ((step.wait_s or 0.0) if net else 0.0) for step in answer.steps) for answer in answers
    )
    return Latency(p50_s=round(statistics.median(values), 2), p95_s=round(nearest_rank(values, 0.95), 2))


def _shares(counts: Mapping[str, int]) -> dict[str, float]:
    total = sum(counts.values())
    return {name: round(count / total, 4) for name, count in counts.items()}
