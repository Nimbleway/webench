"""web-evals' Judgement → a Verdict, and the estimated cost of its tokens and web calls."""

from collections.abc import Sequence
from datetime import UTC, datetime
from fractions import Fraction

from webench.models import Verdict, VerdictStatus
from webench.scoring.judge_shapes import Judgement, JudgeTokenPrice, Usage
from webench.scoring.protocol import EvidenceRecord, ScoreItem


def tokens_in(usage: Sequence[Usage]) -> int:
    """Every prompt token the rows sent: uncached input plus the cached prompt tokens read and written."""
    return sum(row.input_tokens + row.cache_read_tokens + row.cache_write_tokens for row in usage)


def usage_costs(usage: Sequence[Usage], price: JudgeTokenPrice) -> tuple[float | None, ...]:
    """Price each model's aggregate token counts, including cached tokens at their own rates."""
    return tuple(
        price(row.model, row.input_tokens, row.output_tokens, row.cache_read_tokens, row.cache_write_tokens)
        for row in usage
    )


def total_cost(costs: Sequence[float | None]) -> float | None:
    total = Fraction(0)
    for cost in costs:
        if cost is None:
            return None
        total += Fraction(str(cost))
    return float(total)


def token_cost_usd(usage: Sequence[Usage], price: JudgeTokenPrice) -> float | None:
    return total_cost(usage_costs(usage, price))


def _status(judgement: Judgement) -> VerdictStatus:
    if judgement.scored < 1:
        return "error"
    return "partial" if any(dimension.status == "error" for dimension in judgement.dimensions.values()) else "ok"


def judgement_to_verdict(
    item: ScoreItem,
    evidence: EvidenceRecord,
    *,
    judgement: Judgement,
    scorer_version: str,
    reused: bool = False,
    price: JudgeTokenPrice,
    web_calls_usd: float | None = 0.0,
) -> Verdict:
    """``web_calls_usd`` is what the fact-check's web calls cost, None when that isn't known. With ``reused``, only
    ``role == "judge"`` usage counts, and the caller gives no web calls: the fact-check was counted when gathered."""
    usage = [row for row in judgement.usage if row.role == "judge"] if reused else list(judgement.usage)
    costs = usage_costs(usage, price)
    dimensions = judgement.dimensions
    dimension_error = next(
        (dimension.error for dimension in dimensions.values() if dimension.status == "error" and dimension.error), None
    )
    response = item.response
    return Verdict(
        response_id=response.response_id,
        prompt_id=response.prompt_id,
        vendor_config_hash=response.vendor_config_hash,
        scorer_version=scorer_version,
        evidence_key=evidence.evidence_key,
        evidence_vendor=evidence.evidence_vendor,
        status=_status(judgement),
        dims={
            name: dimension.score if dimension.status == "scored" else None for name, dimension in dimensions.items()
        },
        rationale="\n".join(f"{name}: {dimension.text}" for name, dimension in dimensions.items() if dimension.text)
        or None,
        tokens_in=tokens_in(usage),
        tokens_out=sum(row.output_tokens for row in usage),
        cost_usd=total_cost((*costs, web_calls_usd)),
        judge_usage_costs=tuple(cost for row, cost in zip(usage, costs, strict=True) if row.role == "judge"),
        error=dimension_error or evidence.error,
        scored_at=datetime.now(UTC),
    )
