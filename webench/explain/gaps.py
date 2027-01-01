"""What the traces and scores don't say. A field no call has is named once for the whole report; anything else is
counted per arm."""

from collections.abc import Mapping, Sequence
from types import MappingProxyType

from webench.explain.models import ExplainAnswer, ExplainCall, ExplainManifest
from webench.explain.new_tokens import is_page_text
from webench.explain.web_time import is_timed
from webench.models import Record


class Gap(Record):
    """Something the input doesn't say, and how much of it."""

    arm: str
    condition: str
    what: str
    missing: int
    of: int


OPTIONAL_FIELDS: Mapping[str, str] = MappingProxyType(
    {
        "start_s": "when a call started (`start_s`), so how far calls overlapped isn't known",
        "issued_s": "when the agent issued a call (`issued_s`), so waiting isn't known",
        "result_tokens": "how many tokens a result added (`result_tokens`), so new tokens aren't split",
        "markup_tokens": "how many of those were link and image markup (`markup_tokens`)",
    }
)
"""Call fields a benchmark may not record at all, and what the report then can't say."""


def _recorded(answers: Sequence[ExplainAnswer]) -> set[str]:
    return {
        field
        for field in OPTIONAL_FIELDS
        if any(getattr(call, field) is not None for answer in answers for call in answer.calls)
    }


def not_recorded(answers: Sequence[ExplainAnswer]) -> list[str]:
    """What no call of the input says, and what the report leaves out for it."""
    return [what for field, what in OPTIONAL_FIELDS.items() if field not in _recorded(answers)]


def _optional_gaps(calls: Sequence[ExplainCall], recorded: set[str]) -> list[tuple[str, int, int]]:
    ran = [call for call in calls if call.status != "refused"]
    pages = [call for call in calls if is_page_text(call) and call.result_tokens is not None]
    checks = {
        "start_s": ("calls with no start time or duration", sum(not is_timed(call) for call in ran), len(ran)),
        "issued_s": ("calls with no issue time", sum(call.issued_s is None for call in ran), len(ran)),
        "result_tokens": ("calls with no result tokens", sum(c.result_tokens is None for c in calls), len(calls)),
        "markup_tokens": ("pages with no markup count", sum(c.markup_tokens is None for c in pages), len(pages)),
    }
    return [check for field, check in checks.items() if field in recorded]


def _gaps_of(
    arm: str, condition: str, made: Sequence[ExplainAnswer], manifest: ExplainManifest, recorded: set[str]
) -> list[Gap]:
    work = [call for answer in made for call in answer.calls if call.role == "work" and call.status == "ok"]
    calls = [call for answer in made for call in answer.calls]
    answered = [answer for answer in made if answer.status == "ok"]
    checks: list[tuple[str, int, int]] = [
        ("working calls with no method", sum(call.method is None for call in work), len(work)),
        ("working calls with no provider", sum(call.provider is None for call in work), len(work)),
        ("working calls with no effort level", sum(call.effort is None for call in work), len(work)),
        ("calls with no record of provider retries", sum(call.provider_retries is None for call in calls), len(calls)),
        ("calls of unknown cost", sum(call.cost_usd is None for call in calls), len(calls)),
        (
            "working calls at $0 not marked free or unknown",
            sum(call.cost_usd == 0 and call.zero_cost is None for call in work),
            len(work),
        ),
        ("calls priced by a stand-in", sum(call.stand_in_price for call in calls), len(calls)),
        ("answers of unknown web cost", sum(answer.web_cost_usd is None for answer in made), len(made)),
        ("answers of unknown model cost", sum(answer.model_cost_usd is None for answer in made), len(made)),
        ("answers with no count of model turns", sum(answer.model_turns is None for answer in made), len(made)),
        *(
            (
                f"answers not scored on {metric.label}",
                sum(answer.scores.get(metric.name, 0.0) is None for answer in answered),
                sum(metric.name in answer.scores for answer in answered),
            )
            for metric in manifest.metrics
        ),
        *_optional_gaps(calls, recorded),
    ]
    return [
        Gap(arm=arm, condition=condition, what=what, missing=missing, of=of) for what, missing, of in checks if missing
    ]


def gaps(answers: Sequence[ExplainAnswer], manifest: ExplainManifest) -> list[Gap]:
    """What the traces and scores of each arm don't say."""
    recorded = _recorded(answers)
    return [
        gap
        for condition in dict.fromkeys(answer.condition for answer in answers)
        for arm in manifest.arms
        for gap in _gaps_of(
            arm, condition, [a for a in answers if a.arm == arm and a.condition == condition], manifest, recorded
        )
    ]
