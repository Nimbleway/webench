"""The one rule set: which response counts, which verdicts count, which prompts are selected."""

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from datetime import datetime

from webench.errors import MixedScorerVersions
from webench.models import Prompt, Record, Response, Split, Verdict, Vertical

Key = tuple[str, str]  # (prompt_id, vendor_config_hash)
NOT_IN_QUALITY = "schema_compliance"  # a format check, not answer quality
FULLY_CORRECT_DIMS = ("factual_accuracy", "coverage", "hallucination")
FULL_BAR = 9.0  # each of FULLY_CORRECT_DIMS at least this, out of 10


def final_responses(responses: Iterable[Response]) -> dict[Key, Response]:
    """Per key, the last response whose status isn't ``pending``; the last ``pending`` one if that's all there is."""
    finals: dict[Key, Response] = {}
    for response in responses:
        key = (response.prompt_id, response.vendor_config_hash)
        current = finals.get(key)
        if response.status != "pending" or current is None or current.status == "pending":
            finals[key] = response
    return finals


def with_every_try(responses: Sequence[Response]) -> dict[Key, Response]:
    """The ``final_responses``, each with the steps of every try of its answer: the ones thrown away before it too.
    The tries of one answer share ``started_at``, which an answer that was asked again since doesn't have."""
    tries: dict[tuple[Key, datetime], list[Response]] = {}
    for response in responses:
        key = (response.prompt_id, response.vendor_config_hash)
        tries.setdefault((key, response.started_at), []).append(response)
    return {
        key: final.model_copy(update={"steps": [step for made in tries[key, final.started_at] for step in made.steps]})
        for key, final in final_responses(responses).items()
    }


def settled_response(finals: Mapping[Key, Response], prompt_id: str, vendor_config_hash: str) -> Response | None:
    """The final response of a prompt and vendor config when it's settled (not ``pending``); None otherwise."""
    response = finals.get((prompt_id, vendor_config_hash))
    return response if response is not None and response.status != "pending" else None


def unanswered(
    prompts: Iterable[Prompt],
    finals: Mapping[Key, Response],
    config_hash: str,
    redo: Callable[[Response], bool] | None = None,
) -> list[Prompt]:
    """The prompts a vendor or agent config has no ok final answer to, in order: never asked, failed, or lost. With
    ``redo``, a prompt with a final response is asked again only when ``redo`` accepts that response."""
    again = redo or (lambda final: final.status != "ok")
    return [prompt for prompt in prompts if (final := finals.get((prompt.id, config_hash))) is None or again(final)]


def not_settled(final: Response) -> bool:
    """The ``redo`` of a run whose failed answers stand (``webench validate``): only an answer that was lost, or that
    failed on our side, is asked again."""
    return final.status not in ("ok", "vendor_error")


def counted_verdicts(
    verdicts: Iterable[Verdict], finals: Mapping[Key, Response], scorer_version: str
) -> dict[str, Verdict]:
    """``ok`` verdicts of ``scorer_version`` on final responses, keyed by response_id (the last one wins).
    MixedScorerVersions if any other version is present."""
    final_ids = {response.response_id for response in finals.values() if response.status != "pending"}
    kept: dict[str, Verdict] = {}
    for number, verdict in enumerate(verdicts, 1):
        if verdict.scorer_version != scorer_version:
            raise MixedScorerVersions(
                f"verdict {number} (response {verdict.response_id}) is from scorer {verdict.scorer_version!r}, "
                f"not {scorer_version!r}: one verdict file holds one scorer version"
            )
        if verdict.status == "ok" and verdict.response_id in final_ids:
            kept[verdict.response_id] = verdict
    return kept


class Unjudged(Record):
    """The ok answers still without an ok verdict, and the first error verdict among them."""

    response_ids: frozenset[str]
    first_error: str | None


def unjudged(
    verdicts: Sequence[Verdict], finals: Mapping[Key, Response], scorer_version: str, ok: Collection[str]
) -> Unjudged:
    """Of the ``ok`` response ids, those ``counted_verdicts`` doesn't count: the rule ``judge`` exits 1 on."""
    left = frozenset(ok) - counted_verdicts(verdicts, finals, scorer_version).keys()
    first_error = next((verdict.error for verdict in verdicts if verdict.error and verdict.response_id in left), None)
    return Unjudged(response_ids=left, first_error=first_error)


def select_prompts(
    prompts: Iterable[Prompt],
    *,
    vertical: Vertical | None = None,
    split: Split | None = None,
    ids: Collection[str] | None = None,
    limit: int | None = None,
) -> list[Prompt]:
    """The prompts of ``vertical``, ``split`` and ``ids`` (each: any, when None), in file order, then the first
    ``limit``. The board reports ``split="test"``; the runner adds the vertical, ``--ids`` and ``--limit``."""
    selected = [
        prompt
        for prompt in prompts
        if (vertical is None or prompt.vertical == vertical)
        and (split is None or prompt.split == split)
        and (ids is None or prompt.id in ids)
    ]
    return selected if limit is None else selected[:limit]


def scored_dimensions(verdict: Verdict) -> dict[str, float]:
    """Validated scores by dimension. ValueError for any dimension outside 0–10."""
    for name, value in verdict.dims.items():
        if value is not None and not 0 <= value <= 10:
            raise ValueError(f"response {verdict.response_id}: dim {name} = {value} is outside 0-10")
    return {name: value for name, value in verdict.dims.items() if value is not None}


def response_quality(verdict: Verdict) -> float | None:
    """Mean of the scored quality dimensions divided by 10, or None when none are scored."""
    scored = [value for name, value in scored_dimensions(verdict).items() if name != NOT_IN_QUALITY]
    return sum(scored) / len(scored) / 10 if scored else None


def scored_quality(response: Response, verdicts: Mapping[str, Verdict]) -> float | None:
    """The response's quality when it has a counted verdict that scored something, else None."""
    verdict = verdicts.get(response.response_id)
    return None if verdict is None else response_quality(verdict)


def headline_quality(response: Response, verdicts: Mapping[str, Verdict]) -> float | None:
    """What a response adds to the headline: its quality when scored, 0 for a ``vendor_error``, and None (left out)
    when it's unscored, an ``our_error`` or ``pending``."""
    if response.status == "vendor_error":
        return 0.0
    return scored_quality(response, verdicts) if response.status == "ok" else None


def fully_correct(verdict: Verdict) -> bool:
    """Every one of FULLY_CORRECT_DIMS scored at least FULL_BAR; a missing dim counts as not."""
    return all((verdict.dims.get(name) or 0) >= FULL_BAR for name in FULLY_CORRECT_DIMS)
