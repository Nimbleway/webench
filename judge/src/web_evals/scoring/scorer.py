"""The judge's scorer: one versioned prompt per dimension, read with the evidence report."""

from __future__ import annotations

import contextvars
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from datetime import UTC, date, datetime
from typing import Any

from web_evals.errors import ErrorType, JudgeError, result_error
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.evidence.report_text import render_evidence
from web_evals.scoring.judge_version import SCHEMA_DIMENSION, EvidenceSettings, JudgeVersion, ScoringText
from web_evals.scoring.prompt_data import quote
from web_evals.scoring.replies import DimensionGrade
from web_evals.scoring.roles import RoleCall, converse_shaped
from web_evals.scoring.schema_check import expected_fields_text, root_schema, schema_declared, schema_field_check
from web_evals.types import Dimension

# Grades one dimension (its name, then its prompt): the name picks its thinking budget.
GradeFn = Callable[[str, str], DimensionGrade]


# An item without an output schema has no schema to comply with. schema_compliance
# is then "not applicable": no score (NULL), ``status: not_applicable``. Not an error
# (errors keep ``status: error``) and not a 10: the overall averages the dimensions it has.
def not_applicable_entry() -> Dimension:
    return Dimension(
        score=None, text=f"No output schema defined — {SCHEMA_DIMENSION} not applicable.", status="not_applicable"
    )


def grade_prompt(
    prompt: str,
    *,
    judge: RoleCall,
    texts: ScoringText,
) -> DimensionGrade:
    """Grade one prompt with the ``judge`` model, with the version's reply-format text (``texts``, the version's
    ``scoring`` block).

    Raises ``JudgeError`` on provider failure (after classified retries) or on an
    unparseable / missing / out-of-range score (after one strict re-ask). It never
    returns a placeholder score.
    """
    asked = prompt + texts.grade_json_suffix
    return converse_shaped(
        judge,
        asked,
        again=lambda _: asked + texts.strict_json_retry,
        read=_grade,
        shape=DimensionGrade,
        unusable="judge reply unusable after re-ask",
    )


def _grade(reply: dict[str, Any]) -> DimensionGrade:
    """The judge's reply as a grade. Its text may be missing; its score must be a number from 1 to 10."""
    score = reply.get("score")
    if score is None or isinstance(score, bool):
        raise ValueError("no score in judge reply" if score is None else f"invalid score {score!r}")
    try:
        return DimensionGrade(score=float(score), text=str(reply.get("text") or ""))
    except Exception as e:  # noqa: BLE001 — invalid / out-of-range score
        raise ValueError(f"invalid score {score!r}: {e}") from e


def _reference_block(reference: str, evidence_cfg: EvidenceSettings) -> str:
    return evidence_cfg.reference_block.format(
        framing=evidence_cfg.reference_framing,
        heading=evidence_cfg.reference_heading,
        reference=quote(reference),
    )


def _prompt_for_dimension(
    dimension: str,
    *,
    question: str,
    answer: str,
    output_schema: Mapping[str, Any] | None,
    version_file: JudgeVersion,
    reference: str | None = None,
    as_of: date | None = None,
) -> str:
    template = version_file.metrics[dimension].prompt
    # The judging date (the day the evidence was gathered, else today), for templates with an {as_of} placeholder.
    dated = version_file.scoring.as_of.format(date=(as_of or datetime.now(UTC).date()).isoformat())
    if dimension == SCHEMA_DIMENSION:
        prompt = template.format(
            expected_fields=quote(expected_fields_text(output_schema or {})), answer=quote(answer), as_of=dated
        )  # fmt: skip
    else:
        prompt = template.format(question=quote(question), answer=quote(answer), as_of=dated)
    if reference:
        prompt += _reference_block(reference, version_file.evidence)
    return prompt


def _error_entry(err: JudgeError, error: str) -> Dimension:
    return Dimension(score=None, text="", status="error", error_type=err.error_type, error=error)


def score_answer(
    *,
    question: str,
    answer: str,
    output_schema: Mapping[str, Any] | None = None,
    grade: GradeFn,
    version_file: JudgeVersion,
    evidence: EvidenceReport | None = None,
    evidence_error: JudgeError | None = None,
    as_of: date | None = None,
) -> dict[str, Dimension]:
    """Score one answer: each of the version's dimensions, in its order, judged as of ``as_of`` (default: today).

    Each dimension is scored by ``grade`` (``grade_prompt`` with the judge model, at the dimension's thinking
    budget) on its prompt in ``version_file``,
    with the sections of the evidence report (``evidence``: ``fact_check.fact_check``'s ``EvidenceReport``) the
    version assigns it as reference.
    ``schema_compliance`` also gets a code-computed field check. Without a report (``evidence_error``
    says why), the dimensions that need one are recorded as ``status: error``, never a score; a
    ``provider_fatal`` grade error re-raises.
    """
    blob: dict[str, Dimension] = {}
    output_schema = root_schema(output_schema)
    # Build every prompt first (no LLM calls), then grade the dimensions together.
    pending: list[tuple[str, str, bool]] = []  # (dimension, prompt, degraded)
    for dimension in version_file.dimensions:
        built = _dimension_prompt(
            dimension,
            question=question,
            answer=answer,
            output_schema=output_schema,
            version_file=version_file,
            evidence=evidence,
            evidence_error=evidence_error,
            as_of=as_of,
        )
        if isinstance(built, Dimension):
            blob[dimension] = built
        else:
            pending.append((dimension, *built))

    grades = _grade_concurrently(
        grade, [(dimension, prompt) for dimension, prompt, _ in pending], DIMENSION_CONCURRENCY
    )
    for (dimension, _, degraded), outcome in zip(pending, grades, strict=True):
        if isinstance(outcome, JudgeError):
            blob[dimension] = _error_entry(outcome, result_error(outcome))
            continue
        blob[dimension] = Dimension(
            score=float(outcome.score), text=outcome.text, status="scored", evidence="unavailable" if degraded else None
        )
    return {dimension: blob[dimension] for dimension in version_file.dimensions}


def _dimension_prompt(
    dimension: str,
    *,
    question: str,
    answer: str,
    output_schema: Mapping[str, Any] | None,
    version_file: JudgeVersion,
    evidence: EvidenceReport | None,
    evidence_error: JudgeError | None,
    as_of: date | None,
) -> Dimension | tuple[str, bool]:
    """``dimension``'s prompt and whether it is scored without the evidence it would read (``degraded``), or its entry
    when no call is needed: not applicable (``schema_compliance`` without a declared schema) or an error (no evidence
    for a dimension that needs it)."""
    evidence_cfg, texts = version_file.evidence, version_file.scoring
    schema_facts: str | None = None
    if dimension == SCHEMA_DIMENSION:
        if not schema_declared(output_schema):
            return not_applicable_entry()
        # None: not JSON, the judge reads it as it is.
        schema_facts = schema_field_check(answer, output_schema, texts.schema_field_check)
    sections = evidence_cfg.metric_sections.get(dimension) or []
    degraded = False
    if sections and evidence is None and dimension in evidence_cfg.score_without_evidence:
        # This dimension can be judged from the answer alone: score it, say so.
        sections, degraded = [], True
    if sections and evidence is None:
        err = evidence_error or JudgeError("evidence unavailable", error_type=ErrorType.PROVIDER_TRANSIENT)
        return _error_entry(err, result_error(f"evidence: {err}"))
    prompt = _prompt_for_dimension(
        dimension,
        question=question,
        answer=answer,
        output_schema=output_schema,
        version_file=version_file,
        reference=render_evidence(evidence or EvidenceReport(), list(sections), evidence_cfg) if sections else None,
        as_of=as_of,
    )
    if degraded:
        prompt += texts.evidence_unavailable_note
    if schema_facts:
        prompt += texts.schema_field_check.block.format(facts=quote(schema_facts))
    return prompt, degraded


# Dimension calls per score_answer run at once. The dimensions are independent, so scoring takes about as long as
# the slowest one instead of the sum.
DIMENSION_CONCURRENCY = 8


def _grade_one(grade: GradeFn, dimension: str, prompt: str) -> DimensionGrade | JudgeError:
    try:
        return grade(dimension, prompt)
    except JudgeError as e:
        if e.error_type == ErrorType.PROVIDER_FATAL:
            raise
        return e


def _grade_concurrently(
    grade: GradeFn, prompts_: Sequence[tuple[str, str]], workers: int
) -> list[DimensionGrade | JudgeError]:
    """Each (dimension, prompt) graded, results in input order; a non-fatal ``JudgeError`` comes back as a value,
    anything else re-raises.

    Each call runs in a copy of the caller's context so ``llm_usage_meter`` still counts it.
    """
    workers = min(workers, len(prompts_))
    if workers <= 1:
        return [_grade_one(grade, d, p) for d, p in prompts_]
    pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="web-evals-dimension")
    try:
        futures = [pool.submit(contextvars.copy_context().run, _grade_one, grade, d, p) for d, p in prompts_]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in done:
            future.result()  # a fatal error is raised now, not after the slower dimensions
        return [f.result() for f in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
