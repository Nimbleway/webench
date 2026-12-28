"""The judge's evidence pipeline: the fact-check every dimension is scored with.

    requirements -> completeness -> web evidence loop -> evidence report
    -> versioned dimension scoring prompts (scorer.score_answer)

The version file's ``evidence`` block holds the text and settings this stage uses (prompts, tool specs,
budgets, report wording, which report sections each dimension sees, reference framing); the loop itself,
and the text of the search results and pages the tools return, are code. The verifier's tool loop is ``verifier``'s,
its verdicts are checked in ``verdicts``, the report's shape is ``evidence_report``'s, and it is read as text in
``report_text``.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from web_evals.errors import ErrorType, JudgeError
from web_evals.observe import emit, step
from web_evals.scoring.evidence.evidence_report import EvidenceReport, ReportVerification, requirement_key
from web_evals.scoring.evidence.verdicts import checked_verification
from web_evals.scoring.evidence.verifier import Ledger, verify_loop
from web_evals.scoring.judge_version import EvidenceSettings, JudgeVersion
from web_evals.scoring.prompt_data import quote
from web_evals.scoring.replies import CompletenessReply, RequirementsReply, shape_error
from web_evals.scoring.roles import RoleCall, converse_shaped
from web_evals.types import EvidenceTools

# A verify loop whose web calls all failed is run again up to twice (after 30 s, then 60 s)
# before the item fails.
EVIDENCE_ATTEMPTS = 3
EVIDENCE_RETRY_WAIT_S = 30.0
_sleep = time.sleep  # patched in tests


def _stage_reply(
    verifier: RoleCall,
    prompt: str,
    shape: type[BaseModel],
    cfg: EvidenceSettings,
    problem: Callable[[dict[str, Any]], str | None] = lambda _: None,
) -> dict[str, Any]:
    """A single-call stage's reply, of the shape its prompt asks for. A reply that is not JSON, not that shape, or that
    has a ``problem``, is asked again once with what was wrong (``evidence.stage_retry``); a second bad reply is a
    parse error."""

    def read(reply: dict[str, Any]) -> dict[str, Any]:
        if (wrong := shape_error(shape, reply) or problem(reply)) is not None:
            raise ValueError(wrong)
        return reply

    return converse_shaped(
        verifier,
        prompt,
        again=lambda problem: prompt + cfg.stage_retry.format(error=problem),
        read=read,
        shape=shape,
        unusable="evidence stage reply unusable after re-ask",
    )


def _verify_with_retries(
    verifier: RoleCall, tools: EvidenceTools, context: str, cfg: EvidenceSettings
) -> tuple[ReportVerification, Ledger]:
    """The verify loop, run again (``EVIDENCE_ATTEMPTS``) while every web call of it failed: usually a short provider
    blip.

    A verifier that judged the answer's claims without a single web call is no failure: its verdicts are its own
    belief, not evidence, so ``checked_verification`` makes them unverifiable (as when the facts come from the
    question itself, e.g. "reformat this data as a table").

    Raises:
        JudgeError: every web call failed on the last attempt too: its report would be judgement without evidence, so
            the dimensions that need it fail instead of being scored blind.
    """
    system = cfg.verify_system_prompt.format(**cfg.budgets.model_dump())
    for attempt in range(1, EVIDENCE_ATTEMPTS + 1):
        with step("verify" if attempt == 1 else f"verify#{attempt}"):
            verification, ledger = verify_loop(verifier, tools, system, context, cfg)
        if not (ledger.calls and ledger.tool_errors == len(ledger.calls)):
            break
        if attempt == EVIDENCE_ATTEMPTS:
            failed = JudgeError(
                f"evidence loop got no web results: all {len(ledger.calls)} tool calls failed",
                error_type=ErrorType.PROVIDER_TRANSIENT,
            )
            failed.tool_calls = list(ledger.calls)
            raise failed
        emit("evidence_retry", attempt=attempt, tool_calls=len(ledger.calls), wait_s=EVIDENCE_RETRY_WAIT_S * attempt)
        _sleep(EVIDENCE_RETRY_WAIT_S * attempt)
    return verification, ledger


def _repeated_ids(reply: dict[str, Any]) -> str | None:
    """Why the requirements can't be told apart, if two have one id as checks match them (``requirement_key``: ``1``
    and ``"1"``). Asked again rather than renumbered: the checks name requirements by these ids."""
    ids = Counter(requirement_key(r.get("id")) for r in reply["requirements"])
    if twice := sorted(i for i, n in ids.items() if n > 1):
        return f"requirement id(s) {', '.join(twice)} given more than once: give each requirement its own id"
    return None


def _unmatched_checks(requirements: list[dict[str, Any]], checks: list[dict[str, Any]]) -> str | None:
    """Why ``checks`` don't cover ``requirements`` one to one (by ``requirement_key``), if they don't: a requirement
    without a check would read as "not checked", and a check without a requirement would be dropped."""
    wanted = [requirement_key(r["id"]) for r in requirements]
    given = Counter(requirement_key(c["id"]) for c in checks)
    problems = []
    if missing := [i for i in wanted if i not in given]:
        problems.append(f"no check for requirement id(s) {', '.join(missing)}")
    if unknown := sorted(set(given) - set(wanted)):
        problems.append(f"checks for unknown id(s) {', '.join(unknown)}")
    if twice := sorted(i for i, n in given.items() if n > 1):
        problems.append(f"more than one check for id(s) {', '.join(twice)}")
    if problems:
        return "; ".join(problems) + ": give exactly one check per requirement id"
    return None


def fact_check(
    question: str,
    answer: str,
    output_schema: Any,
    *,
    version_file: JudgeVersion,
    verifier: RoleCall,
    tools: EvidenceTools,
) -> EvidenceReport:
    """Fact-check one answer in three stages: its requirements, how it covers them, and the web evidence loop, asking
    the ``verifier`` (at each stage's thinking budget and effort, ``params.thinking_budget.verifier`` and
    ``params.effort.verifier``) and searching with ``tools``.

    Raises:
        JudgeError: this answer's evidence failed (``Judge`` records it on the ``Evidence``).
        EvidenceAuthError: ``tools`` refused for good; ``Judge`` raises it as ``JudgeNotConfigured``.
    """
    cfg = version_file.evidence
    budget, effort = version_file.params.thinking_budget.verifier, version_file.params.effort.verifier

    with step("requirements"):
        req = _stage_reply(
            verifier.with_thinking(budget.requirements, effort.requirements),
            cfg.requirements_prompt.format(question=quote(question), schema=quote(json.dumps(output_schema or {}))),
            RequirementsReply,
            cfg,
            _repeated_ids,
        )
    requirements = req["requirements"]
    with step("completeness"):
        comp = _stage_reply(
            verifier.with_thinking(budget.completeness, effort.completeness),
            cfg.completeness_prompt.format(
                question=quote(question), requirements=quote(json.dumps(requirements)), answer=quote(answer)
            ),
            CompletenessReply,
            cfg,
            lambda reply: _unmatched_checks(requirements, reply["checks"]),
        )
    checks = comp.get("checks") or []
    context = cfg.verify_context.format(
        question=quote(question),
        set_question=req.get("set_question"),
        coverage=quote(json.dumps({"requirements": requirements, "checks": checks})),
        answer=quote(answer),
    )
    verify = verifier.with_thinking(budget.verify, effort.verify)
    verification, ledger = _verify_with_retries(verify, tools, context, cfg)
    return _report(req, checks, verification, ledger, answer=answer, cfg=cfg)


def _report(
    req: dict[str, Any],
    checks: list[Any],
    verification: ReportVerification,
    ledger: Ledger,
    *,
    answer: str,
    cfg: EvidenceSettings,
) -> EvidenceReport:
    """The ``EvidenceReport`` of ``fact_check``'s three stages."""
    return EvidenceReport(
        requirements=req["requirements"],
        derivation=req.get("derivation") or [],
        checks=checks,
        verification=checked_verification(
            verification,
            answer=answer,
            seen=ledger.seen,
            opened=ledger.opened,
            web_calls=bool(ledger.calls),
            answer_cited_only=cfg.budgets.answer_cited_only,
        ),
        tool_calls=ledger.calls,
        tool_errors=ledger.tool_errors,
        blocked_urls=ledger.blocked,
        hit_time_budget=ledger.hit_time_budget,
        pages=None if ledger.pages is None else ledger.pages.reads,
    )
