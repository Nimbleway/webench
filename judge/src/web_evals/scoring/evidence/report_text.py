"""The evidence report (``evidence_report.EvidenceReport``) as the dimension prompts read it: the sections a version
may hand a dimension, as text."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from web_evals.scoring.evidence.evidence_report import EvidenceReport, requirement_key

if TYPE_CHECKING:  # judge_version reads REPORT_SECTIONS from here
    from web_evals.scoring.judge_version import EvidenceSettings, ReportText


def _requirements(report: EvidenceReport, texts: ReportText) -> list[str]:
    """Each requirement with how the answer covers it (or that no check covers it) and whether it is critical."""
    status = {requirement_key(c.id): c for c in report.checks}
    out = [texts.requirements_heading]
    for r in report.requirements:
        c = status.get(requirement_key(r.id))
        out.append(
            texts.requirement.format(
                status=c.status if c is not None else texts.requirement_missing,
                importance=texts.critical if r.critical else texts.minor,
                requirement=r.requirement,
            )
        )
    return out


def _claims(report: EvidenceReport, texts: ReportText) -> list[str]:
    """Each claim with its verdict, correct value, evidence URL, and whether that URL was one the verifier never saw."""
    out = [texts.claims_heading]
    for claim in report.verification.claims:
        line = texts.claim.format(
            verdict=texts.claim_unverified if claim.verdict is None else claim.verdict, claim=claim.claim
        )
        # 0 and False are values; only None or a blank string says there is none.
        if claim.correct_value is not None and str(claim.correct_value).strip():
            line += texts.claim_correct_value.format(correct_value=claim.correct_value)
        if claim.evidence_url:
            line += texts.claim_url.format(url=claim.evidence_url)
        if claim.evidence_url_unseen:
            line += texts.claim_url_unseen.format(verdict=claim.verifier_verdict)
        out.append(line)
    return out


def _citation_checks_all(report: EvidenceReport, texts: ReportText) -> list[str]:
    """Every checked citation, supporting or not, and whether its page went unopened; or a line saying none was
    checked or, in a version that words it, that all of them were withheld."""
    checks = report.verification.citation_checks
    if not checks and report.verification.blocked_citations and texts.citations_withheld is not None:
        return [texts.citations_withheld]
    out = [texts.citations_heading if checks else texts.citations_none_opened]
    for cite in checks:
        verdict = (
            texts.citation_supports
            if cite.supports is True
            else texts.citation_does_not_support
            if cite.supports is False
            else texts.citation_unclear
        )
        line = texts.citation.format(verdict=verdict, claim=cite.claim, url=cite.url)
        out.append(line + texts.citation_unopened if cite.unopened else line)
    return out


def _citation_checks(report: EvidenceReport, texts: ReportText) -> list[str]:
    """Only the citations the verifier found do not support their claim."""
    return [
        texts.unsupported_citation.format(claim=cite.claim, url=cite.url)
        for cite in report.verification.citation_checks
        if cite.supports is False
    ]


def _missed_items(report: EvidenceReport, texts: ReportText) -> list[str]:
    """The items the answer missed, then the ones it wrongly included; each line only when there are some."""
    v = report.verification
    return [
        getattr(texts, key).format(items=texts.item_separator.join(map(str, items)))
        for key in ("missed_items", "wrongly_included_items")
        if (items := getattr(v, key))
    ]


def _hallucinations(report: EvidenceReport, texts: ReportText) -> list[str]:
    """What the answer made up, on one line, when anything."""
    found = report.verification.hallucinations
    return [texts.hallucinations.format(items=texts.item_separator.join(str(h.what) for h in found))] if found else []


def _summary(report: EvidenceReport, texts: ReportText) -> list[str]:
    """The verifier's summary, when it wrote one."""
    summary = report.verification.summary
    return [texts.summary.format(summary=summary)] if summary else []


# The sections a version may hand a dimension (``evidence.metric_sections``), by the names version files use (frozen),
# in the order the text lists them whatever order a version names them in.
_SECTIONS: dict[str, Callable[[EvidenceReport, ReportText], list[str]]] = {
    "requirements": _requirements,
    "claims": _claims,
    "citation_checks_all": _citation_checks_all,
    "citation_checks": _citation_checks,
    "missed_items": _missed_items,
    "hallucinations": _hallucinations,
    "summary": _summary,
}
REPORT_SECTIONS = frozenset(_SECTIONS)


def render_evidence(report: EvidenceReport, sections: list[str], cfg: EvidenceSettings) -> str:
    """Text of the requested report sections, used as the scoring prompts' reference, in the wording of the version's
    ``evidence.report_text``."""
    return "\n".join(
        line for name, render in _SECTIONS.items() if name in sections for line in render(report, cfg.report_text)
    )
