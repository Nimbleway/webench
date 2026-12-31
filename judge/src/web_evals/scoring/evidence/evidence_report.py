"""The evidence report (``Evidence.report``): what the fact-check found, as ``fact_check`` writes it and the dimension
prompts read it (``report_text``), every key declared.

The verifier's parts (claims, citation checks, hallucinations ...) keep any field it wrote beyond these. A bare string
where one of them belongs (a report written by hand) is read as its text: a requirement, a claim with no verdict, a
hallucination."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

Verdict = Literal["supported", "contradicted", "unverifiable"]
CheckStatus = Literal["covered", "partial", "declared_unknown", "missing"]


class _ReportPart(BaseModel):
    model_config = ConfigDict(extra="allow")


def requirement_key(value: str | int | None) -> str:
    """A requirement's id as checks are matched to it: ``1``, ``"1"`` and ``" R1"``/``"r1"`` are each one id."""
    return str(value).strip().casefold()


class ReportRequirement(_ReportPart):
    id: str | int | None = None
    requirement: str
    critical: bool = False

    @model_validator(mode="before")
    @classmethod
    def _bare(cls, value: Any) -> Any:
        return value if isinstance(value, dict) else {"requirement": value}


class ReportCheck(_ReportPart):
    """How the answer covers the requirement ``id``."""

    id: str | int | None = None
    status: CheckStatus


class ReportClaim(_ReportPart):
    claim: str
    verdict: Verdict | None = None  # None: a bare claim, with no verdict
    correct_value: Any = None
    evidence_url: str | None = None
    # Set by ``verdicts.flag_unseen_evidence``: the verdict rested on a page the verifier's web calls never saw, or the
    # verifier made no web call at all, so it became ``unverifiable``; ``verifier_verdict`` keeps what the verifier
    # said.
    evidence_url_unseen: bool = False
    verifier_verdict: Verdict | None = None

    @model_validator(mode="before")
    @classmethod
    def _bare(cls, value: Any) -> Any:
        return value if isinstance(value, dict) else {"claim": value}


class ReportCitation(_ReportPart):
    url: str
    claim: str | None = None
    supports: bool | None = None  # None: unclear
    # Set by ``verdicts.flag_unseen_evidence``: the verifier never opened the page, so its verdict
    # (``verifier_supports``) became unclear.
    unopened: bool = False
    verifier_supports: bool | None = None


class ReportHallucination(_ReportPart):
    what: str
    evidence_url: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _bare(cls, value: Any) -> Any:
        return value if isinstance(value, dict) else {"what": value}


class ReportVerification(_ReportPart):
    """The verifier's report (``replies.Verification``), with what ``verdicts`` took out of it."""

    claims: list[ReportClaim] = []
    citation_checks: list[ReportCitation] = []
    missed_items: list[Any] = []
    wrongly_included_items: list[Any] = []
    hallucinations: list[ReportHallucination] = []
    summary: str | None = None
    # Moved out by ``verdicts``: checks of URLs the answer doesn't give (``split_citation_checks``), and checks and
    # hallucinations that rest on a page the blocklist withholds (``withhold_blocked``).
    independent_checks: list[ReportCitation] = []
    blocked_citations: list[ReportCitation] = []
    blocked_hallucinations: list[ReportHallucination] = []


class ListedClaim(_ReportPart):
    """A claim of the answer that the verifier chose to check before its first web call."""

    id: str | int
    claim: str


class PageRead(_ReportPart):
    """One read of a page the verifier asked for, and what came of it. A page is read once however often it is asked
    for, and again only after a read that failed: each of those reads has its own entry."""

    url: str
    status: Literal["read", "empty", "not_opened"]
    chars: int | None = None  # its length as read, for ``read``
    whole: bool | None = None  # whether that reached the page's end, for ``read``
    error: str | None = None  # why it wasn't opened, for ``not_opened``


class EvidenceReport(BaseModel):
    """One answer's fact-check: its requirements and how the answer covers them, the verifier's checked report, and
    the web calls behind it."""

    requirements: list[ReportRequirement] = []
    derivation: list[Any] = []
    checks: list[ReportCheck] = []
    verification: ReportVerification = ReportVerification()
    tool_calls: list[str] = []  # each web call: the tool's name and the start of its input
    tool_errors: int = 0  # how many of them failed
    # Search results withheld and page reads refused because they were benchmark answer keys or dataset pages.
    blocked_urls: int = 0
    # The verifier ran out of time and wrote its report early: the answer's time is a floor, not its full time.
    hit_time_budget: bool = False
    # Why there was no fact-check to run, so no verifier call and no web call: "empty answer" for an answer with
    # nothing to check (empty, whitespace, or JSON with no populated value: ``schema_check.is_empty_answer``).
    skipped: Literal["empty answer"] | None = None
    # The claims chosen before the first web call; None for a version without that stage (``claim_list_prompt``).
    claims_to_check: list[ListedClaim] | None = None
    # The pages asked for; None for a version that reads only a page's first part (``whole_page_chars``).
    pages: list[PageRead] | None = None

    def citation_precision(self) -> float | None:
        """Of the answer's own citations the verifier could judge, the share that support their claim; None with none
        judged. Counted from the report, no model call."""
        judged = [c.supports for c in self.verification.citation_checks if c.supports is not None]
        return sum(judged) / len(judged) if judged else None

    def claim_support_rate(self) -> float | None:
        """Of the answer's claims with a verdict, the share the evidence supports (contradicted and unverifiable ones
        are not); None with no verdict. Counted from the report, no model call."""
        verdicts = [c.verdict for c in self.verification.claims if c.verdict is not None]
        return verdicts.count("supported") / len(verdicts) if verdicts else None
