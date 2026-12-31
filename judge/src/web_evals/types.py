"""The judge's public data types: what it takes (``JudgeInput``), what it returns (``Evidence``, with its
``EvidenceReport``, and ``Judgement``) and the web tools it searches with (``EvidenceTools``). The lines of the CLI's
files are in ``harness.records``."""

from datetime import datetime
from typing import Any, Literal, Protocol

from pydantic import Field, computed_field, model_validator

from web_evals.clients.models.base import CallSettings
from web_evals.errors import ErrorType
from web_evals.scoring.evidence.evidence_report import EvidenceReport
from web_evals.scoring.judge_version import ThinkingBudget, ThinkingEffort
from web_evals.strict import Strict

DimensionStatus = Literal["scored", "not_applicable", "error"]


class Citation(Strict):
    url: str
    title: str | None = None


class JudgeInput(Strict):
    question: str
    answer: str
    citations: list[Citation] = Field(default_factory=list, description="The sources the answer rests on, numbered.")
    output_schema: dict[str, Any] | None = Field(
        default=None,
        description=(
            "JSON Schema the answer was asked to follow. With it, schema_compliance is scored; without it, "
            "schema_compliance is not applicable and the overall is the mean of the other dimensions."
        ),
    )


class Usage(Strict):
    """Tokens one model spent for one role. A Valar model on a non-default window reads ``valar:<model>@<window>``."""

    role: Literal["verifier", "judge"]
    model: str
    calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    served_as: list[str] = Field(
        default_factory=list,
        description="What the host said served these calls: its model name, the upstream provider (OpenRouter) and "
        "backend fingerprint when given. Several entries mean the calls were not all served alike.",
    )


class Runtime(Strict):
    """The Python and the machine a result was produced on."""

    python: str = Field(description="The Python implementation and version (``CPython 3.12.4``).")
    platform: str = Field(description="The operating system and machine (``macOS-15.6-arm64-arm-64bit``).")


class Settings(CallSettings):
    """What the run was asked with: what its model calls sent (``CallSettings``' fields) and the run's own, the
    models it used among them (there is no default model: the user names it)."""

    models: dict[str, str] = Field(description="The model of each role (judge, verifier), as a model ref.")
    version_sha256: str = Field(
        description="SHA-256 of the judge version file as it ran (prompts, budgets, evidence providers, reference "
        "models). The same digest means the same prompts; the models used are in models.",
    )
    thinking_budget: ThinkingBudget | None = Field(
        default=None,
        description="How many tokens each call could think for: the judge version's budget per evidence stage "
        "(verifier) and per dimension (judge), sent to a model that thinks on a budget (thinking_control). None in "
        "results saved before it was recorded.",
    )
    effort: ThinkingEffort | None = Field(
        default=None,
        description="How hard each call could think: the judge version's effort per evidence stage (verifier) and per "
        "dimension (judge), sent to a model that thinks by effort (thinking_control) as adaptive thinking, with no "
        "temperature. None in results saved before it was recorded.",
    )
    thinking_control: dict[str, str] | None = Field(
        default=None,
        description="Which thinking setting each role's model was sent: 'effort' (Claude 4.6 and newer), 'budget' "
        "(GLM on Valar, older Claude, other models that take a thinking budget) or 'none' (the provider's default). "
        "None in results saved before it was recorded.",
    )
    evidence: str = Field(
        description="Where the web calls went: 'version' (the version's providers, one per question), or the provider "
        "pinned for every answer ('custom' for tools that don't name one)."
    )
    excluded_evidence: list[str] = Field(
        default_factory=list,
        description="Evidence providers the judge never picked ('version'): a question whose pick was one of them was "
        "picked again among the rest. Empty when none was excluded, and in results saved before it was recorded.",
    )
    dependencies: dict[str, str] = Field(
        default_factory=dict,
        description="Versions of the libraries that build every request (webrouter, and litellm and boto3 "
        "when installed).",
    )
    web_evals: str = Field(
        description="The web-evals release that produced the result. Scores are comparable within one judge version "
        "and one release: code can change scores between releases while the version file stays the same.",
    )
    # Recorded, never compared (a resume and ``--like`` ignore it): what a call sends is built by the release and the
    # ``dependencies``, so Python and the OS can't change a request. It helps tell a library's behaviour apart.
    runtime: Runtime | None = Field(
        default=None,
        description="The Python and the machine that produced the result; None in results saved before it was "
        "recorded.",
    )


class Evidence(Strict):
    """The fact-check of one answer, or why there is none."""

    judge_version: str = Field(description="The judge version (``web-evals-v1.0``).")
    key: str = Field(description="Content address of the version, question and answer.")
    report: EvidenceReport | None = Field(description="The evidence report the dimensions read; None if it failed.")
    error: str | None = None
    error_type: ErrorType | None = Field(default=None, description="Why the fact-check failed (``ErrorType``).")
    evidence_provider: str | None = Field(default=None, description="The web provider that served the web calls.")
    gathered_at: datetime = Field(
        description="When the fact-check ran (UTC). Scoring judges the answer as of this date, so evidence scored "
        "later is still read as of the day it was gathered.",
    )
    settings: Settings
    seconds: float
    usage: list[Usage]
    unreported_tool_calls: list[str] = Field(
        default_factory=list,
        description="The web calls of a fact-check that failed before its report (``<tool>:<input>``): made, so "
        "they cost. Empty when there is a report, which holds its own (``report.tool_calls``).",
    )

    @property
    def tool_calls(self) -> list[str]:
        """The web calls the verifier made: the report's, or those of a fact-check that failed."""
        return self.report.tool_calls if self.report else self.unreported_tool_calls

    @computed_field(description="Web calls the verifier made: searches and page fetches.")  # type: ignore[prop-decorator]
    @property
    def web_calls(self) -> int:
        # Counted from the tool calls, so the two never disagree.
        return len(self.tool_calls)


class Dimension(Strict):
    score: float | None = Field(description="The judge's 1-10 score; None when not applicable or failed.")
    text: str
    status: DimensionStatus
    error: str | None = None
    error_type: ErrorType | None = Field(
        default=None,
        description="Why it failed (``ErrorType``): provider_transient, provider_rejected, parse or budget. "
        "A provider_fatal failure is never a result: it raises JudgeNotConfigured.",
    )
    evidence: Literal["unavailable"] | None = Field(
        default=None,
        description="'unavailable' when the dimension was scored from the answer alone because its fact-check failed.",
    )

    @model_validator(mode="after")
    def _score_matches_status(self) -> "Dimension":
        if self.status == "scored" and (self.score is None or not 1.0 <= self.score <= 10.0):
            raise ValueError(f"a scored dimension needs a 1-10 score, not {self.score}")
        if self.status != "scored" and self.score is not None:
            raise ValueError(f"a dimension that is {self.status} has no score")
        return self


class Judgement(Strict):
    judge_version: str = Field(description="The judge version (``web-evals-v1.0``).")
    dimensions: dict[str, Dimension]
    overall: float | None = Field(
        description="Equal-weight mean of the applicable dimensions; None unless every one of them scored, so an "
        "overall is never the mean of whichever dimensions survived a failure."
    )
    scored: int = Field(description="How many dimensions scored.")
    evidence_web_calls: int
    evidence_web_evals: str = Field(
        description="The web-evals release that gathered the evidence this judgement read. It differs from "
        "settings.web_evals when saved evidence is scored by another release.",
    )
    settings: Settings
    seconds: float = Field(description="Gathering the evidence and scoring, together.")
    usage: list[Usage]


class EvidenceTools(Protocol):
    """How the verifier searches the web and reads a page, returned as text. Raise ``web_evals.EvidenceAuthError`` when
    no later call can succeed either (a missing or rejected key, exhausted quota), and any other error for a failure of
    this call alone, which the verifier works around. ``fetch`` raises ``web_evals.PageNotOpened`` when the
    provider says that it could not open the page: no failed call, but no evidence of what the page states.

    ``search`` and ``fetch`` may be called from several threads at once (the tool calls of one verifier turn run
    together), so they must be safe to call concurrently.

    Benchmark answer keys and dataset pages are kept from the verifier: a page read of one is refused before ``fetch``
    is called, and no verdict rests on one. Dropping them from search results is up to ``search``;
    ``web_evals.WebRouterEvidence`` does, and ``web_evals.is_blocked`` tells such a URL."""

    @property
    def provider(self) -> str | None:
        """The provider's name, which results record as the evidence they were gathered with (``Settings.evidence``);
        None records ``custom``."""
        ...

    def search(self, query: str, *, max_results: int = 8, snippet_chars: int = 600) -> str: ...

    def fetch(self, url: str, *, page_chars: int = 8_000) -> str: ...
