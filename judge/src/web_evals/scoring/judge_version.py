"""A judge version's file (``versions/<name>.json``), read into ``JudgeVersion``: its reference models, call settings,
budgets and every prompt text, each key typed, so a file that misses or misspells one fails when it is loaded."""

from __future__ import annotations

import hashlib
import json
import re
import string
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, NonNegativeInt, PrivateAttr, model_validator

from web_evals.errors import UnknownJudgeVersion
from web_evals.scoring.evidence.report_text import REPORT_SECTIONS
from web_evals.scoring.prompt_data import DATA_TAGS
from web_evals.strict import Strict

VERSIONS_DIR = Path(__file__).resolve().parent / "versions"
# The judge version every run uses unless it asks for another shipped one (versions/<name>.json); results record it
# (``judge_version``).
JUDGE_VERSION = "web-evals-v1.0"
# The one dimension scored against the answer's output schema rather than its question.
SCHEMA_DIMENSION = "schema_compliance"
# What a dimension prompt may name in braces (``scorer._prompt_for_dimension`` fills them): SCHEMA_DIMENSION reads the
# schema's expected fields instead of the question.
_PROMPT_FIELDS = frozenset({"question", "answer", "as_of"})
_SCHEMA_PROMPT_FIELDS = frozenset({"expected_fields", "answer", "as_of"})
# A tag a prompt wraps text in; a reply-format hint such as ``<short rationale>`` is not one.
_TAG = re.compile(r"</?([A-Za-z_]\w*)>")


class _VersionPart(Strict):
    """A part of a version file: a key the code doesn't read is a mistake in the file, and a shipped version is never
    changed under a run."""


class Models(_VersionPart):
    """A model per role, as ``provider:model`` refs (``clients.models.refs.model_ref``)."""

    judge: str
    verifier: str


class RoleParams(_VersionPart):
    """What a role's calls are sent with."""

    temperature: float | None
    max_tokens: int


class VerifierThinkingBudget(_VersionPart):
    """The verifier's thinking budget per evidence stage (``fact_check``), in tokens; 0 turns thinking off."""

    requirements: NonNegativeInt
    completeness: NonNegativeInt
    verify: NonNegativeInt = Field(description="Each turn of the tool loop, its repair turn included.")


class JudgeThinkingBudget(_VersionPart):
    """The judge's thinking budget per dimension prompt, in tokens; 0 turns thinking off."""

    default: NonNegativeInt
    dimensions: dict[str, NonNegativeInt] = Field(description="The dimensions whose budget is not ``default``.")

    def for_dimension(self, dimension: str) -> int:
        return self.dimensions.get(dimension, self.default)


class ThinkingBudget(_VersionPart):
    """How many tokens each call may think for, per role. Every client sends it in its host's form to a model that
    thinks on a budget (``ModelClient.thinking_control``: GLM on Valar, Claude 4.5 and older, any model LiteLLM's list
    sends a budget to), in place of the environment's thinking settings; results record it
    (``Settings.thinking_budget``)."""

    judge: JudgeThinkingBudget
    verifier: VerifierThinkingBudget


# How hard a model that thinks by effort (Claude 4.6 and newer: adaptive thinking) thinks, in Anthropic's levels.
Effort = Literal["low", "medium", "high", "xhigh", "max"]


class VerifierEffort(_VersionPart):
    """The verifier's effort per evidence stage (``fact_check``), the same stages as ``VerifierThinkingBudget``."""

    requirements: Effort
    completeness: Effort
    verify: Effort = Field(description="Each turn of the tool loop, its repair turn included.")


class JudgeEffort(_VersionPart):
    """The judge's effort per dimension prompt."""

    default: Effort
    dimensions: dict[str, Effort] = Field(description="The dimensions whose effort is not ``default``.")

    def for_dimension(self, dimension: str) -> Effort:
        return self.dimensions.get(dimension, self.default)


class ThinkingEffort(_VersionPart):
    """How hard each call thinks, per role, for a model that thinks by effort instead of a token budget
    (``ModelClient.thinking_control``: Claude 4.6 and newer, sent adaptive thinking at this effort and no
    temperature). Each call is sent either its stage's effort or its budget (``ThinkingBudget``), never both; results
    record both (``Settings.effort``) and which one each role's model took (``Settings.thinking_control``)."""

    judge: JudgeEffort
    verifier: VerifierEffort


class Params(_VersionPart):
    judge: RoleParams
    verifier: RoleParams
    thinking_budget: ThinkingBudget
    effort: ThinkingEffort


class AnswerFormat(_VersionPart):
    """How the answer is shown to the judge (``answer_format.format_answer_for_judge``)."""

    max_chars: int
    compact_citations: bool


class ToolSpec(_VersionPart):
    """A tool the verifier may call; ``verifier.TOOL_HANDLERS`` has the code behind each name."""

    name: str
    description: str
    input_schema: dict[str, Any]


class Budgets(_VersionPart):
    """The verifier's limits per answer. Also the fields ``evidence.verify_system_prompt`` may name."""

    max_tool_calls: int
    max_claims: int
    max_cited_urls: int
    search_results: int
    snippet_chars: int
    page_chars: int
    max_seconds: int
    answer_cited_only: bool
    # Unset, a page is its first ``page_chars`` and one that couldn't be opened reads as empty (v1.0). Set, a page is
    # read up to this length, ``fetch_page`` shows its first ``page_chars`` and ``find_in_page`` searches all of it.
    whole_page_chars: int | None = None


class ReportText(_VersionPart):
    """The wording of the evidence report the dimension prompts read (``report_text.render_evidence``)."""

    requirements_heading: str
    requirement: str
    requirement_missing: str
    critical: str
    minor: str
    claims_heading: str
    claim: str
    claim_unverified: str
    claim_correct_value: str
    claim_url: str
    claim_url_unseen: str
    citations_none_opened: str
    citations_heading: str
    citation: str
    citation_supports: str
    citation_does_not_support: str
    citation_unclear: str
    citation_unopened: str
    unsupported_citation: str
    missed_items: str
    wrongly_included_items: str
    hallucinations: str
    item_separator: str
    summary: str
    # When set, shown instead of ``citations_none_opened`` when every checked citation was withheld (``verdicts``).
    citations_withheld: str | None = None


class EvidenceSettings(_VersionPart):
    """The evidence pipeline (``fact_check``): its stage prompts, tools, budgets and report wording."""

    requirements_prompt: str
    completeness_prompt: str
    verify_system_prompt: str
    verify_context: str
    tools: list[ToolSpec]
    tool_unknown: str
    tool_budget_exhausted: str
    tool_result: str
    repair_prompt: str
    repair_shape_prompt: str
    stage_retry: str
    budgets: Budgets
    report_text: ReportText
    reference_block: str
    reference_framing: str
    reference_heading: str
    metric_sections: dict[str, list[str]]  # the report sections each dimension reads
    score_without_evidence: list[str]  # dimensions still scored, from the answer alone, when evidence failed
    search_providers: list[str]
    # When set, the verifier lists the claims to check with it before its first web call; unset, there is no such stage.
    claim_list_prompt: str | None = None


class SchemaFieldCheckText(_VersionPart):
    """The wording of schema_compliance's field check (``schema_check.schema_field_check``)."""

    summary: str
    missing: str
    block: str
    # Fields that are null where the schema permits null: not populated, but no violation either. The default is the
    # wording of every version whose file predates it (v1.0), which can't change once shipped.
    allowed_nulls: str = " Allowed nulls (the schema permits null: not a violation, but no data): {count} ({fields})."
    # When set, the check lists fields absent from their record (under ``missing``) apart from fields present but empty
    # (null, "", a placeholder; under this wording), each with "k of n records" for a field of an array. Empty: one
    # Missing/empty list, as v1.0 first shipped.
    empty: str = ""


class ScoringText(_VersionPart):
    """The text the dimension prompts and the judge's reply format share (``scorer``)."""

    as_of: str
    grade_json_suffix: str
    strict_json_retry: str
    evidence_unavailable_note: str
    schema_field_check: SchemaFieldCheckText


class DimensionPrompt(_VersionPart):
    prompt: str


class JudgeVersion(_VersionPart):
    """One judge version: everything that decides its scores and lives in its file rather than in the code."""

    version: str
    description: str
    # The models this version's published scores and calibration points were measured with: a record, never a
    # default. No call is made with them; the user names the model (``Judge(model=...)``, ``--model``).
    reference_models: Models
    params: Params
    answer_format: AnswerFormat
    evidence: EvidenceSettings
    scoring: ScoringText
    metrics: dict[str, DimensionPrompt]  # one prompt per dimension, in the order results list them
    _sha256: str = PrivateAttr(default="")

    @property
    def dimensions(self) -> tuple[str, ...]:
        """The dimensions this version scores, in its file's order."""
        return tuple(self.metrics)

    @model_validator(mode="after")
    def _names_agree(self) -> JudgeVersion:
        """Every name the file uses refers to something real, so a typo fails at load instead of scoring a dimension
        some other way."""
        if not self.metrics:
            raise ValueError("metrics: a version scores at least one dimension")
        evidence = self.evidence
        if unknown := sorted(set(evidence.metric_sections) - set(self.metrics)):
            raise ValueError(f"evidence.metric_sections: no dimension named {', '.join(unknown)}")
        for dimension, sections in evidence.metric_sections.items():
            if unknown := sorted(set(sections) - REPORT_SECTIONS):
                raise ValueError(f"evidence.metric_sections.{dimension}: no report section {', '.join(unknown)}")
        if unknown := sorted(set(evidence.score_without_evidence) - set(self.metrics)):
            raise ValueError(f"evidence.score_without_evidence: no dimension named {', '.join(unknown)}")
        for block, dimensions in (
            ("thinking_budget", self.params.thinking_budget.judge.dimensions),
            ("effort", self.params.effort.judge.dimensions),
        ):
            if unknown := sorted(set(dimensions) - set(self.metrics)):
                raise ValueError(f"params.{block}.judge.dimensions: no dimension named {', '.join(unknown)}")
        for dimension, text in self.metrics.items():
            allowed = _SCHEMA_PROMPT_FIELDS if dimension == SCHEMA_DIMENSION else _PROMPT_FIELDS
            named = {field for _, field, _, _ in string.Formatter().parse(text.prompt) if field is not None}
            if unknown := sorted(named - allowed):
                raise ValueError(f"metrics.{dimension}.prompt: unknown placeholder {', '.join(unknown)}")
        return self

    @model_validator(mode="after")
    def _tags_are_data_tags(self) -> JudgeVersion:
        """Every tag the prompts wrap text in is one ``prompt_data.quote`` neutralises, so untrusted text can't close
        it and pass for the instructions around it."""
        tags = {tag.lower() for text in _strings(self.model_dump()) for tag in _TAG.findall(text)}
        if unknown := sorted(tags - set(DATA_TAGS)):
            raise ValueError(
                f"tags not in prompt_data.DATA_TAGS, which quote() would not neutralise: {', '.join(unknown)}"
            )
        return self

    @classmethod
    def from_file(cls, data: Mapping[str, Any]) -> JudgeVersion:
        """The version a file's JSON holds, with that JSON's digest (``sha256``)."""
        loaded = cls.model_validate(data)
        loaded._sha256 = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        return loaded

    @property
    def sha256(self) -> str:
        """SHA-256 of the file as read, as canonical JSON. Results record it (``Settings.version_sha256``), and a
        test pins it for every shipped version, so two results with the same digest ran the same prompts and
        budgets. It covers the reference models as part of the file, not the models a run used: results record
        those apart (``Settings.models``)."""
        return self._sha256


def _strings(value: Any) -> Iterator[str]:
    """Every string in a version file's JSON, however deep."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def load_version(version: str) -> JudgeVersion:
    """A shipped judge version (``versions/<name>.json``; its name is its ``version`` key).

    Raises:
        ValueError: no such version ships with this package, or its file has a key missing, unknown or of the
            wrong type (``pydantic.ValidationError`` is a ``ValueError``).
    """
    path = VERSIONS_DIR / f"{version}.json"
    # A name with a path in it, no such file, or one found whatever the name's case (macOS) is not a shipped version.
    if path.parent != VERSIONS_DIR or not path.is_file():
        raise UnknownJudgeVersion(f"unknown judge version {version!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != version:
        raise UnknownJudgeVersion(f"unknown judge version {version!r}")
    return JudgeVersion.from_file(data)


# The dimensions of JUDGE_VERSION, from its file; ``Judge.dimensions`` gives those of the version a judge runs. The
# overall score is their equal-weight mean.
DIMENSIONS = load_version(JUDGE_VERSION).dimensions
