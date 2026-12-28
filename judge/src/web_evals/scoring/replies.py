"""The shape each reply must have, as its prompt asks for it: each evidence stage's, and the judge's grade. A reply that
doesn't fit is asked again once (``roles.converse_shaped``); fields beyond these are kept.

Values are checked only where code reads them, so a model may be looser than its reply schema. A requirement's
``type``, a check's ``answer_value``, a listed claim's ``kind`` and ``derivation`` are passed on as they came: no code
reads them, and the later prompts that read the first three (completeness, the verifier) cope with a near-miss label.
Hosts that take the reply schema already hold them to it; failing a whole fact-check over one off label on a host that
doesn't would cost more."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, WithJsonSchema

from web_evals.scoring.evidence.evidence_report import CheckStatus, Verdict

# What a host that enforces a reply schema holds a field to, where that is stricter than the model: the model reads
# what code needs, the schema asks for what the prompts ask for (see the module docstring).
_STRING = WithJsonSchema({"type": "string"})
_STRING_OR_NULL = WithJsonSchema({"anyOf": [{"type": "string"}, {"type": "null"}]})


class _Reply(BaseModel):
    model_config = ConfigDict(extra="allow")


class Requirement(_Reply):
    id: Annotated[str | int, _STRING]
    requirement: str
    type: Annotated[
        str | None,
        WithJsonSchema({"type": "string", "enum": ["deliverable", "list", "count", "constraint", "format"]}),
    ] = None
    critical: bool = False


class RequirementsReply(_Reply):
    set_question: bool = False
    requirements: list[Requirement]
    derivation: Annotated[list[Any], WithJsonSchema({"type": "array", "items": {"type": "string"}})] = []


class Check(_Reply):
    id: Annotated[str | int, _STRING]
    status: CheckStatus
    answer_value: Annotated[Any, _STRING_OR_NULL] = None


class CompletenessReply(_Reply):
    checks: list[Check]


class ClaimToCheck(_Reply):
    id: Annotated[str | int, _STRING]
    kind: Annotated[Any, WithJsonSchema({"type": "string", "enum": ["answer", "extra", "value"]})] = None
    claim: str


class ClaimListReply(_Reply):
    claims: list[ClaimToCheck]


def _require_1_to_10(v: float) -> float:
    # Reject instead of clamping: an out-of-range score is a judge error.
    if not 1.0 <= v <= 10.0:
        raise ValueError(f"score {v} outside 1-10")
    return v


JudgeScore = Annotated[float, AfterValidator(_require_1_to_10)]


class DimensionGrade(BaseModel):
    """The judge's grade of one dimension (its reply schema is ``SCHEMAS[DimensionGrade]``). The rationale first, so
    the score follows from it; an integer, as the prompts ask."""

    text: str = Field(..., description="Short rationale for the score")
    score: Annotated[JudgeScore, WithJsonSchema({"type": "integer"})] = Field(
        ..., description="Between 1 and 10 inclusive"
    )


class Claim(_Reply):
    claim: str
    verdict: Verdict
    requirement_id: str | int | None = None
    evidence_url: str | None = None
    evidence: Any = None
    correct_value: Any = None


class CitationCheck(_Reply):
    url: str
    claim: str | None = None
    supports: bool | None = None


class Hallucination(_Reply):
    what: str
    kind: str | None = None
    evidence_url: str | None = None


class Verification(_Reply):
    claims: list[Claim]
    citation_checks: list[CitationCheck] = []
    missed_items: list[Any] = []
    wrongly_included_items: list[Any] = []
    hallucinations: list[Hallucination] = []
    summary: str


def shape_error(shape: type[BaseModel], reply: dict[str, Any]) -> str | None:
    """What is wrong with ``reply`` for ``shape``, in a line the model can act on; None when it fits."""
    try:
        shape.model_validate(reply)
    except ValidationError as e:
        problems = [f"{'.'.join(map(str, err['loc'])) or '(root)'}: {err['msg']}" for err in e.errors()[:4]]
        return "; ".join(problems)
    return None


_KEYWORD_ORDER = ("type", "enum", "anyOf", "properties", "items", "required", "additionalProperties")


def reply_schema(shape: type[BaseModel]) -> dict[str, Any]:
    """``shape`` as a JSON Schema a host can enforce while the model writes (strict structured output), in the subset
    every host takes: every object closed (``additionalProperties: false``), every property required (an optional one
    may be null), no titles, defaults, descriptions or numeric bounds (Claude refuses bounds; a score's 1-10 range is
    checked in code). The model still checks every reply, so a host that can't enforce a schema is asked as before."""
    generated = shape.model_json_schema()
    defs = generated.get("$defs", {})

    def strict(node: dict[str, Any]) -> dict[str, Any]:
        if "$ref" in node:
            return strict(defs[node["$ref"].rsplit("/", 1)[-1]])
        out = {k: v for k, v in node.items() if k in _KEYWORD_ORDER}
        if "properties" in out:
            out["properties"] = {name: strict(sub) for name, sub in out["properties"].items()}
            out["required"] = list(out["properties"])
            out["additionalProperties"] = False
        if "items" in out:
            out["items"] = strict(out["items"])
        if "anyOf" in out:
            out["anyOf"] = [strict(branch) for branch in out["anyOf"]]
        # Only the keywords hosts take, in a fixed order, so a host is sent the same bytes whatever pydantic emits.
        return dict(sorted(out.items(), key=lambda kv: _KEYWORD_ORDER.index(kv[0])))

    return strict(generated)


# Each one-off call's reply schema under a name, as structured output sends it (``calls.converse``'s
# ``output_schema``). The verifier's report has none: it ends a tool loop, and a reply schema on a tool loop's turns
# kept a model (GLM-5.3 on Valar) from calling its tools at all.
SCHEMAS: dict[type[BaseModel], tuple[str, dict[str, Any]]] = {
    RequirementsReply: ("requirements", reply_schema(RequirementsReply)),
    CompletenessReply: ("completeness", reply_schema(CompletenessReply)),
    ClaimListReply: ("claim_list", reply_schema(ClaimListReply)),
    DimensionGrade: ("grade", reply_schema(DimensionGrade)),
}
