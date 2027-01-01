"""The input of ``webench explain``: ``manifest.json`` (``ExplainManifest``) says what was compared and how the
benchmark counts, and ``answers.jsonl`` holds one ``ExplainAnswer`` per question an arm answered."""

import json
from typing import Literal, Self

from pydantic import Field, model_validator

from webench.models import Record

CallRole = Literal["work", "poll", "page"]
"""``work`` asks for something new, ``poll`` asks whether a job has finished, ``page`` reads more of a result already
returned."""
CallStatus = Literal["ok", "error", "refused"]
AnswerStatus = Literal["ok", "failed", "timeout"]
PercentileRule = Literal["nearest_rank", "floor_rank", "count_rank"]
"""How a benchmark picks a percentile of n sorted values: ``nearest_rank`` takes index round(q(n-1)), ``floor_rank``
int(q(n-1)), ``count_rank`` int(qn). The first two take the usual median; ``count_rank`` takes its own at q = 0.5."""


BUILT_IN_MEASURES = frozenset(
    {"total_cost_usd", "web_cost_usd", "model_cost_usd", "latency_s", "latency_p50_s", "latency_p90_s", "web_calls"}
)
"""What a report measures on its own, so no metric may take these names."""


class ExplainCall(Record):
    """One web call an arm's agent made."""

    tool: str  # as the agent called it
    method: str | None = None  # what ran: search, extract, research, ...; None when the trace doesn't say
    provider: str | None = None
    effort: str | None = None  # the provider's effort level or mode; None when the trace doesn't say
    role: CallRole = "work"
    status: CallStatus = "ok"
    # its share of the answer's web cost, so a job priced at its start and corrected later may be below 0; None: unknown
    cost_usd: float | None = None
    # what a cost_usd of 0 stands for: a call that was free, or one logged at $0 because its price wasn't known. None:
    # the trace doesn't say. A new adapter leaves cost_usd out instead of writing "unknown"
    zero_cost: Literal["free", "unknown"] | None = None
    latency_s: float | None = Field(default=None, ge=0)
    provider_retries: int | None = Field(default=None, ge=0)  # providers tried before the one that answered
    stand_in_price: bool = False  # priced by a stand-in, not a stated or listed price
    # seconds from the answer's start: when the call started running, and when the agent issued it
    start_s: float | None = Field(default=None, ge=0)
    issued_s: float | None = Field(default=None, ge=0)
    result_tokens: int | None = Field(default=None, ge=0)  # that its result added to the model's context
    markup_tokens: int | None = Field(default=None, ge=0)  # of those, link and image markup inside the text

    @model_validator(mode="after")
    def _fields_agree(self) -> Self:
        if self.zero_cost is not None and self.cost_usd != 0:
            raise ValueError(f"zero_cost says what a cost_usd of 0 means, and cost_usd is {self.cost_usd}")
        if self.issued_s is not None and self.start_s is not None and self.issued_s > self.start_s:
            raise ValueError(f"issued_s ({self.issued_s}) is after start_s ({self.start_s})")
        if self.markup_tokens is not None and self.markup_tokens > (self.result_tokens or 0):
            raise ValueError(f"markup_tokens ({self.markup_tokens}) is more than result_tokens ({self.result_tokens})")
        return self


class ExplainAnswer(Record):
    """One arm's answer to one question."""

    question_id: str
    question_type: str | None = None
    arm: str
    setup: str = "default"  # who answered: the agent and model. Arms are compared within a setup
    condition: str = "default"  # what the arms were held to, such as a deadline. Conditions are never pooled
    repeat: int = Field(default=0, ge=0)
    status: AnswerStatus = "ok"
    error: str | None = None
    scores: dict[str, float | None] = Field(default_factory=dict)
    """By metric. A metric left out doesn't apply to the question; None: it applies but wasn't scored."""
    web_cost_usd: float | None = None
    model_cost_usd: float | None = None
    latency_s: float | None = Field(default=None, ge=0)
    model_turns: int | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)
    budget_usd: float | None = Field(default=None, ge=0)
    deadline_s: float | None = Field(default=None, ge=0)
    calls: list[ExplainCall] = Field(default_factory=list)
    trace: str | None = None  # where the full trace is, for whoever may read it


class Metric(Record):
    """One quality score. The manifest's first metric is the headline."""

    name: str
    label: str
    decimals: int = Field(default=1, ge=0, le=6)
    failed_score: float | None = 0.0  # what a failed answer counts; None leaves it out
    unscored: Literal["leave_out", "zero"] = "leave_out"


class Contrast(Record):
    """Two arms compared on the questions both answered: ``later`` less ``reference``."""

    name: str
    later: str
    reference: str
    varies: str | None = None  # the one thing that differs between the arms; None when several do
    also_differs: list[str] = Field(default_factory=list)  # other known differences, so what can't be told apart


class Shift(Record):
    """How a contrast changes from one condition to another, over the questions asked in both."""

    name: str
    contrast: str
    from_condition: str
    to_condition: str
    varies: str  # what differs between the conditions


class Methodology(Record):
    """How the benchmark pairs and aggregates, so this report counts as its own report does. Answers pair by setup,
    condition, question and repeat, every pair counts once, and a resample draws questions, keeping one question's
    pairs together."""

    seed: int = 0
    resamples: int = Field(default=2000, ge=100)
    percentiles: PercentileRule = "nearest_rank"
    min_pairs: int = Field(default=5, ge=2)  # fewer questions get no interval and no verdict
    notes: list[str] = Field(default_factory=list)


class PriceBasis(Record):
    what: str
    basis: str  # reported by the provider, a list price, tokens at a price table, ...
    as_of: str | None = None


class Exclusion(Record):
    what: str
    count: int = Field(ge=0)
    reason: str


class ExplainManifest(Record):
    schema_version: Literal[1] = 1
    benchmark: str
    dataset: str
    arms: dict[str, str]  # arm -> what it is, in a few words
    metrics: list[Metric] = Field(min_length=1)
    contrasts: list[Contrast] = Field(min_length=1)
    shifts: list[Shift] = Field(default_factory=list)
    methodology: Methodology = Methodology()
    versions: dict[str, str] = Field(default_factory=dict)
    pricing: list[PriceBasis] = Field(default_factory=list)
    exclusions: list[Exclusion] = Field(default_factory=list)
    limits: list[str] = Field(default_factory=list)  # known caveats, printed as given

    @model_validator(mode="after")
    def _names_resolve(self) -> Self:
        contrasts = {contrast.name for contrast in self.contrasts}
        named = {arm for contrast in self.contrasts for arm in (contrast.later, contrast.reference)}
        if unknown := sorted(named - self.arms.keys()):
            raise ValueError(f"contrasts name arms the manifest doesn't list: {', '.join(unknown)}")
        if unknown := sorted({shift.contrast for shift in self.shifts} - contrasts):
            raise ValueError(f"shifts name contrasts the manifest doesn't list: {', '.join(unknown)}")
        for kind, names in (
            ("metrics", [metric.name for metric in self.metrics]),
            ("contrasts", [contrast.name for contrast in self.contrasts]),
        ):
            if len(set(names)) != len(names):
                raise ValueError(f"two {kind} share a name")
        if taken := sorted({metric.name for metric in self.metrics} & BUILT_IN_MEASURES):
            raise ValueError(f"the report has its own measures called {', '.join(taken)}: rename those metrics")
        return self


class ExplainInput(Record):
    manifest: ExplainManifest
    answers: list[ExplainAnswer]


class ReferenceTotal(Record):
    """One number of the benchmark's own report, for ``--verify``: an arm's total, or a contrast's difference with
    its interval."""

    subject: str  # an arm's or a contrast's name
    condition: str = "default"
    measure: str  # a measure of the report: a metric's name, or web_cost_usd, latency_p90_s, ...
    value: float
    low: float | None = None
    high: float | None = None
    tolerance: float = Field(default=1e-6, ge=0)


if __name__ == "__main__":
    schemas = {model.__name__: model.model_json_schema() for model in (ExplainManifest, ExplainAnswer, ReferenceTotal)}
    print(json.dumps(schemas, indent=2))
