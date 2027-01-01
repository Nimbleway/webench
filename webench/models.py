"""The record schemas. Terms follow the WebRouter glossary: a prompt, its vertical, a response.

Every record carries ``schema_version``; readers refuse any other version (``store``).
"""

from datetime import date, datetime
from typing import Any, Literal, NamedTuple, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from webench.agent.arms import DEFAULT_ARM, Arm

Vertical = Literal["search", "research"]
"""What a vendor config is asked: the tools vendors are benchmarked on. The data files, vendor configs and board.json
call it ``tool``."""
Tool = Literal["search", "research", "extract", "browse"]
"""What a question was written for. A vendor run takes the questions of its vendor configs' tool; an agent answers a
question of any tool, with whichever web calls it chooses."""
ANSWER_WRITER_TOOLS: frozenset[Vertical] = frozenset({"search"})
"""The tools whose vendors return results, not an answer: our answer writer writes the response from them."""


def uses_answer_writer(tool: Vertical) -> bool:
    return tool in ANSWER_WRITER_TOOLS


Tier = Literal["low", "medium", "high", "base"]
Split = Literal["pick", "test"]
ResponseStatus = Literal["ok", "vendor_error", "our_error", "pending"]
StepKind = Literal["vendor", "answer_writer", "model_turn", "web_call"]
"""A vendor config's response has a ``vendor`` step, then (for search) an ``answer_writer`` one. An agent's answer has
its ``model_turn``s and the ``web_call``s the model made between them."""
WEB_CALL_FIELDS = (
    "request",
    "method",
    "served_by",
    "router",
    "reason",
    "error",
    "wait_s",
    "flagged",
    "effort",
    "tries",
    "start_s",
    "result_chars",
    "markup_chars",
)
"""The ``Step`` fields that only a ``web_call`` step fills."""
Side = Literal["base", "candidate", "alone"]
"""Which side of a comparison an agent config is on: the released router, the one proposed to replace it, or no web
tool at all (``alone``), which the lift of the other two is measured against."""
CostSource = Literal["reported", "estimated", "reconciled"]
"""Where a step's cost came from: ``reported`` by the vendor with its answer, ``estimated`` (a list price, or the
config's own ``price_usd``), or ``reconciled``: measured later from the vendor's own account of the call
(``webench costs reconcile``)."""
MEASURED_COST_SOURCES: frozenset[CostSource] = frozenset({"reported", "reconciled"})
VerdictStatus = Literal["ok", "partial", "error"]
ErrorKind = Literal[
    "credit",
    "auth",
    "config",
    "rate_limit",
    "timeout",
    "upstream",
    "not_found",
    "target",
    "transport",
    "empty",
    "job_lost",
    "rejected",
]
"""Why a vendor or answer-writer call failed, as ``vendors.errors.classify_failure`` and the tools name it."""

LEGACY_ANSWER_WRITER_PREFIX = "answer_writer."  # how error_kind marked the failed step before ``failed_step``


class Record(BaseModel):
    """Frozen, and refuses unknown fields: the base of every model webench writes or passes around."""

    model_config = ConfigDict(frozen=True, extra="forbid")


TODAY = "{today}"  # in a prompt, the day it is asked (``Prompt.as_of``)


class Prompt(BaseModel):
    """One benchmark item. The data files call the vertical ``tool`` and the text ``query``."""

    model_config = ConfigDict(frozen=True, extra="allow", populate_by_name=True)

    schema_version: Literal[1] = 1
    id: str
    vertical: Tool = Field(alias="tool")
    text: str = Field(alias="query")
    category: str | None = None
    difficulty: str | None = None
    reference_date: date | None = None
    output_schema: dict[str, Any] | None = None  # the JSON schema the answer should match; the judge checks it
    split: Split
    # A question built from a job's instructions and one task (``text`` holds both, and the schema), kept apart so a
    # vendor can be sent them in its own fields (``vendors.research_request``). ``use_case`` is the job's kind
    # (``research``, ``dataset_building``); ``tier_hint`` the tier it's meant to run at (``run --tier-hint``).
    instructions: str | None = None
    task: str | None = None
    use_case: str | None = None
    tier_hint: Tier | None = None

    def as_of(self, day: date) -> "Prompt":
        """The prompt with every ``{today}`` (``TODAY``) set to ``day``: a job is asked as of the day it runs, as the
        old benchmark asked it, and the judge reads its question as of that same day. The prompt itself when it has
        none, in its text, instructions or task."""
        fields = {"text": self.text, "instructions": self.instructions, "task": self.task}
        on = day.isoformat()
        dated = {name: value.replace(TODAY, on) for name, value in fields.items() if value and TODAY in value}
        return self.model_copy(update=dated) if dated else self

    def asked_text(self) -> str:
        """The prompt as vendors are asked it: ``f"{text}\\n\\n(Asked as of {reference_date}.)"``."""
        if self.reference_date is None:
            return self.text
        return f"{self.text}\n\n(Asked as of {self.reference_date.isoformat()}.)"


def asked(prompt: Prompt, started_at: datetime) -> Prompt:
    """``prompt`` as a call that started at ``started_at`` asks it: a job's ``{today}`` set to that (UTC) day. The
    runner asks with it and the scorer judges with it, from the response's ``asked_on()``."""
    return prompt.as_of(started_at.date())


class Step(Record):
    """One paid call behind a response: the vendor call, then (for search) the answer writer; or, for an agent's
    answer, one model turn or one web call the model made.

    A ``web_call`` records what WebRouter says it did, in WebRouter's own words. Each of its fields is None when
    WebRouter didn't say: it may answer with no routing decision.
    """

    kind: StepKind
    latency_s: float = Field(ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    cost_source: CostSource | None = None
    # a reconciled step's cost and source before ``webench costs reconcile`` measured it
    replaced_cost_usd: float | None = Field(default=None, ge=0)
    replaced_cost_source: CostSource | None = None
    request_id: str | None = None
    model: str | None = None
    prompt_sha256: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    request: str | None = None  # web_call: what the model asked the web tool for
    method: str | None = None  # web_call: what the router ran (search, extract, answer, research or browse)
    served_by: str | None = None  # web_call: the attempt or provider that answered, as WebRouter names it
    router: str | None = None  # web_call: the router and release that chose, such as "data-driven 0.2.0"
    reason: str | None = None  # web_call: the router's own account of its choice
    error: str | None = None  # web_call: why it failed; the model was told, and the answer went on
    # web_call: the part of latency_s spent waiting on our own side (our queue, rate-limit backoff); an answer's net
    # latency leaves it out. None in records from before it was measured.
    wait_s: float | None = Field(default=None, ge=0)
    # web_call: True when its price is a stand-in the harness proxy flagged. Left out of a record while None, so
    # records without it read and hash as before.
    flagged: bool | None = Field(default=None, exclude_if=lambda flagged: flagged is None)
    # web_call: the provider's effort level or mode, as the harness proxy's log has it; and how many providers
    # WebRouter tried, the one that answered included. Left out of a record while None, like ``flagged``.
    effort: str | None = Field(default=None, exclude_if=lambda effort: effort is None)
    tries: int | None = Field(default=None, ge=1, exclude_if=lambda tries: tries is None)
    # web_call: when it was sent, in seconds from the answer's start. Left out of a record while None, like ``flagged``.
    start_s: float | None = Field(default=None, ge=0, exclude_if=lambda start: start is None)
    # web_call: the characters of text its result gave the model, and of those, images and link addresses. Left out of a
    # record while None, like ``flagged``.
    result_chars: int | None = Field(default=None, ge=0, exclude_if=lambda chars: chars is None)
    markup_chars: int | None = Field(default=None, ge=0, exclude_if=lambda chars: chars is None)
    # model_turn: how many turns a coding-agent CLI made in this one step, when it says. Left out while None.
    turns: int | None = Field(default=None, ge=0, exclude_if=lambda turns: turns is None)
    web_searches: int | None = Field(default=None, ge=0)  # model_turn, native arm: the vendor's built-in searches

    @model_validator(mode="after")
    def _web_call_fields_on_web_calls_only(self) -> Self:
        if self.kind == "web_call":
            return self
        if filled := [name for name in WEB_CALL_FIELDS if getattr(self, name) is not None]:
            raise ValueError(f"only a web_call step has {', '.join(filled)}; this one is a {self.kind} step")
        return self


class Response(Record):
    """What one vendor call returned, or how it failed."""

    schema_version: Literal[1] = 1
    response_id: str
    prompt_id: str
    vendor_config: str
    vendor_config_hash: str
    started_at: datetime
    # when the question was asked, when that isn't started_at: a search whose answer writer is retried from the
    # results saved earlier answers as of the day those results were searched
    asked_at: datetime | None = None
    status: ResponseStatus
    attempts: int = Field(ge=1)
    error_kind: ErrorKind | None = None
    failed_step: StepKind | None = None  # where a failed response failed: the vendor call or the answer writer
    error: str | None = None
    text: str | None = None
    citations: list[str] = []
    steps: list[Step] = []

    def asked_on(self) -> datetime:
        """When the question this response answers was asked (its ``{today}``): ``asked_at``, else ``started_at``."""
        return self.asked_at or self.started_at

    @model_validator(mode="before")
    @classmethod
    def _split_legacy_error_kind(cls, data: object) -> object:
        """Older records wrote ``answer_writer.<kind>`` in error_kind; read them as ``failed_step`` plus the kind."""
        if not isinstance(data, dict):
            return data
        kind = data.get("error_kind")
        if not (isinstance(kind, str) and kind.startswith(LEGACY_ANSWER_WRITER_PREFIX)):
            return data
        return {**data, "error_kind": kind.removeprefix(LEGACY_ANSWER_WRITER_PREFIX), "failed_step": "answer_writer"}

    @model_validator(mode="after")
    def _text_and_error_match_status(self) -> Self:
        has_text = bool(self.text and self.text.strip())
        if (self.status == "ok") != has_text:
            raise ValueError("a response has non-blank text exactly when its status is ok")
        if self.status in ("vendor_error", "our_error") and not self.error:
            raise ValueError(f"a {self.status} response needs its error")
        return self


class Verdict(Record):
    """One scoring of one response by one scorer version."""

    schema_version: Literal[1] = 1
    response_id: str
    prompt_id: str
    vendor_config_hash: str
    scorer_version: str
    evidence_key: str | None = None
    evidence_vendor: str | None = None
    status: VerdictStatus
    dims: dict[str, float | None] = {}
    rationale: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost_usd: float | None = None
    # Live judge usage, excluding evidence. The verdict file keeps only the total for this answer.
    judge_usage_costs: tuple[float | None, ...] | None = Field(default=None, exclude=True)
    error: str | None = None
    scored_at: datetime


class SuiteFile(Record):
    path: str
    sha256: str


ResultsAs = Literal["page_starts", "server_reply"]
"""How the answer writer reads a search's results: the first characters of each page (``tools.search.results_text``),
or the reply an assistant gets from WebRouter's MCP server (``vendors.server_reply``)."""


class AnswerWriterConfig(Record):
    """The one answer writer of a run: any LLM vendor and model, called through litellm."""

    vendor: str
    model: str
    prompt: str
    prompt_sha256: str
    temperature: float | None  # None: not sent, so the provider's default
    max_tokens: int = 1500
    results_chars: int = 30000
    results_as: ResultsAs = "page_starts"
    server_reply_sha256: str | None = None  # with "server_reply": vendors.server_reply.server_reply_sha256


class WebToolBuild(NamedTuple):
    """The WebRouter build behind a webrouter-arm agent's web tool."""

    webrouter: str  # a pinned requirement, "git:<commit>" for a checkout, or "built:..." for a built wheel
    router: str
    release: str


Harness = Literal["claude-code", "codex"]
"""The coding-agent CLI a harness run answers with."""
Server = Literal["nimble-mcp", "webrouter-mcp", "webrouter-nimble-only"]
"""The one MCP server a harness run reaches the web through."""
CostBudget = Literal["none", "enforced", "told"]
TimeBudget = Literal["none", "told"]


class HarnessSetup(Record):
    """A coding-agent CLI answering through one MCP server (``webench.harness``): which CLI and version, which
    server, the budgets it answers under, and the digest of the harness settings the arm sends."""

    harness: Harness
    server: Server
    cost_budget: CostBudget = "none"
    time_budget: TimeBudget = "none"
    cli_version: str  # as the CLI prints it: answers of different versions never pool
    settings_sha256: str  # webench.harness.plan.answer_settings_sha256: the settings that change what the arm sends


class AgentConfig(Record):
    """One model answering through the agent loop on one arm (``webench.agent.arms``): the model, what it may spend
    on a question and, on the ``webrouter`` arm, the WebRouter build and router release behind its web tool. The
    ``alone`` and ``native`` arms have no web tool of ours, so no build: those three fields are None.

    A response to an agent config carries its ``name`` as ``vendor_config`` and its hash
    (``hashing.agent_config_hash``) as ``vendor_config_hash``, so the rules, the judge and the comparisons read an
    agent's answers as they read a vendor config's.
    """

    name: str  # "<model>@<side>" or "<model>.<arm>": a label, so it isn't hashed
    model: str
    side: Side | None = None  # validate's sides; None outside a comparison of builds
    budget_usd: float = Field(gt=0)  # per question; model tokens and web fees both count against it
    price_in_per_m: float = Field(ge=0)  # USD per 1M tokens: what the budget rule prices the model's tokens at
    price_out_per_m: float = Field(ge=0)
    webrouter: str | None = None  # the build behind the tool: a pinned requirement, or "git:<commit>" for a checkout
    router: str | None = None  # the WebRouter router the tool asks, such as "data-driven"
    release: str | None = None  # the router release this side must log on every call, such as "0.2.0"
    max_calls: int = Field(default=10, ge=1)
    max_turns: int = Field(default=14, ge=1)
    prompt_sha256: str
    loop: str  # the agent loop's version: its model-call settings and result caps change only with it
    arm: Arm = DEFAULT_ARM
    search_fee_usd: float = Field(default=0.0, ge=0)  # per built-in web search, native arm: counted in cost and budget
    harness: HarnessSetup | None = None  # a coding-agent CLI instead of the agent loop; its build prices the calls

    def web_tool(self) -> WebToolBuild:
        """The build behind the web tool. ValueError on an arm that has none."""
        if self.webrouter is None or self.router is None or self.release is None:
            raise ValueError(f"{self.name} answers on the {self.arm} arm: it has no web tool of ours")
        return WebToolBuild(self.webrouter, self.router, self.release)

    @model_validator(mode="after")
    def _a_build_exactly_on_the_webrouter_arm(self) -> Self:
        build = {"webrouter": self.webrouter, "router": self.router, "release": self.release}
        if self.arm == "webrouter" and (missing := [name for name, value in build.items() if value is None]):
            raise ValueError(f"the webrouter arm needs {', '.join(missing)}: the build behind its web tool")
        if self.arm != "webrouter" and (named := [name for name, value in build.items() if value is not None]):
            raise ValueError(f"the {self.arm} arm has no web tool of ours, so no {', '.join(named)}")
        return self


class ManifestVendorConfig(Record):
    """One vendor config as ``run.json`` records it, under its hash."""

    name: str
    vendor: str
    tool: Vertical
    tier: Tier
    params: dict[str, Any] = {}


class RunManifest(Record):
    """``run.json``: what a run was set up with, written once on its first run."""

    schema_version: Literal[1] = 1
    run_hash: str
    suite: str
    # the suite's TOML, relative to data_sets/ when it's in there; None in run folders from before it was recorded
    suite_path: str | None = None
    dataset_manifest_sha256: str | None = None  # when the suite is a dataset location: its manifest.toml's sha256
    files: list[SuiteFile]
    ids_file: SuiteFile | None = None
    answer_writer: AnswerWriterConfig
    vendor_configs: dict[str, ManifestVendorConfig]  # keyed by vendor config hash
    versions: dict[str, str]
    created_at: datetime
    firecrawl_submissions_logged: bool = False  # from creation, including submissions interrupted before a result
    versions_history: list[dict[str, str]] = []  # versions of later runs, when they differ from the last seen
    # the suite's [tier_hint] table a --tier-hint run here asked by (tier -> vendor config names); empty without one.
    # A resume plans by it and a board counts by it, whatever the suite's table says later.
    tier_hint_table: dict[str, list[str]] = {}
    # the suite's [pair_tools] a run here asked every question by (tool -> vendor config name); empty without one.
    pair_tools: dict[str, str] = {}

    def tier_hint_asked(self) -> dict[str, frozenset[str]]:
        """``tier_hint_table`` as the planner reads it (``runner.plan.at_its_tier``); empty without one."""
        return {tier: frozenset(names) for tier, names in self.tier_hint_table.items()}
