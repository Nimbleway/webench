"""The free replay stage: the web calls a run logged, planned again by the base build and by the candidate, with no
web call, no judge and no key.

Each side's ``plan()`` says which tool, backend and tier it would pick for a logged request at the budget left at
that call. The report compares the two call by call and prices each side's picks from the candidate's own table of
measured tiers: ``method_table.json`` (router 0.2 on), else ``provider_table.json`` (router 0.1, search only). A pick
is priced by the row of its exact backend and effort; one with no row is ``unmeasured``: counted and named, never
scored as 0.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from statistics import fmean
from typing import Any, Literal, Protocol

from webench.agent.served import is_follow_up
from webench.agent.web import REQUEST_CHARS
from webench.errors import InvalidManifest
from webench.models import Record, Response
from webench.rules import final_responses
from webench.store import RunFolder, read_json_record, read_jsonl
from webench.validation.manifest import read_validation
from webench.validation.report import VALIDATION_REPORT_FILE, ValidationReport, latest_report

Side = Literal["base", "candidate"]
SIDES: tuple[Side, ...] = ("base", "candidate")
BUDGET_RULE = (
    "budget left at a call: its answer's budget less the earlier calls' fees (an unknown fee takes nothing); "
    "an upper bound, since the model's tokens spend it too"
)
SHA_CHARS = 12  # of a build's sha256 in the summary
CLIPPED = (
    "{n} request{s} {are} {chars} characters long, all a run records of one: planned as recorded, it may be the "
    "start of a longer request"
)


class LoggedCall(Record):
    """One web call a run logged, and the budget left when it was made."""

    agent_config: str
    prompt_id: str
    n: int  # its place among its answer's web calls that bought something, from 0
    request: str | None
    budget_left_usd: float

    @property
    def clipped(self) -> bool:
        """Whether the run may have recorded only the request's start (``agent.web.REQUEST_CHARS``)."""
        return self.request is not None and len(self.request) >= REQUEST_CHARS


class Pick(Record):
    """What a build's ``plan()`` picks for a request: the tool, the first backend it would try (WebRouter's own id,
    ``tool:provider[:mode]``) and the effort it asks; or why it couldn't plan."""

    tool: str | None = None
    backend: str | None = None
    effort: str | None = None
    error: str | None = None

    @property
    def label(self) -> str:
        """``search:parallel:turbo``, ``research:nimble@high``; ``error`` for a failed plan."""
        if self.error is not None:
            return "error"
        return (self.backend or f"{self.tool}:?") + (f"@{self.effort}" if self.effort else "")


class Price(Record):
    """A measured tier: quality from 0 to 1 and US dollars per call."""

    quality: float
    cost_usd: float


METHOD_TABLE = "method_table.json"
PROVIDER_TABLE = "provider_table.json"


def price_table(
    method_table: Sequence[Mapping[str, Any]] | None, provider_table: Mapping[str, Any] | None
) -> tuple[str | None, dict[str, Price]]:
    """Price method rows directly. WebRouter uses provider-table search tiers when the method table has no search."""
    rows = method_table or []
    prices = {
        f"{row['method']}:{row['provider']}"
        + (f":{row['mode']}" if row.get("mode") else "")
        + (f"@{row['effort']}" if row.get("effort") else ""): Price(quality=row["quality"], cost_usd=row["cost"])
        for row in rows
    }
    sources = [METHOD_TABLE] if prices else []
    if provider_table and not any(row["method"] == "search" for row in rows):
        search_prices = {
            row["id"]: Price(quality=row["quality"] / 100, cost_usd=row["usd_per_1k"] / 1000)
            for row in provider_table.get("search", [])
            if isinstance(row, dict) and "id" in row
        }
        if search_prices:
            prices.update(search_prices)
            sources.append(PROVIDER_TABLE)
    return " and ".join(sources) or None, prices


class Build(Record):
    """The WebRouter one side imported: its requirement, ``web_router.__version__``, a sha256 over its files, the
    table its tiers are priced from, and the providers it planned as configured (that table's, under placeholder
    keys)."""

    webrouter: str
    version: str
    sha256: str
    prices_from: str | None = None
    assumed_configured: list[str] = []


class Planner(Protocol):
    """One side's build, planning offline, with its own measured tiers (``price_table``; empty when it has none)."""

    @property
    def build(self) -> Build: ...

    @property
    def prices(self) -> Mapping[str, Price]: ...

    def plan(self, request: str, budget_usd: float) -> Pick: ...

    def close(self) -> None: ...


class ChangedCall(Record):
    """A call the two builds pick differently, or that either failed to plan (its ``error`` says why)."""

    agent_config: str
    prompt_id: str
    n: int
    budget_left_usd: float
    base: Pick
    candidate: Pick


class Predicted(Record):
    """A side's picks priced from the candidate's method table: means over the measured ones."""

    measured: int
    unmeasured: dict[str, int]  # pick label -> calls
    quality: float | None
    cost_usd: float | None


class ReplayReport(Record):
    logs: str | None = None  # relative to replay.json, unique to the attempt that produced it
    base: Build
    candidate: Build
    budget_rule: str = BUDGET_RULE
    calls: int
    clipped: int = 0  # calls whose request may be only the start of what was asked (``LoggedCall.clipped``)
    planned: int  # calls both sides planned
    missing_requests: list[LoggedCall] = []
    errors: dict[Side, int]
    same_tool: int  # planned calls both sides give the same tool
    same_pick: int  # and the same backend and tier
    tool_agreement: float | None  # same_tool of planned
    pick_agreement: float | None  # same_pick of planned
    predicted: dict[Side, Predicted]
    changed: list[ChangedCall]
    min_tool_agreement: float | None = None

    @property
    def passed(self) -> bool:
        """True unless a minimum tool agreement is set and missed: replay never gates by itself."""
        return self.min_tool_agreement is None or (self.gated_agreement or 0.0) >= self.min_tool_agreement

    @property
    def gated_agreement(self) -> float | None:
        """The share the gate holds to its minimum: ``same_tool`` of every logged call, not of the planned ones.
        A call either build failed to plan agrees on nothing, or a build that plans one call in a hundred would pass
        on that one."""
        return _share(self.same_tool, self.calls)


def logged_calls(folder: RunFolder, *, models: Sequence[str] | None = None) -> list[LoggedCall]:
    """Every web call of each question's final answer in a validation folder, in order, with the budget left at it
    (``BUDGET_RULE``). Only the agent configs of ``models`` when given, and only the latest build of each: a folder
    outlives a candidate and keeps the earlier ones' answers under the same agent config name."""
    manifest = read_validation(folder)
    # A folder from before stages had their own folders keeps its one report at its root.
    completed = latest_report(folder.root) or read_json_record(folder.root / VALIDATION_REPORT_FILE, ValidationReport)
    if completed is None:
        # Folders exported without a report retain the legacy per-name selection.
        recorded = manifest.agent_configs
        latest = {config.name: config_hash for config_hash, config in recorded.items()}
        configs = {config_hash: recorded[config_hash] for config_hash in latest.values()}
    else:
        if completed.run_hash != manifest.run_hash:
            raise InvalidManifest(f"{folder.root}: report.json and validation.json identify different runs")
        selected = {side.agent_config_hash for model in completed.models for side in (model.base, model.candidate)}
        if selected - manifest.agent_configs.keys():
            raise InvalidManifest(f"{folder.root}: report.json references a build missing from validation.json")
        configs = {key: manifest.agent_configs[key] for key in selected}
    finals = final_responses(read_jsonl(folder.responses, Response))
    calls = []
    for response in finals.values():
        config = configs.get(response.vendor_config_hash)
        if config is None or (models is not None and config.model not in models):
            continue
        spent = 0.0
        web = (step for step in response.steps if step.kind == "web_call" and not is_follow_up(step.method or ""))
        for n, step in enumerate(web):
            left = max(config.budget_usd - spent, 0.0)
            spent += step.cost_usd or 0.0
            calls.append(
                LoggedCall(
                    agent_config=config.name,
                    prompt_id=response.prompt_id,
                    n=n,
                    request=step.request,
                    budget_left_usd=left,
                )
            )
    return calls


def _predicted(picks: Sequence[Pick], prices: Mapping[str, Price]) -> Predicted:
    found = [prices[pick.label] for pick in picks if pick.label in prices]
    unmeasured = Counter(pick.label for pick in picks if pick.label not in prices)
    return Predicted(
        measured=len(found),
        unmeasured=dict(sorted(unmeasured.items())),
        quality=fmean(price.quality for price in found) if found else None,
        cost_usd=fmean(price.cost_usd for price in found) if found else None,
    )


def _share(hits: int, of: int) -> float | None:
    return hits / of if of else None


def replay(
    calls: Sequence[LoggedCall], base: Planner, candidate: Planner, *, min_tool_agreement: float | None = None
) -> ReplayReport:
    """Compare calls both sides planned and price each side's successful picks. The gate counts every logged call."""
    missing_requests = [call for call in calls if call.request is None]
    pairs = [
        (call, base.plan(call.request, call.budget_left_usd), candidate.plan(call.request, call.budget_left_usd))
        for call in calls
        if call.request is not None
    ]
    both = [(call, b, c) for call, b, c in pairs if b.error is None and c.error is None]
    table = candidate.prices
    same_tool = sum(b.tool == c.tool for _, b, c in both)
    same_pick = sum(b.label == c.label for _, b, c in both)
    return ReplayReport(
        base=base.build,
        candidate=candidate.build,
        calls=len(calls),
        clipped=sum(call.clipped for call in calls),
        planned=len(both),
        missing_requests=missing_requests,
        errors={
            "base": sum(b.error is not None for _, b, _ in pairs),
            "candidate": sum(c.error is not None for _, _, c in pairs),
        },
        same_tool=same_tool,
        same_pick=same_pick,
        tool_agreement=_share(same_tool, len(both)),
        pick_agreement=_share(same_pick, len(both)),
        predicted={
            "base": _predicted([b for _, b, _ in pairs if b.error is None], table),
            "candidate": _predicted([c for _, _, c in pairs if c.error is None], table),
        },
        changed=[
            ChangedCall(
                agent_config=call.agent_config,
                prompt_id=call.prompt_id,
                n=call.n,
                budget_left_usd=call.budget_left_usd,
                base=b,
                candidate=c,
            )
            for call, b, c in pairs
            if b.label != c.label or b.error is not None  # two failed plans share a label, and still need a reader
        ],
        min_tool_agreement=min_tool_agreement,
    )


def terminal_text(text: str) -> str:
    """``text`` with anything a terminal would act on escaped: names and labels come from the replayed folder."""
    return "".join(char if char.isprintable() else char.encode("unicode_escape").decode("ascii") for char in text)


def _percent(share: float | None, hits: int | None = None, of: int = 0) -> str:
    if share is None:
        return "-"
    return f"{100 * share:.1f}%" + ("" if hits is None else f" ({hits} of {of})")


def _price_line(side: Side, predicted: Predicted) -> str:
    quality = "-" if predicted.quality is None else f"{predicted.quality:.3f}"
    cost = "-" if predicted.cost_usd is None else f"{predicted.cost_usd:.4f}"
    counts = f"{predicted.measured} measured"
    if predicted.unmeasured:
        counts += "; unmeasured: " + ", ".join(
            f"{terminal_text(label)} {n}" for label, n in predicted.unmeasured.items()
        )
    return f"  {side:9}  quality {quality}  ${cost}  ({counts})"


def _gate_line(report: ReplayReport) -> str:
    if report.min_tool_agreement is None:
        return "gate: none (replay gates only with --min-tool-agreement)"
    verdict = "passed" if report.passed else "FAILED"
    relation = "is at least" if report.passed else "is below"
    agreement = _percent(report.gated_agreement, report.same_tool, report.calls)
    minimum = _percent(report.min_tool_agreement)
    return f"gate: the same tool on {agreement} of the logged calls {relation} {minimum}: {verdict}"


def _clipped_lines(report: ReplayReport) -> list[str]:
    if not report.clipped:
        return []
    one = report.clipped == 1
    return [
        "  " + CLIPPED.format(n=report.clipped, s="" if one else "s", are="is" if one else "are", chars=REQUEST_CHARS)
    ]


def summary(report: ReplayReport) -> str:
    """The report as the command prints it."""
    lines = [
        f"replay: {report.calls} logged web calls; no web call, no judge, no key",
        *(
            f"  {side:9}  webrouter {build.version}  sha256 {build.sha256[:SHA_CHARS]}  {build.webrouter}"
            for side, build in (("base", report.base), ("candidate", report.candidate))
        ),
        f"  {report.budget_rule}",
        *_clipped_lines(report),
        *([f"missing request text: {len(report.missing_requests)}"] if report.missing_requests else []),
        f"tool agreement     {_percent(report.tool_agreement, report.same_tool, report.planned)}",
        f"provider and tier  {_percent(report.pick_agreement, report.same_pick, report.planned)}",
        f"plan errors        base {report.errors['base']}, candidate {report.errors['candidate']}",
        f"predicted per call, from the candidate's {report.candidate.prices_from or 'tables (it has none)'}:",
        *(_price_line(side, report.predicted[side]) for side in SIDES),
        f"changed or failed calls: {len(report.changed)}",
        *(
            terminal_text(
                f"  {call.prompt_id} #{call.n} {call.agent_config}  {call.base.label} -> {call.candidate.label}"
            )
            for call in report.changed
        ),
        _gate_line(report),
    ]
    return "\n".join(lines) + "\n"
