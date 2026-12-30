"""``webench benchmark``: the vendor benchmark the provider table trains on, in one folder.

Each tool's suite (``[benchmark]`` in the release file) runs on every vendor config a run picks by default, then is
judged and boarded. One ``max_usd`` covers answers and judging; ``reserve_usd`` is kept back for whatever the caller
runs next. Before anything is asked, the run reserves the judge's estimate for every answer still to judge and refuses
to start when the estimate doesn't fit. The same command on the same folder resumes it and pays for no answer twice.

The folder holds one run folder per tool, ``estimate.json`` (written once, before the first call), ``cost.json`` and
``benchmark_result.json``, written last. Every path in them is relative to the folder.

``limit`` asks only the first questions of each suite: a sample that tests the benchmark end to end, whose boards
never train the provider table. A folder keeps the limit it started with."""

from pathlib import Path
from typing import Literal

from pydantic import Field

from webench.api.checks import checks, selected
from webench.api.commands import board, judge, plan, plan_judge, run
from webench.api.key_probe import probe_keys
from webench.api.layout import load_configs
from webench.api.models import Check, Env, Plan, RunRequest
from webench.api.runtime import Runtime
from webench.errors import (
    BenchmarkNotReady,
    BenchmarkOverCap,
    BenchmarkUnfinished,
    NotARunFolder,
    ReleaseTargetMissing,
    UnknownVendorConfig,
    WebenchError,
)
from webench.models import Record, Response, Verdict
from webench.release import BenchmarkRelease, read_release
from webench.storage.objects import ObjectStore
from webench.storage.results import check_results_destination, uploaded_on_error
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl
from webench.validation.commands import upload_finished

Tool = Literal["search", "research"]
ESTIMATE_FILE = "estimate.json"
COST_FILE = "cost.json"
RESULT_FILE = "benchmark_result.json"
BenchmarkVerdict = Literal["complete", "incomplete"]


class BenchmarkRequest(Record):
    out: Path
    max_usd: float = Field(gt=0, allow_inf_nan=False)
    reserve_usd: float = Field(default=0, ge=0, allow_inf_nan=False)
    release: Path
    results: str | None = None
    workers: int = 16
    limit: int = Field(default=0, ge=0)
    """Only the first N questions of each suite (0: all)."""
    check_keys: bool = False
    """Search once on each vendor first: a key the vendor refuses stops the benchmark before any paid answer."""
    skip_vendors: tuple[str, ...] = ()
    """Leave these vendors' configs out of every suite: a sample can then run while a vendor's key is refused."""
    datasets: str | None = None
    """A dataset location (a folder or s3:// prefix) holding a folder per suite: each suite is read from there."""


class Spend(Record):
    estimate_usd: float | None
    """None when some call has no price: such a run is refused before it starts."""
    actual_usd: float
    unknown_cost_calls: int = 0
    """Calls whose cost isn't known: not in ``actual_usd``."""


class ConfigSpend(Spend):
    vendor_config: str


class ToolSpend(Record):
    run: str
    """The tool's run folder, relative to the benchmark folder."""
    vendor_configs: tuple[ConfigSpend, ...]
    answer_writer: Spend
    judge: Spend


class BenchmarkCost(Record):
    """``cost.json``: per tool, what each vendor config, the answer writer and the judge were estimated to cost before
    the first call, and what every attempt spent since."""

    schema_version: Literal[1] = 1
    tools: dict[Tool, ToolSpend]
    estimate_usd: float | None
    actual_usd: float
    calls: int = 0
    """The answers still to ask when the estimate was made."""
    limit: int = 0
    """The questions per suite the folder was started with (0: all)."""


class BenchmarkResult(Record):
    """``benchmark_result.json``, written last. ``complete``: every question was asked and every answer judged."""

    schema_version: Literal[1] = 1
    result: BenchmarkVerdict
    stopped: str | None
    boards: dict[Tool, str]
    """Each tool's ``board.json``, relative to the benchmark folder."""
    cost: str = COST_FILE
    results: str | None = None
    """Where the folder was uploaded (``--results``), so a later step finds the boards there; None when it wasn't."""
    limit: int = 0
    """Above 0: a sample of that many questions per suite, whose boards ``release run`` refuses."""


class BenchmarkPlan(Record):
    """What a run of the folder would still ask and judge, and whether ``max_usd`` covers it with the reserve."""

    out: Path
    estimate: BenchmarkCost
    remaining_usd: float | None
    """The estimate of what is still to ask and judge; None when a call has no price."""
    reserve_usd: float
    max_usd: float
    checks: tuple[Check, ...]
    """Keys, answer writer, judge and suite, for both tools; a paid run refuses to start on any NO."""

    @property
    def needed_usd(self) -> float | None:
        return None if self.remaining_usd is None else self.remaining_usd + self.reserve_usd


class BenchmarkOutcome(Record):
    out: Path
    result: BenchmarkResult
    cost: BenchmarkCost
    spent_usd: float
    """What this attempt spent on answers and judging; an earlier attempt's isn't in it."""


def _settings(root: Path, request: BenchmarkRequest) -> BenchmarkRelease:
    release = root / request.release
    if (settings := read_release(release).benchmark) is None:
        raise ReleaseTargetMissing(str(release), "benchmark")
    return settings


def _run_request(
    root: Path, out: Path, tool: Tool, suite: str, request: BenchmarkRequest, max_usd: float | None = None
) -> RunRequest:
    """The run of one suite, read from ``request.datasets`` when given: the configs ``run`` would select, less those
    of ``request.skip_vendors``."""
    if request.datasets:
        suite = f"{request.datasets.rstrip('/')}/{suite}"
    asked = RunRequest(tool=tool, suite=suite, runs=out, limit=request.limit, max_usd=max_usd)
    if not request.skip_vendors:
        return asked
    kept = [
        config.name for config in selected(root, load_configs(root), asked) if config.vendor not in request.skip_vendors
    ]
    return asked.model_copy(update={"vendor_configs": kept})


def _check_skipped(root: Path, request: BenchmarkRequest) -> None:
    """UnknownVendorConfig when ``--skip-vendors`` names a vendor no config has: a typo would skip nothing.
    BenchmarkNotReady when it comes without ``--limit``: boards missing a vendor must never train the provider table,
    and only a sample's boards are refused for that."""
    vendors = {config.vendor for config in load_configs(root).configs.values()}
    if unknown := sorted(set(request.skip_vendors) - vendors):
        raise UnknownVendorConfig(f"--skip-vendors: {', '.join(unknown)} isn't a vendor of vendor_configs.toml")
    if request.skip_vendors and not request.limit:
        raise BenchmarkNotReady("--skip-vendors runs only a sample: add --limit, or leave --skip-vendors out")


def _unjudged(run_dir: Path, env: Env, runtime: Runtime) -> int:
    try:
        return plan_judge(run_dir, env, runtime=runtime).calls
    except NotARunFolder:
        return 0


def _sum(costs: list[float | None]) -> Spend:
    known = [cost for cost in costs if cost is not None]
    return Spend(estimate_usd=None, actual_usd=round(sum(known), 6), unknown_cost_calls=len(costs) - len(known))


def _actual(run_dir: Path, name: str) -> tuple[Spend, Spend]:
    """The vendor config ``name``'s spend in the folder, and its answer writer's: every final record, each a paid
    call, an earlier attempt's included. A pending job is counted with its final record."""
    paid = [
        response
        for response in read_jsonl(RunFolder(run_dir).responses, Response)
        if response.vendor_config == name and response.status != "pending"
    ]
    vendor = [step.cost_usd for response in paid for step in response.steps if step.kind == "vendor"]
    writer = [step.cost_usd for response in paid for step in response.steps if step.kind == "answer_writer"]
    return _sum(vendor), _sum(writer)


def _judged(run_dir: Path) -> Spend:
    files = sorted((run_dir / "verdicts").glob("*.jsonl")) if run_dir.is_dir() else []
    return _sum([verdict.cost_usd for path in files for verdict in read_jsonl(path, Verdict)])


def _estimate(root: Path, out: Path, settings: BenchmarkRelease, request: BenchmarkRequest) -> BenchmarkCost:
    """What the folder would still cost, per tool and vendor config, and how many answers are still to be asked."""
    tools: dict[Tool, ToolSpend] = {}
    calls = 0
    for tool, suite in settings.suites.items():
        planned = plan(root, _run_request(root, out, tool, suite, request))
        tool_calls = sum(row.calls for row in planned.rows)
        calls += tool_calls
        tools[tool] = ToolSpend(
            run=planned.run_dir.relative_to(out).as_posix(),
            vendor_configs=tuple(
                ConfigSpend(vendor_config=row.vendor_config, estimate_usd=row.estimated_cost_usd, actual_usd=0)
                for row in planned.rows
            ),
            answer_writer=Spend(estimate_usd=_writer_estimate(planned), actual_usd=0),
            judge=Spend(estimate_usd=round(tool_calls * settings.judge_estimate_usd, 6), actual_usd=0),
        )
    return BenchmarkCost(tools=tools, estimate_usd=_total(tools), actual_usd=0, calls=calls, limit=request.limit)


def _writer_estimate(planned: Plan) -> float | None:
    """The answer writer's estimate; None when it has calls to make and no price, so the run is refused."""
    if planned.answer_writer_calls == 0:
        return 0
    return planned.answer_writer_estimated_cost_usd


def _total(tools: dict[Tool, ToolSpend]) -> float | None:
    estimates = [
        spend.estimate_usd
        for tool in tools.values()
        for spend in (*tool.vendor_configs, tool.answer_writer, tool.judge)
    ]
    return None if any(value is None for value in estimates) else round(sum(v for v in estimates if v is not None), 6)


def _live_keys(root: Path, out: Path, request: BenchmarkRequest, env: Env, runtime: Runtime) -> Check:
    """``--check-keys``: one search on each vendor the benchmark's tools would call."""
    settings = _settings(root, request)
    try:
        configs = load_configs(root)
        chosen = [
            config
            for tool, suite in settings.suites.items()
            for config in selected(root, configs, _run_request(root, out, tool, suite, request))
        ]
    except WebenchError as error:
        return Check(name="live keys", ok=False, detail=f"no probe: {error}")
    return probe_keys(runtime.searcher, env, configs, chosen)


def _runs(cost: BenchmarkCost) -> dict[Tool, str]:
    return {tool: spend.run for tool, spend in cost.tools.items()}


def plan_benchmark(root: Path, request: BenchmarkRequest, env: Env, runtime: Runtime | None = None) -> BenchmarkPlan:
    """The dry run: what is still to ask and judge in ``request.out`` and its estimate; nothing written, and no call
    but ``--check-keys``' one search per vendor."""
    runtime = runtime or Runtime()
    settings = _settings(root, request)
    _check_skipped(root, request)
    out = root / request.out
    remaining = _estimate(root, out, settings, request)
    unjudged = sum(_unjudged(out / tool.run, env, runtime) for tool in remaining.tools.values())
    judge_left = unjudged * settings.judge_estimate_usd
    total = None if remaining.estimate_usd is None else round(remaining.estimate_usd + judge_left, 6)
    first = read_json_record(out / ESTIMATE_FILE, BenchmarkCost)
    found = [
        check
        for tool, suite in settings.suites.items()
        for check in checks(root, _run_request(root, out, tool, suite, request), env)
        if check.name != "run folder"
    ]
    if request.check_keys:
        found.append(_live_keys(root, out, request, env, runtime))
    if first is not None and first.limit != request.limit:
        found.append(
            Check(
                name="run folder",
                ok=False,
                detail=f"the folder was started with --limit {first.limit}: resume it with the same --limit",
            )
        )
    if first is not None and _runs(first) != _runs(remaining):
        found.append(
            Check(
                name="run folder",
                ok=False,
                detail=(
                    "the folder was started with another answer writer or suite, or, with results_as server_reply, "
                    "another WebRouter version, WEB_ROUTER_* shell setting or credential value: put it back, or "
                    "use a new --out"
                ),
            )
        )
    return BenchmarkPlan(
        out=out,
        estimate=first or remaining,
        remaining_usd=total,
        reserve_usd=request.reserve_usd,
        max_usd=request.max_usd,
        checks=tuple(dict.fromkeys(found)),
    )


def _refuse_unless_it_fits(plan_: BenchmarkPlan) -> None:
    if failed := [check for check in plan_.checks if not check.ok]:
        raise BenchmarkNotReady("; ".join(f"{check.name}: {check.detail}" for check in failed))
    if (needed := plan_.needed_usd) is None:
        unpriced = sorted(
            row.vendor_config
            for tool in plan_.estimate.tools.values()
            for row in tool.vendor_configs
            if row.estimate_usd is None
        )
        raise BenchmarkOverCap(f"no price for {', '.join(unpriced) or 'the answer writer'}: give each a price_usd")
    if needed > plan_.max_usd:
        raise BenchmarkOverCap(
            f"--max-usd ${plan_.max_usd:.2f} is below the ${needed:.2f} needed (${plan_.remaining_usd:.2f} still to "
            f"ask and judge, ${plan_.reserve_usd:.2f} reserved): raise it to at least that"
        )


def _cost(out: Path, estimate: BenchmarkCost) -> BenchmarkCost:
    tools: dict[Tool, ToolSpend] = {}
    for tool, planned in estimate.tools.items():
        run_dir = out / planned.run
        rows, writers = [], []
        for row in planned.vendor_configs:
            vendor, writer = _actual(run_dir, row.vendor_config)
            rows.append(row.model_copy(update=vendor.model_dump(exclude={"estimate_usd"})))
            writers.append(writer)
        tools[tool] = planned.model_copy(
            update={
                "vendor_configs": tuple(rows),
                "answer_writer": planned.answer_writer.model_copy(
                    update={
                        "actual_usd": round(sum(w.actual_usd for w in writers), 6),
                        "unknown_cost_calls": sum(w.unknown_cost_calls for w in writers),
                    }
                ),
                "judge": planned.judge.model_copy(update=_judged(run_dir).model_dump(exclude={"estimate_usd"})),
            }
        )
    actual = sum(
        spend.actual_usd for tool in tools.values() for spend in (*tool.vendor_configs, tool.answer_writer, tool.judge)
    )
    return estimate.model_copy(update={"tools": tools, "actual_usd": round(actual, 6)})


def _write(path: Path, record: Record) -> None:
    atomic_write(path, (record.model_dump_json(indent=2) + "\n").encode())


def _upload(out: Path, results: str | None, store: ObjectStore | None, *, complete: bool) -> None:
    upload_finished(out, results, store, complete=complete, outdated=(RESULT_FILE, COST_FILE))


def benchmark(
    root: Path, request: BenchmarkRequest, env: Env, runtime: Runtime | None = None, store: ObjectStore | None = None
) -> BenchmarkOutcome:
    """Ask, judge and board each tool's suite in ``request.out``, within ``max_usd`` less the reserve, then write the
    cost and the result, and upload the folder to ``request.results``. BenchmarkOverCap, before any call, when the
    estimate of what is left doesn't fit."""
    runtime = runtime or Runtime()
    out = root / request.out
    if request.results is not None:
        check_results_destination(out, request.results)
    settings = _settings(root, request)
    plan_ = plan_benchmark(root, request, env, runtime)
    _refuse_unless_it_fits(plan_)
    out.mkdir(parents=True, exist_ok=True)
    if not (out / ESTIMATE_FILE).is_file():
        _write(out / ESTIMATE_FILE, plan_.estimate)
    estimate = plan_.estimate
    with uploaded_on_error(lambda: _upload(out, request.results, store, complete=False), str(out)):
        budget = request.max_usd - request.reserve_usd
        calls = _estimate(root, out, settings, request).calls
        unjudged = sum(_unjudged(out / tool.run, env, runtime) for tool in estimate.tools.values())
        answers_cap = budget - (calls + unjudged) * settings.judge_estimate_usd
        spent, stopped, unfinished = 0.0, None, False
        for tool, suite in settings.suites.items():
            if (left := answers_cap - spent) <= 0:
                stopped, unfinished = stopped or f"the answers' share of the cap was spent before {tool}", True
                continue
            outcome = run(root, _run_request(root, out, tool, suite, request, left), env, runtime)
            spent += outcome.spent_usd
            stopped = stopped or outcome.stopped
            unfinished = unfinished or bool(outcome.not_run or outcome.counts.pending)
        asked = [tool for tool in settings.suites if (out / estimate.tools[tool].run / "run.json").is_file()]
        for tool in asked:
            if (left := budget - spent) <= 0:
                stopped, unfinished = stopped or f"the cap was spent before judging {tool}", True
                continue
            judged = judge(out / estimate.tools[tool].run, env, workers=request.workers, max_usd=left, runtime=runtime)
            spent += judged.spent_usd
            unfinished = unfinished or bool(judged.unscored)
            stopped = stopped or (judged.first_error if judged.unscored else None)
        for tool in asked:
            board(out / estimate.tools[tool].run)
        cost = _cost(out, estimate)
        complete = stopped is None and not unfinished
        result = BenchmarkResult(
            result="complete" if complete else "incomplete",
            stopped=stopped,
            boards={tool: f"{estimate.tools[tool].run}/board.json" for tool in asked},
            results=request.results,
            limit=request.limit,
        )
        _write(out / COST_FILE, cost)
        _write(out / RESULT_FILE, result)
    _upload(out, request.results, store, complete=True)
    return BenchmarkOutcome(out=out, result=result, cost=cost, spent_usd=round(spent, 6))


def finished_boards(folder: Path) -> tuple[str, ...]:
    """The boards of a complete benchmark in ``folder``, in its tools' order; BenchmarkUnfinished when it has no
    complete result or lacks a board it names."""
    if (result := read_json_record(folder / RESULT_FILE, BenchmarkResult)) is None:
        raise BenchmarkUnfinished(f"{folder}: no {RESULT_FILE}, so the benchmark there never finished")
    if result.result != "complete":
        raise BenchmarkUnfinished(
            f"{folder}: the benchmark is {result.result} ({result.stopped}): run it again to finish"
        )
    if result.limit:
        raise BenchmarkUnfinished(
            f"{folder}: a sample of the first {result.limit} questions of each suite: the provider table trains only "
            "on a benchmark run without --limit"
        )
    boards = tuple(folder / board for board in result.boards.values())
    if missing := [str(board) for board in boards if not board.is_file()]:
        raise BenchmarkUnfinished(f"{folder}: no {', '.join(missing)}, which {RESULT_FILE} names")
    return tuple(str(board) for board in boards)


def exit_code_for_benchmark(outcome: BenchmarkOutcome) -> int:
    """0 when complete; 1 when something is left to ask or judge: the same command again finishes it."""
    return 0 if outcome.result.result == "complete" else 1
