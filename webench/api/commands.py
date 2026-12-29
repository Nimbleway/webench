"""The commands the CLI runs: ``suites``, ``plan``, ``run``, ``judge``, ``board`` and ``summary``.

Each wraps the records, configs, runner and scoring and returns a model from ``api.models``.
"""

import asyncio
import functools
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from webench import config, datasets, llm
from webench.api.layout import data_sets_dir, runs_dir, suites_dir
from webench.api.models import (
    BoardOutcome,
    Env,
    JudgeOutcome,
    JudgePlan,
    Plan,
    RunOutcome,
    RunRequest,
    StatusCounts,
    SuiteInfo,
    VendorConfigOutcome,
    VendorConfigPlan,
)
from webench.api.runtime import Runtime, ToolsFactory
from webench.api.setup import RunSetup, run_setup
from webench.dry_run.costs import ListPrices, RunsCostHistory
from webench.dry_run.ports import KeyStatus, PriceTable
from webench.dry_run.report import dry_run
from webench.errors import PinnedFileChanged, ScoringStopped
from webench.hashing import vendor_config_hash
from webench.metrics import status_counts, total_cost_usd
from webench.models import Prompt, Response, RunManifest, Split, Verdict
from webench.report.board import Board, LabelBoard, board_of, load_run, write_board
from webench.report.noise import render_noise, write_noise
from webench.report.summary import render_summary, rewrite_summary, write_summary
from webench.rules import Key, counted_verdicts, final_responses, select_prompts, unjudged
from webench.runner.limits import Limits
from webench.runner.plan import PlannedCalls, planned_calls
from webench.runner.run import RunTally, run_calls
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.repeat import Repeat, fixed_sample, judge_noise_by_tool, planned_sample, score_repeat
from webench.scoring.run import DEFAULT_WORKERS, responses_to_score, score_run
from webench.scoring.store import first_pass, repeat_pass
from webench.secrets import redactor
from webench.store import RunFolder, read_jsonl, read_manifest
from webench.store.folder import open_run
from webench.store.locks import JUDGE_OWNER, RUN_OWNER, FileLock
from webench.store.records import FolderRawIndex, FolderSink
from webench.vendors.errors import refused_evidence_vendor
from webench.vendors.keys import secret_values, vendor_key_missing


def suites(root: Path) -> list[SuiteInfo]:
    """``webench datasets``: every suite in ``data_sets/suites/`` and its prompt files' state."""
    return [_suite_info(root, path) for path in sorted(suites_dir(root).glob("*.toml"))]


def _suite_info(root: Path, path: Path) -> SuiteInfo:
    try:
        suite = datasets.load_suite(str(path), data_sets=data_sets_dir(root))
    except PinnedFileChanged:
        return SuiteInfo(name=path.stem, tools=[], rows_by_split={}, sha256_ok=False)
    prompts = datasets.load_prompts(suite, data_sets=data_sets_dir(root))
    rows: dict[Split, int] = dict(Counter(prompt.split for prompt in prompts))
    tools = sorted({tool for file in suite.files for tool in file.tools})
    return SuiteInfo(name=suite.name, tools=tools, rows_by_split=rows, sha256_ok=True)


def _finals(folder: RunFolder) -> dict[Key, Response]:
    return final_responses(read_jsonl(folder.responses, Response))


def _counts(responses: Sequence[Response]) -> StatusCounts:
    return StatusCounts.model_validate(status_counts(responses))


def _planned(setup: RunSetup, folder: RunFolder) -> tuple[PlannedCalls, dict[Key, Response]]:
    finals = _finals(folder)
    calls = planned_calls(
        folder,
        setup.prompts,
        finals=finals,
        selection=setup.selection,
        configs=setup.selected,
        raw_index=FolderRawIndex(folder, finals),
        answer_writer=setup.configs.answer_writer,
    )
    return calls, finals


@dataclass(frozen=True)
class _EnvKeys:
    """A dry run's key check: set or missing in ``env``, never sent anywhere (``checks`` says the rest)."""

    env: Env | None

    def check(self, vendor_config: config.VendorConfig) -> KeyStatus:
        if self.env is not None and vendor_key_missing(vendor_config.vendor, self.env):
            return "missing"
        return "found, not checked"


def plan(root: Path, request: RunRequest, env: Env | None = None, *, prices: PriceTable | None = None) -> Plan:
    """The dry run: the vendor calls still to run, and what they'd cost (``dry_run``): past
    runs' costs under ``runs/v3/`` and this run's folder, else ``prices`` (WebRouter's list prices; litellm's token
    prices for the answer writer). Writes nothing and makes no billed call.

    Every selected vendor config is planned, whatever its key: a missing one is the ``vendor keys`` check's NO."""
    setup = run_setup(root, request)
    calls, finals = _planned(setup, RunFolder(setup.run_dir))
    answer_writer = setup.configs.answer_writer
    writer_model = llm.model_name(answer_writer)
    folders = [setup.run_dir, *sorted(path for path in runs_dir(root).glob("*") if path.is_dir())]
    report = dry_run(
        calls,
        history=RunsCostHistory.read(folders, writer_model),
        prices=prices or ListPrices(),
        key_checker=_EnvKeys(env),
        per_vendor_concurrency=setup.configs.concurrency,
        answer_writer=answer_writer,
    )
    rows = [
        VendorConfigPlan(
            vendor_config=line.vendor_config,
            calls=line.calls,
            estimated_cost_usd=line.est_cost_usd,
            estimated_seconds=line.est_seconds,
            estimated_cost_source=line.est_cost_source,
        )
        for line in report.lines
    ]
    return Plan(
        run_dir=setup.run_dir,
        rows=rows,
        already_done=_counts(
            [response for key, response in finals.items() if key in calls.asked and response.status != "pending"]
        ),
        answer_writer=writer_model if any(chosen.uses_answer_writer for chosen in setup.selected) else None,
        answer_writer_calls=report.answer_writer_calls,
        answer_writer_estimated_cost_usd=report.answer_writer_est_cost_usd,
        answer_writer_estimated_cost_source=report.answer_writer_est_cost_source,
        named_folder=setup.named_folder,
        total_estimated_cost_usd=report.total_est_cost_usd,
    )


async def _run_calls(
    calls: PlannedCalls,
    tools: ToolsFactory,
    setup: RunSetup,
    env: Env,
    runtime: Runtime,
    folder: RunFolder,
    max_usd: float | None,
) -> RunTally:
    """The plan's vendor calls, with the tools open for exactly as long as they run."""
    async with tools(env, setup.configs) as opened:
        return await run_calls(
            calls,
            opened,
            Limits(per_vendor=dict(setup.configs.concurrency)),
            FolderSink(folder),
            clock=runtime.clock,
            sleeper=runtime.sleeper,
            redact=redactor(secret_values(env)),
            max_usd=max_usd,
        )


def _first_our_error(responses: Sequence[Response], redact: Callable[[str], str]) -> str | None:
    """``auth: HTTP 401: ...``, with ``answer writer`` before the kind when it's what failed; None with no our_error."""
    failed = next((response for response in responses if response.status == "our_error"), None)
    if failed is None:
        return None
    writer = "answer writer, " if failed.failed_step == "answer_writer" else ""
    return redact(f"{writer}{failed.error_kind}: {failed.error}")


def _outcome(
    folder: RunFolder,
    setup: RunSetup,
    finals: dict[Key, Response],
    asked: frozenset[Key],
    redact: Callable[[str], str],
    tally: RunTally | None = None,
) -> RunOutcome:
    """The final responses of what was asked (``asked``: the selection's prompts and vendor configs), in total and
    per vendor config by hash: other configs, prompts past ``--limit`` and an edited config's old hash aren't this
    run's, and counting their failures would keep the exit code at 1 however often it's resumed. What was asked and
    has no response at all is ``not_run``: a cancelled run, or a paused vendor, never got to it."""
    mine = {key: response for key, response in finals.items() if key in asked}
    rows = []
    for selected in setup.selected:
        config_hash = vendor_config_hash(selected, setup.configs.answer_writer)
        its = [response for (_, response_hash), response in mine.items() if response_hash == config_hash]
        rows.append(
            VendorConfigOutcome(
                vendor_config=selected.name,
                counts=_counts(its),
                cost_usd=total_cost_usd(its),
                first_our_error=_first_our_error(its, redact),
            )
        )
    every = list(mine.values())
    return RunOutcome(
        run_dir=folder.root,
        counts=_counts(every),
        rows=rows,
        cost_usd=total_cost_usd(every),
        not_run=len(asked - mine.keys()),
        stopped=tally.stopped if tally else None,
        spent_usd=tally.spent_usd if tally else 0,
        named_folder=setup.named_folder,
    )


def run(root: Path, request: RunRequest, env: Env, runtime: Runtime | None = None) -> RunOutcome:
    """Runs the plan, resuming the folder when it exists. ``request.max_usd`` stops starting vendor calls once this
    run's known spend reaches it: the outcome says why, and a resume asks the rest."""
    runtime = runtime or Runtime()
    setup = run_setup(root, request, env)
    redact = redactor(secret_values(env))
    # Locked before run.json is touched: a run refused because another is writing here leaves it as it was.
    with FileLock(RunFolder(setup.run_dir).responses, owner=RUN_OWNER, clock=runtime.clock):
        folder = open_run(
            setup.run_dir,
            setup.suite,
            prompts=setup.prompts,
            answer_writer=setup.configs.answer_writer,
            configs=setup.selected,
            versions=runtime.versions(),
            clock=runtime.clock,
            tier_hint=setup.selection.tier_hint,
            pair_tools=setup.selection.pair_tools,
        )
        calls, finals = _planned(setup, folder)
        if not calls.calls and folder.board.is_file() and folder.summary.is_file():
            return _outcome(folder, setup, finals, calls.asked, redact)
        tally = asyncio.run(_run_calls(calls, runtime.tools, setup, env, runtime, folder, request.max_usd))
        finals = _finals(folder)
        rewrite_summary(folder, finals.values(), tally, redact=redact, split=request.split)
    return _outcome(folder, setup, finals, calls.asked, redact, tally)


def judge(
    run_dir: Path,
    env: Env,
    *,
    workers: int = DEFAULT_WORKERS,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: Repeat | None = None,
    max_usd: float | None = None,
    runtime: Runtime | None = None,
) -> JudgeOutcome:
    """Scores every final ok response with no verdict from the current web-evals version, under the ``evidence``
    policy: its verdicts go to a file named for it, so scores under different policies never mix. With ``repeat``,
    instead judges a seeded sample of the answers already scored again, into the repeat pass the board never counts
    (``scoring.repeat``). ``max_usd`` stops starting answers once that much known judge spend is reached."""
    runtime = runtime or Runtime()
    folder = RunFolder(run_dir)
    manifest = read_manifest(folder)
    scorer = runtime.scorer(env, evidence)
    version = scorer.scorer_version

    def vendor_of(vendor_config_hash: str) -> str:
        return manifest.vendor_configs[vendor_config_hash].vendor

    judge_pass = first_pass(folder, version) if repeat is None else repeat_pass(folder, version)
    score = (
        functools.partial(score_run, folder, scorer)
        if repeat is None
        else functools.partial(score_repeat, folder, scorer, repeat, clock=runtime.clock)
    )
    stopped: str | None
    spent: float | None
    try:
        judge_pass.verdict_file.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(judge_pass.verdict_file, owner=JUDGE_OWNER, clock=runtime.clock):  # a second judge is refused
            scored = score(vendor_of=vendor_of, workers=workers, max_usd=max_usd)
        stopped, spent = scored.stopped, scored.cost_usd
    except ScoringStopped as error:
        stopped, spent = error.reason, error.summary.cost_usd
    finals = _finals(folder)
    ok = {response.response_id for response in finals.values() if response.status == "ok"}
    if repeat is not None:
        # The sample this pass fixed, not one drawn again now: a first pass scoring meanwhile changes what a new
        # draw would take, and none of that was ever this pass's to judge.
        ok &= set(fixed_sample(folder, version))
    left = unjudged(read_jsonl(judge_pass.verdict_file, Verdict), finals, version, ok)  # the board's rule
    first_error = stopped or left.first_error
    redact = redactor(secret_values(env))
    refused = refused_evidence_vendor(first_error or "", scorer.evidence_vendors) if repeat is None else None
    others_left = len(scorer.evidence_vendors) > 1
    return JudgeOutcome(
        run_dir=run_dir,
        scorer_version=version,
        scored=len(ok) - len(left.response_ids),
        unscored=len(left.response_ids),
        exclude_evidence=sorted({refused, *evidence.exclude}) if refused and others_left else [],
        scorer_versions=folder.scorer_versions(),
        first_error=redact(first_error) if first_error else None,
        judge_pass="first" if repeat is None else "repeat",
        spent_usd=spent or 0,
    )


def plan_judge(
    run_dir: Path,
    env: Env,
    *,
    evidence: EvidencePolicy = DEFAULT_POLICY,
    repeat: Repeat | None = None,
    runtime: Runtime | None = None,
) -> JudgePlan:
    """``judge --dry-run``: the answers ``judge`` would score in that pass and their estimated cost, with no call and
    nothing written. A repeat answer is estimated at its own first verdict's cost, which leaves out the evidence
    that verdict reused (the repeat pass gathers its own); a first-pass answer at the mean known cost of the verdicts
    so far. None when any needed cost is unknown."""
    runtime = runtime or Runtime()
    folder = RunFolder(run_dir)
    read_manifest(folder)  # NotARunFolder before anything else
    version = runtime.scorer(env, evidence).scorer_version
    finals = _finals(folder)
    first = counted_verdicts(read_jsonl(first_pass(folder, version).verdict_file, Verdict), finals, version)
    costs: list[float | None]
    if repeat is None:
        todo = responses_to_score(folder, version, first_pass(folder, version))
        known = [verdict.cost_usd for verdict in first.values() if verdict.cost_usd is not None]
        mean = sum(known) / len(known) if known else None
        costs = [mean] * len(todo)
        source = "mean judge cost of this run's verdicts so far"
    else:
        sample = planned_sample(folder, version, repeat)
        todo = responses_to_score(folder, version, repeat_pass(folder, version), response_ids=frozenset(sample))
        costs = [first[response.response_id].cost_usd if response.response_id in first else None for response in todo]
        source = "each answer's first verdict, less any evidence that one reused"
    return JudgePlan(
        run_dir=run_dir,
        scorer_version=version,
        judge_pass="first" if repeat is None else "repeat",
        calls=len(todo),
        estimated_cost_usd=None if any(cost is None for cost in costs) else sum(c for c in costs if c is not None),
        estimated_cost_source=source,
    )


def _tiers(board: Board) -> dict[str, int] | None:
    """Config hash -> the board's headline tier; None for an unscored board (it has no tiers)."""
    if board.scorer_version is None:
        return None
    return {
        result.vendor_config_hash: result.tier
        for results in board.tools.values()
        for result in results
        if result.tier is not None
    }


def board(
    run_dir: Path,
    scorer_version: str | None = None,
    *,
    labels: Sequence[str] | None = None,
    data_sets: Path = datasets.DATA_SETS,
) -> BoardOutcome:
    """Writes board.json and summary.md over everything in the run; with ``labels``, also board-<label>.json and
    summary-<label>.md per label, over only that label's prompts (from the suite's labels file, as it is now)."""
    folder = RunFolder(run_dir)
    run = load_run(folder, scorer_version)
    by_label, gained = _label_ids(run.manifest, run.prompts, labels, data_sets)  # before writing: a bad label fails
    result = board_of(run)
    finals = list(run.finals.values())
    write_board(folder, result)
    prompt_ids = {prompt.id for prompt in select_prompts(run.prompts, split=result.split)}
    noise = judge_noise_by_tool(folder, run.scorer_version, prompt_ids=prompt_ids) if run.scorer_version else {}
    noise_section = render_noise(noise, run.scorer_version) if noise and run.scorer_version else ""
    text = render_summary(run.manifest, run.prompts, finals, None, redact=str, tiers=_tiers(result))
    write_summary(folder, text + noise_section)
    for label, ids in by_label.items():
        labelled = board_of(run, only=ids)
        write_board(folder, LabelBoard(**dict(labelled), label=label), label=label)
        prompts = [prompt for prompt in run.prompts if prompt.id in ids]
        responses = [response for response in finals if response.prompt_id in ids]  # the label's spend only
        absent = gained[label]
        text = render_summary(
            run.manifest, prompts, responses, None, redact=str, label=label, label_absent=absent, tiers=_tiers(labelled)
        )
        write_summary(folder, text, label=label)
    return BoardOutcome(
        run_dir=run_dir,
        scorer_version=result.scorer_version,
        board_json=folder.board,
        summary_md=folder.summary,
        label_files=[path for label in by_label for path in (folder.label_board(label), folder.label_summary(label))],
        judge_noise=write_noise(folder, noise),
    )


def _label_ids(
    manifest: RunManifest, prompts: Sequence[Prompt], labels: Sequence[str] | None, data_sets: Path
) -> tuple[dict[str, frozenset[str]], dict[str, int]]:
    """Each label's prompt ids among the run's ``prompts``, and how many ids each gained after this run (left out,
    not an error). UnknownLabel as ``run --labels``; InvalidLabels for an id the suite doesn't have now either (a
    typo, not a prompt added since), checked against the suite's prompts only when a label has such ids."""
    if labels is None:
        return {}, {}
    suite_ref = datasets.run_suite_ref(manifest, data_sets)
    suite_labels = datasets.load_labels(suite_ref, data_sets=data_sets)
    by_label = datasets.labelled_ids_in_run(manifest.suite, suite_labels, labels, prompts)
    gained = {label: len(suite_labels[label] - ids) for label, ids in by_label.items()}
    if gained_labels := [label for label, count in gained.items() if count]:
        current = datasets.load_prompts(datasets.load_suite(suite_ref, data_sets=data_sets), data_sets=data_sets)
        datasets.labelled_ids(manifest.suite, suite_labels, gained_labels, current)  # InvalidLabels on a typo
    return by_label, gained


def summary(run_dir: Path) -> BoardOutcome:
    """``webench summary``: the same as ``board``."""
    return board(run_dir)
