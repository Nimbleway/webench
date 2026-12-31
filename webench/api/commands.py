"""The commands the CLI runs: ``suites``, ``plan``, ``run``, ``board`` and ``summary`` (``api.judging`` has ``judge``).

Each wraps the records, configs, runner and scoring and returns a model from ``api.models``.
"""

import asyncio
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from webench import config, datasets, llm
from webench.api.layout import data_sets_dir, runs_dir, suites_dir
from webench.api.models import (
    BoardOutcome,
    Env,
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
from webench.errors import PinnedFileChanged
from webench.hashing import vendor_config_hash
from webench.metrics import status_counts, total_cost_usd
from webench.models import Prompt, Response, RunManifest, Split
from webench.report.board import Board, LabelBoard, board_of, load_run, write_board
from webench.report.noise import render_noise, write_noise
from webench.report.summary import render_summary, rewrite_summary, write_summary
from webench.rules import Key, final_responses, select_prompts
from webench.runner.limits import Limits
from webench.runner.plan import PlannedCalls, planned_calls, retried_only_on_request
from webench.runner.run import RunTally, run_calls
from webench.scoring.repeat import judge_noise_by_tool
from webench.secrets import redactor
from webench.store import RunFolder, read_jsonl
from webench.store.folder import open_run
from webench.store.locks import RUN_OWNER, FileLock
from webench.store.records import FolderRawIndex, FolderSink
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
    """``auth: HTTP 401: ...``, with ``answer writer`` before the kind when it's what failed; None with no our_error.
    One that a resume asks again comes before a blank reply, which has its own advice (``first_blank_error``)."""
    failures = sorted((r for r in responses if r.status == "our_error"), key=retried_only_on_request)
    if not failures:
        return None
    failed = failures[0]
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
    blanks = [r for r in every if r.status == "our_error" and retried_only_on_request(r)]
    return RunOutcome(
        run_dir=folder.root,
        counts=_counts(every),
        rows=rows,
        cost_usd=total_cost_usd(every),
        not_run=len(asked - mine.keys()),
        stopped=tally.stopped if tally else None,
        spent_usd=tally.spent_usd if tally else 0,
        needs_retry_failed=len(blanks),
        first_blank_error=_first_our_error(blanks, redact),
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
