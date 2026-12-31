"""``webench judge-check``: the checks on the judge, each with a dry run and a spend cap. Each writes
``<run>/checks/<check>.json`` and ``.md`` (``scoring.checks``)."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from webench import datasets, rules
from webench.api.layout import data_sets_dir, runs_dir
from webench.api.models import CheckOutcome, CheckPlan, Env
from webench.api.runtime import Runtime
from webench.errors import InvalidRunName, NothingToCheck, ScoringStopped
from webench.models import Prompt, Record, Response, RunManifest, Split, Verdict, Vertical
from webench.ports import Clock
from webench.scoring.checks import calibrate, closed_book, pairwise, planted_errors
from webench.scoring.checks.calibrate_answers import as_prompt
from webench.scoring.checks.calibrate_judging import judge_all
from webench.scoring.checks.calibrate_plan import Calibration, answers_path, choice_path, plan_path, planned_calibration
from webench.scoring.checks.calibrate_report import calibration_report, check_choice, choice_of, first_error_of, render
from webench.scoring.checks.common import check_dir, write_report
from webench.scoring.checks.models import estimated_cost, require_model_key
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.repeat import Keep, Repeat, fix_sample, judge_noise_by_tool, planned_sample
from webench.scoring.run import DEFAULT_WORKERS, ScoreSummary, score_run
from webench.scoring.store import JudgePass, first_pass
from webench.secrets import redactor
from webench.spend import SpendMeter
from webench.store import JUDGE_OWNER, FileLock, RunFolder, atomic_write, folder_name, read_jsonl, read_manifest
from webench.vendors.keys import secret_values

Cap = float | None


class PairwiseRequest(Record):
    run: Path
    model: str = pairwise.DEFAULT_MODEL
    seed: int = 0
    both_orders: bool = False
    scorer_version: str | None = None  # whose first-pass scores the picks are set against; the only one if unset
    max_usd: Cap = Field(default=None, gt=0, allow_inf_nan=False)
    workers: int = DEFAULT_WORKERS


class ClosedBookRequest(Record):
    suite: str
    model: str = closed_book.DEFAULT_MODEL
    split: Split = "test"
    limit: int = Field(default=0, ge=0)
    name: str | None = None
    evidence: EvidencePolicy = DEFAULT_POLICY
    max_usd: Cap = Field(default=None, gt=0, allow_inf_nan=False)  # the model's answers and their judging together
    workers: int = DEFAULT_WORKERS


class PlantedErrorsRequest(Record):
    run: Path
    size: int = Field(default=planted_errors.DEFAULT_SIZE, gt=0)
    seed: int = 0
    kinds: tuple[planted_errors.Kind, ...] = planted_errors.DEFAULT_KINDS
    evidence: EvidencePolicy = DEFAULT_POLICY
    max_usd: Cap = Field(default=None, gt=0, allow_inf_nan=False)
    workers: int = DEFAULT_WORKERS


class CalibrateRequest(Record):
    config: Path
    max_usd: Cap = Field(default=None, gt=0, allow_inf_nan=False)
    workers: int = DEFAULT_WORKERS


CheckRequest = PairwiseRequest | ClosedBookRequest | PlantedErrorsRequest | CalibrateRequest


def judge_check(root: Path, request: CheckRequest, env: Env, runtime: Runtime | None = None) -> CheckOutcome:
    """Run one check: what is missing is asked or judged (the same command resumes), then its report is written."""
    runtime = runtime or Runtime()
    if isinstance(request, PairwiseRequest):
        return _pairwise(request, env, runtime)
    if isinstance(request, PlantedErrorsRequest):
        return _planted_errors(request, env, runtime)
    if isinstance(request, CalibrateRequest):
        return _calibrate(root, request, env, runtime)
    return _closed_book(root, request, env, runtime)


def plan_judge_check(root: Path, request: CheckRequest, env: Env, runtime: Runtime | None = None) -> CheckPlan:
    """The check's dry run: the model calls and judge calls it would make and their estimated cost. No call, and
    nothing written."""
    runtime = runtime or Runtime()
    if isinstance(request, PairwiseRequest):
        return _plan_pairwise(request)
    if isinstance(request, PlantedErrorsRequest):
        return _plan_planted_errors(request, env, runtime)
    if isinstance(request, CalibrateRequest):
        return _plan_calibrate(root, request, env, runtime)
    return _plan_closed_book(root, request, env, runtime)


# --- shared -----------------------------------------------------------------------------------------------------------


def _vendor_of(folder: RunFolder) -> Callable[[str], str]:
    configs = read_manifest(folder).vendor_configs
    return lambda config_hash: configs[config_hash].vendor


def _finals_by_id(folder: RunFolder) -> dict[str, Response]:
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    return {response.response_id: response for response in finals.values()}


def _counted(folder: RunFolder, judge_pass: JudgePass, version: str) -> dict[str, Verdict]:
    """The pass's counted verdicts on ``folder``'s final responses; none when it has no verdict file."""
    if not judge_pass.verdict_file.exists():
        return {}
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    return rules.counted_verdicts(read_jsonl(judge_pass.verdict_file, Verdict), finals, version)


def _judge(judge_pass: JudgePass, clock: Clock, score: Callable[[], ScoreSummary]) -> str | None:
    """``score`` under the pass's judge lock (a second judge is refused); why it stopped, else None."""
    judge_pass.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(judge_pass.verdict_file, owner=JUDGE_OWNER, clock=clock):
            return score().stopped
    except ScoringStopped as error:
        return error.reason


def _tools(folder: RunFolder) -> dict[str, Vertical]:
    return {config_hash: entry.tool for config_hash, entry in read_manifest(folder).vendor_configs.items()}


def _sum(costs: Sequence[float | None]) -> float | None:
    return None if any(cost is None for cost in costs) else sum(cost for cost in costs if cost is not None)


def _first_costs(folder: RunFolder, version: str, ids: Sequence[str]) -> float | None:
    """The first-pass judge cost of each answer, summed: a judging of the same answer costs about the same."""
    first = _counted(folder, first_pass(folder, version), version)
    return _sum([first[i].cost_usd if i in first else None for i in ids])


FIRST_VERDICT_COST = "each answer's first verdict"


# --- pairwise ---------------------------------------------------------------------------------------------------------


def _pairs(request: PairwiseRequest) -> tuple[RunFolder, str, list[pairwise.TierPair]]:
    folder = RunFolder(request.run)
    manifest = read_manifest(folder)
    version = request.scorer_version or folder.only_scorer_version()
    if version is None:
        raise NothingToCheck(f"{folder.root / 'verdicts'} is empty: run `webench judge` first")
    pairs = pairwise.find_pairs(folder, version)
    if not pairs:
        raise NothingToCheck(f"{folder.root} has no prompt whose low and high answers were both scored by {version}")
    pairwise.check_comparer(request.model, pairs, manifest.answer_writer)
    return folder, version, pairs


def _pairwise(request: PairwiseRequest, env: Env, runtime: Runtime) -> CheckOutcome:
    folder, version, pairs = _pairs(request)
    require_model_key(request.model, env)
    plan = (request.model, request.seed, request.both_orders)
    meter = SpendMeter(request.max_usd)
    stopped = None
    path = pairwise.asks_path(folder, request.model)
    redact = redactor(secret_values(env))
    if pairwise.planned_asks(folder, pairs, *plan):
        path.parent.mkdir(parents=True, exist_ok=True)
        # What is left is read again under the lock: a command that takes it right after another finished must not
        # pay again for the asks that one made.
        with FileLock(path, owner=JUDGE_OWNER, clock=runtime.clock):
            todo = pairwise.planned_asks(folder, pairs, *plan)
            stopped = pairwise.ask_all(
                folder, todo, runtime.models(env), request.model, workers=request.workers, meter=meter, redact=redact
            )
    asks = pairwise.model_asks(folder, request.model)
    noise = judge_noise_by_tool(folder, version)
    report = pairwise.pairwise_report(
        pairs, asks, noise, model=request.model, seed=request.seed, both_orders=request.both_orders
    )
    json_path, md_path = write_report(folder, pairwise.CHECK, report, pairwise.render(report, version))
    left = {pairwise.ask_key(pair, order) for pair, order in pairwise.planned_asks(folder, pairs, *plan)}
    total = len(pairs) * (2 if request.both_orders else 1)
    errors = (ask.error for ask in reversed(asks) if ask.error and ask.key in left)
    return CheckOutcome(
        check=pairwise.CHECK,
        run_dir=folder.root,
        report_json=json_path,
        report_md=md_path,
        done=total - len(left),
        not_done=len(left),
        stopped=stopped,
        first_error=next(errors, None),
        cost_usd=meter.spent_usd,
    )


def _plan_pairwise(request: PairwiseRequest) -> CheckPlan:
    folder, _, pairs = _pairs(request)
    todo = pairwise.planned_asks(folder, pairs, request.model, request.seed, request.both_orders)
    costs = [estimated_cost(request.model, len(pairwise.ask_prompt(p, o)), pairwise.MAX_TOKENS) for p, o in todo]
    return CheckPlan(
        check=pairwise.CHECK,
        run_dir=folder.root,
        model_calls=len(todo),
        model_cost_usd=_sum(costs),
        model_cost_source=f"{request.model} list prices, every output token used",
        judge_calls=0,
    )


# --- planted errors ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class _PlantedSample:
    """Where a planted-errors sample is fixed, and which answers it may take (``planted_errors.good_answers``)."""

    folder: RunFolder
    version: str
    vendor_of: Callable[[str], str]
    path: Path

    @property
    def keep(self) -> Keep:
        return planted_errors.good_answers(self.vendor_of)

    def ids(self, request: PlantedErrorsRequest) -> list[str]:
        repeat = Repeat(size=request.size, seed=request.seed)
        return planned_sample(self.folder, self.version, repeat, path=self.path, keep=self.keep)

    def copies(self, request: PlantedErrorsRequest, ids: Sequence[str]) -> planted_errors.Copies:
        return planted_errors.copies_of(self.folder, ids, request.kinds, request.seed)


def _planted_sample(request: PlantedErrorsRequest, env: Env, runtime: Runtime) -> _PlantedSample:
    folder = RunFolder(request.run)
    version = runtime.scorer(env, request.evidence).scorer_version
    stem = first_pass(folder, version).verdict_file.stem
    path = check_dir(folder, planted_errors.CHECK) / f"sample-{stem}.json"
    return _PlantedSample(folder=folder, version=version, vendor_of=_vendor_of(folder), path=path)


def _write_lines(path: Path, records: Sequence[BaseModel]) -> None:
    atomic_write(path, b"".join(r.model_dump_json(by_alias=True).encode("utf-8") + b"\n" for r in records))


def _planted_errors(request: PlantedErrorsRequest, env: Env, runtime: Runtime) -> CheckOutcome:
    sample = _planted_sample(request, env, runtime)
    folder, version = sample.folder, sample.version
    copies = planted_errors.planted_folder(folder)
    # Every scorer version reads the same copy files. Hold their lock through sampling, judging and reporting.
    with FileLock(copies.responses, owner=JUDGE_OWNER, clock=runtime.clock):
        repeat = Repeat(size=request.size, seed=request.seed)
        ids = fix_sample(folder, version, repeat, runtime.clock, path=sample.path, keep=sample.keep)
        if not ids:
            raise NothingToCheck(f"{folder.root} has no answer scored {planted_errors.GOOD} or more to plant errors in")
        scorer = runtime.scorer(env, request.evidence)
        judge_pass = first_pass(copies, version)
        made = sample.copies(request, ids)

        def score() -> ScoreSummary:
            atomic_write(copies.manifest, folder.manifest.read_bytes())
            _write_lines(copies.prompts, made.prompts)
            _write_lines(copies.responses, made.responses)
            _write_lines(copies.root / "planted.jsonl", made.index)
            return score_run(
                copies, scorer, vendor_of=sample.vendor_of, workers=request.workers, max_usd=request.max_usd
            )

        stopped = _judge(judge_pass, runtime.clock, score)
        first = _counted(folder, first_pass(folder, version), version)
        planted = _counted(copies, judge_pass, version)
        rows = planted_errors.planted_scores(made, first, planted, _tools(folder))
        noise = judge_noise_by_tool(folder, version)
        report = planted_errors.planted_report(rows, noise, seed=request.seed, skipped=made.skipped)
        json_path, md_path = write_report(folder, planted_errors.CHECK, report, planted_errors.render(report, version))
        done = len({copy.response_id for copy in made.index} & set(planted))
        return CheckOutcome(
            check=planted_errors.CHECK,
            run_dir=folder.root,
            report_json=json_path,
            report_md=md_path,
            done=done,
            not_done=len(made.index) - done,
            stopped=stopped,
        )


def _plan_planted_errors(request: PlantedErrorsRequest, env: Env, runtime: Runtime) -> CheckPlan:
    sample = _planted_sample(request, env, runtime)
    copies = planted_errors.planted_folder(sample.folder)
    verdicts = read_jsonl(first_pass(copies, sample.version).verdict_file, Verdict)
    made = sample.copies(request, sample.ids(request))
    scored = rules.counted_verdicts(verdicts, rules.final_responses(made.responses), sample.version)
    todo = [copy for copy in made.index if copy.response_id not in scored]
    return CheckPlan(
        check=planted_errors.CHECK,
        run_dir=sample.folder.root,
        judge_calls=len(todo),
        judge_cost_usd=_first_costs(sample.folder, sample.version, [copy.original_id for copy in todo]),
        judge_cost_source=FIRST_VERDICT_COST,
    )


# --- calibrate --------------------------------------------------------------------------------------------------------


def _planned_calibration(root: Path, request: CalibrateRequest, env: Env, runtime: Runtime) -> Calibration:
    calibration = planned_calibration(
        request.config, root, runs_dir(root), lambda name: runtime.judges(env, DEFAULT_POLICY, name), runtime.clock
    )
    check_choice(calibration)
    return calibration


def _calibrate(root: Path, request: CalibrateRequest, env: Env, runtime: Runtime) -> CheckOutcome:
    folder = _planned_calibration(root, request, env, runtime).folder
    with FileLock(folder.responses, owner=JUDGE_OWNER, clock=runtime.clock):
        # Planned again under the lock: another command may have started this calibration since.
        calibration = _planned_calibration(root, request, env, runtime)
        _write_lines(folder.prompts, [as_prompt(answer) for answer in calibration.answers])
        _write_lines(folder.responses, calibration.responses)
        if calibration.config.planted is not None:
            _write_lines(answers_path(folder), calibration.answers)
        atomic_write(plan_path(folder), (calibration.plan.model_dump_json(indent=2) + "\n").encode("utf-8"))
        stopped = judge_all(calibration, workers=request.workers, max_usd=request.max_usd)
        if not any(calibration.to_judge().values()):
            stopped = None  # it stopped on its last answers: running it again would judge nothing
        standings = calibration.standings()
        report = calibration_report(calibration, standings, stopped)
        if report.decided and not calibration.decided:  # before the report, so no result is seen while it could change
            choice = choice_of(calibration, report)
            atomic_write(choice_path(folder), (choice.model_dump_json(indent=2) + "\n").encode("utf-8"))
        json_path, md_path = write_report(folder, calibrate.CHECK, report, render(calibration, report))
    first_error = None if stopped else first_error_of(calibration, standings)
    return CheckOutcome(
        check=calibrate.CHECK,
        run_dir=folder.root,
        report_json=json_path,
        report_md=md_path,
        done=len(calibration.answers) * len(report.missing) - sum(report.missing.values()),
        not_done=sum(len(ids) for ids in calibration.to_judge().values()),
        stopped=stopped,
        first_error=redactor(secret_values(env))(first_error) if first_error else None,
        result=report.reason,
    )


def _plan_calibrate(root: Path, request: CalibrateRequest, env: Env, runtime: Runtime) -> CheckPlan:
    calibration = _planned_calibration(root, request, env, runtime)
    calls = sum(len(ids) for ids in calibration.to_judge().values())
    usd = calibration.config.usd_per_answer
    return CheckPlan(
        check=calibrate.CHECK,
        run_dir=calibration.folder.root,
        judge_calls=calls,
        judge_cost_usd=None if usd is None else calls * usd,
        judge_cost_source="usd_per_answer in the config",
    )


# --- closed-book ------------------------------------------------------------------------------------------------------


def _closed_book_setup(
    root: Path, request: ClosedBookRequest, runtime: Runtime
) -> tuple[RunFolder, list[Prompt], RunManifest]:
    data = data_sets_dir(root)
    suite = datasets.load_suite(request.suite, data)
    prompts = [
        prompt
        for prompt in datasets.load_prompts(suite, split=request.split, data_sets=data)
        if prompt.vertical in ("search", "research")
    ]
    prompts = prompts[: request.limit] if request.limit else prompts
    manifest = closed_book.manifest(
        suite.name, suite.path, suite.files, suite.ids_file, request.model, request.split, runtime.clock.now()
    )
    name = folder_name(f"{closed_book.CHECK}-{suite.name}", manifest.run_hash, request.name)
    # A suite file's ``name`` and ``--name`` are text from outside: the folder is one new name under runs/, never a
    # path that climbs out of it.
    if Path(name).name != name or name in (".", ".."):
        raise InvalidRunName(
            f"suite name {suite.name!r} and --name {request.name!r} must make one folder name, with no / or \\ in it"
        )
    return RunFolder(runs_dir(root) / name), prompts, manifest


def _answered(folder: RunFolder) -> set[str]:
    if not folder.responses.exists():
        return set()
    return {
        r.prompt_id for r in rules.final_responses(read_jsonl(folder.responses, Response)).values() if r.status == "ok"
    }


def _closed_book(root: Path, request: ClosedBookRequest, env: Env, runtime: Runtime) -> CheckOutcome:
    folder, prompts, manifest = _closed_book_setup(root, request, runtime)
    if not prompts:
        raise NothingToCheck(f"suite {request.suite} has no search or research prompt in split {request.split}")
    require_model_key(request.model, env)
    scorer = runtime.scorer(env, request.evidence)
    folder.root.mkdir(parents=True, exist_ok=True)
    meter = SpendMeter(request.max_usd)
    stopped = None
    wanted_ids = {prompt.id for prompt in prompts}
    with FileLock(folder.responses, owner=JUDGE_OWNER, clock=runtime.clock):
        if not folder.manifest.exists():
            atomic_write(folder.manifest, manifest.model_dump_json(indent=2).encode("utf-8") + b"\n")
        known = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
        known.update((prompt.id, prompt) for prompt in prompts)
        _write_lines(folder.prompts, list(known.values()))
        answered = _answered(folder)
        if wanted_ids - answered:
            stopped = closed_book.answer_all(
                folder,
                [prompt for prompt in prompts if prompt.id not in answered],
                runtime.models(env),
                request.model,
                clock=runtime.clock,
                workers=request.workers,
                meter=meter,
                redact=redactor(secret_values(env)),
            )
    left = None if request.max_usd is None else request.max_usd - meter.spent_usd
    judge_pass = first_pass(folder, scorer.scorer_version)
    if stopped is None and left is not None and left <= 0:
        stopped = meter.reached()
    if stopped is None:
        wanted = frozenset(_keys(folder, prompts))
        stopped = _judge(
            judge_pass,
            runtime.clock,
            lambda: score_run(
                folder,
                scorer,
                vendor_of=lambda config_hash: closed_book.VENDOR,
                only=wanted,
                workers=request.workers,
                max_usd=left,
            ),
        )
    by_id = _finals_by_id(folder)
    counted = _counted(folder, judge_pass, scorer.scorer_version)
    qualities = {
        by_id[i].prompt_id: quality
        for i, verdict in counted.items()
        if by_id[i].prompt_id in wanted_ids and (quality := rules.response_quality(verdict)) is not None
    }
    outcome = CheckOutcome(
        check=closed_book.CHECK,
        run_dir=folder.root,
        done=len(qualities),
        not_done=len(prompts) - len(qualities),
        stopped=stopped,
        first_error=next((r.error for r in by_id.values() if r.prompt_id in wanted_ids and r.error), None),
        cost_usd=meter.spent_usd,
    )
    if not qualities:
        return outcome
    report = closed_book.closed_book_report(prompts, qualities, model=request.model)
    json_path, md_path = write_report(
        folder, closed_book.CHECK, report, closed_book.render(report, scorer.scorer_version)
    )
    return outcome.model_copy(update={"report_json": json_path, "report_md": md_path})


def _keys(folder: RunFolder, prompts: Sequence[Prompt]) -> list[rules.Key]:
    """The (prompt, config) keys of this request's prompts: a folder resumed with another --limit judges only these."""
    configs = read_manifest(folder).vendor_configs
    tool_hash = {entry.tool: config_hash for config_hash, entry in configs.items()}
    return [(prompt.id, tool_hash[prompt.vertical]) for prompt in prompts if prompt.vertical in tool_hash]


def _plan_closed_book(root: Path, request: ClosedBookRequest, env: Env, runtime: Runtime) -> CheckPlan:
    folder, prompts, _ = _closed_book_setup(root, request, runtime)
    version = runtime.scorer(env, request.evidence).scorer_version
    answered = _answered(folder)
    todo = [prompt for prompt in prompts if prompt.id not in answered]
    costs = [
        estimated_cost(request.model, len(closed_book.PROMPT) + len(prompt.text), closed_book.MAX_TOKENS)
        for prompt in todo
    ]
    scored = set()
    if folder.responses.exists():
        by_id = _finals_by_id(folder)
        scored = {by_id[i].prompt_id for i in _counted(folder, first_pass(folder, version), version)}
    return CheckPlan(
        check=closed_book.CHECK,
        run_dir=folder.root,
        model_calls=len(todo),
        model_cost_usd=_sum(costs),
        model_cost_source=f"{request.model} list prices, every output token used",
        judge_calls=len([prompt for prompt in prompts if prompt.id not in scored]),
        judge_cost_usd=None,
        judge_cost_source="unknown until the first answers are judged",
    )
