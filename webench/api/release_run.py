"""``webench release run``: build a router candidate, score it, run the validate pilot and gate it, in one folder.

Every input is checked before the folder is touched, then the folder is locked for the whole run. ``release_run.json``
holds the training date, the baseline and the inputs' sha256s, so the same command on a later day continues the same
candidate. ``release_result.json`` and then ``run_report.json`` are written last, and the last run's are removed before
the pilot asks, so a run that fails leaves neither. The folder is uploaded to ``results`` once, at the end: with an
index when there is a result, without one after an error. A refused run leaves the last result and its upload.

A recorded result counts only for the candidate it names and the released tables that was compared with: when an
interrupted run or a dry run has built another candidate since, or WebRouter takes its tables from a newer release
today, today's build is piloted, unless a later stage in the folder is about the one before (StageMismatch).
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from webench.api.layout import VENDOR_CONFIGS_FILE
from webench.api.models import Env
from webench.api.release_benchmark import finished_boards
from webench.api.release_build import (
    TARGET_FILES,
    CandidateSpec,
    build_and_score,
    id_on_disk,
    is_complete,
    is_unchanged,
)
from webench.api.release_models import (
    FINISHED,
    ReleaseResult,
    ReleaseRunOutcome,
    ReleaseRunPlan,
    ReleaseRunRequest,
    ReleaseVerdict,
)
from webench.api.release_record import RECORD_FILE, ReleaseInputs, ReleaseRecord, ReleaseTarget, accepted_record
from webench.api.router_build import web_router_version
from webench.api.run_report import (
    CANDIDATE_FOLDER,
    REPORT_FILE,
    RESULT_FILE,
    VALIDATION_FOLDER,
    build_run_report,
    keep_benchmark,
    stage_outcomes,
    write_run_report,
)
from webench.api.validation import validation_runtime
from webench.config import read_vendor_configs_bytes
from webench.errors import (
    BoardsAndBenchmark,
    CheckedModelsChanged,
    CorruptRecord,
    GateThresholdsChanged,
    OldRunFolder,
    ReleaseTargetMissing,
    SpendCapMissing,
    StageMismatch,
    StagesOutOfOrder,
    UnknownSchemaVersion,
)
from webench.hashing import sha256_hex
from webench.ports import Clock
from webench.release import RELEASE_FILE, parse_release, read_release_bytes
from webench.router.measures import read_board
from webench.router.stage2 import fit_library_versions
from webench.storage import fetch_dataset
from webench.storage.objects import ObjectStore
from webench.storage.results import check_results_destination, uploaded_on_error
from webench.store import FileLock, atomic_write, read_json_record
from webench.validation.candidate_build import BuildPorts, check_baseline_reads, id_in_release
from webench.validation.commands import (
    GATE_FILE,
    ValidatePlan,
    ValidationRuntime,
    check_keys,
    plan_validation,
    ready_scorer,
    upload_finished,
    validate,
)
from webench.validation.config import webrouter_models
from webench.validation.gate import GateResult
from webench.validation.setup import BASELINES, StageInputs, ValidateRequest, check_destinations, stage_inputs
from webench.validation.stages import ORDER, PILOT, stage_folder

__all__ = ["ReleaseRunOutcome", "ReleaseRunPlan", "ReleaseRunRequest", "plan_release_run", "release_run"]

RELEASE_OWNER = "webench release run"


@dataclass(frozen=True)
class _Checked:
    """A request whose inputs were read and checked. ``pilot`` names the baseline, whichever way it was chosen."""

    out: Path
    results: str | None
    inputs: ReleaseInputs
    candidate: CandidateSpec
    stage: StageInputs
    pilot: ValidateRequest
    benchmark: Path | None

    @property
    def result_file(self) -> Path:
        return self.out / RESULT_FILE


def _check_release(data: bytes, path: Path, targets: tuple[ReleaseTarget, ...]) -> None:
    """ReleaseTargetMissing when the release file lacks a table a step reads."""
    release = parse_release(data, path)
    for table in (*targets, "router_eval"):
        if getattr(release, table) is None:
            raise ReleaseTargetMissing(str(path), table)


def _checked(root: Path, request: ReleaseRunRequest, ports: BuildPorts) -> _Checked:
    """Read every input, refusing one that can't be used or that the folder's record doesn't match."""
    if request.benchmark is not None:
        if request.boards:
            raise BoardsAndBenchmark("give --boards or --benchmark: the provider table is built from one of them")
        request = request.model_copy(update={"boards": finished_boards(root / request.benchmark)})
    out, release = root / request.out, root / (request.release or RELEASE_FILE)
    candidate = out / CANDIDATE_FOLDER
    if request.results is not None:
        check_results_destination(out, request.results)
    pilot = ValidateRequest(
        stage="pilot",
        suite=request.suite,
        candidate=str(candidate),
        baseline=request.baseline,
        models=request.models,
        out=out / VALIDATION_FOLDER,
        release=release,
        max_usd=request.max_usd,
        cache=request.cache,
    )
    release_data = read_release_bytes(release)
    stage = stage_inputs(root, pilot, ports, release_data=release_data)
    _check_release(release_data, release, request.targets)
    libraries = {"webrouter": web_router_version(), **(fit_library_versions() if request.depth else {})}
    dataset = fetch_dataset(
        request.datasets,
        cache=request.cache / "datasets",
        manifest_sha256=request.datasets_manifest_sha256,
        store=ports.store,
    )
    suite_files = [*stage.suite.files, *([stage.suite.ids_file] if stage.suite.ids_file else [])]
    inputs = ReleaseInputs(
        targets=request.targets,
        models=tuple(model.name for model in webrouter_models(stage.settings)),
        datasets_manifest=dataset.manifest_sha256,
        release_file=sha256_hex(release_data),
        suite=tuple(file.sha256 for file in suite_files),
        agent_configs=stage.settings_sha256,
        boards=tuple(read_board(uri, ports.store).sha256 for uri in request.boards),
        vendor_configs=sha256_hex(read_vendor_configs_bytes(root / VENDOR_CONFIGS_FILE)) if request.boards else None,
        libraries=libraries,
    )
    recorded = accepted_record(out, inputs, request.baseline)
    version = recorded.baseline if recorded else request.baseline or ports.baseline.latest()
    baseline = ports.baseline.fetch(version, request.cache / BASELINES)
    check_baseline_reads(baseline, [TARGET_FILES[target] for target in request.targets])
    return _Checked(
        out=out,
        results=request.results,
        inputs=inputs,
        candidate=CandidateSpec(
            folder=candidate,
            release=release,
            dataset=dataset,
            boards=request.boards,
            baseline=baseline,
            cache=request.cache,
        ),
        stage=stage,
        pilot=pilot.model_copy(update={"baseline": version}),
        benchmark=None if request.benchmark is None else root / request.benchmark,
    )


def _started(run: _Checked, clock: Clock) -> ReleaseRecord:
    """The folder's record, written now for a new run. Read again here: another run may have held the folder since it
    was checked."""
    baseline = run.candidate.baseline.version
    if (recorded := accepted_record(run.out, run.inputs, baseline)) is not None:
        return recorded
    record = ReleaseRecord(trained_at=clock.now().date(), baseline=baseline, inputs=run.inputs)
    atomic_write(run.out / RECORD_FILE, (record.model_dump_json(indent=2) + "\n").encode())
    return record


def _free_steps(root: Path, run: _Checked, record: ReleaseRecord, runtime: ValidationRuntime) -> ValidatePlan | None:
    """Build and score the candidate; what its pilot would ask, or None when it is unchanged, so there is none.
    StageMismatch when a later stage in the folder ran on another one, or over other released tables than today's."""
    _check_later_tables(run)
    build_and_score(root, run.candidate, record, runtime.builds.store)
    check_later_stages(run.out, record.baseline)
    if is_unchanged(run.candidate.folder, run.candidate.baseline):
        return None
    return plan_validation(root, run.pilot, runtime, run.stage)


def _piloted(root: Path, run: _Checked, plan: ValidatePlan, env: Env, runtime: ValidationRuntime) -> ReleaseResult:
    outcome = validate(root, run.pilot, env, runtime, run.stage)
    # First, since the same command again can finish such a run, whatever its gate said of the answers it has.
    if outcome.can_change:
        verdict: ReleaseVerdict = "incomplete"
    else:
        verdict = "passed" if outcome.gate.passed else "gate_failed"
    return ReleaseResult(
        result=verdict,
        failures=outcome.gate.failures,
        notes=outcome.gate.notes,
        stopped=outcome.stopped,
        failed=outcome.failed,
        lost=outcome.lost,
        not_asked=outcome.not_asked,
        baseline=plan.baseline,
        candidate_release=plan.candidate_release,
        tables_release=run.candidate.baseline.tables_release,
        replaced=plan.replaced,
        kept=plan.kept,
        spent_usd=outcome.spend.total_usd,
        budget_bound_usd=plan.budget_bound_usd,
        stages=["pilot"],
    )


def check_later_stages(out: Path, baseline: str) -> None:
    """StageMismatch when half or full ran in ``out`` on another candidate than the one there now, built over
    ``baseline``: neither a pilot of that one nor a verdict over the stages can cover both."""
    on_disk = id_on_disk(out / CANDIDATE_FOLDER, baseline)
    for outcome in stage_outcomes(out, ORDER[1:]):
        if id_in_release(outcome.candidate_release) != on_disk:
            raise StageMismatch(
                f"{outcome.stage} ran on {outcome.candidate_release} against {outcome.baseline}, and "
                f"{out / CANDIDATE_FOLDER} holds another candidate: start a new --out for it, or put back the one "
                f"{outcome.stage} ran on"
            )


def _check_later_tables(run: _Checked) -> None:
    """StageMismatch when half or full ran over another release of the tables than the baseline takes today: a pilot
    of today's build can't share a verdict with it."""
    baseline = run.candidate.baseline
    for outcome in stage_outcomes(run.out, ORDER[1:]):
        if not outcome.candidate_release.startswith(f"{baseline.release}+"):
            raise StageMismatch(
                f"{outcome.stage} ran on {outcome.candidate_release} against {outcome.baseline}, and webrouter "
                f"{baseline.version} now has the tables of release {baseline.release}: start a new --out for them"
            )


def combined_result(out: Path, pilot: ReleaseResult) -> ReleaseResult:
    """The verdict over every stage that finished in ``out``, in order, from the pilot's result: ``passed`` only when
    every stage through full passed, else the first stage that can still change (``incomplete``) or failed
    (``gate_failed``) decides, and a stage not run yet leaves it ``incomplete``. StageMismatch for a stage run on
    another candidate or baseline than the pilot's."""
    if pilot.result != "unchanged" and not pilot.stages:
        raise OldRunFolder(f"{out / RESULT_FILE}: a run from before validation stages; start a new --out")
    outcomes = stage_outcomes(out)
    ran = [outcome.stage for outcome in outcomes]
    if not ran or ran != list(ORDER[: len(ran)]):
        skipped = next(stage for stage, done in zip(ORDER, [*ran, None], strict=False) if stage != done)
        raise StagesOutOfOrder(
            f"{out / VALIDATION_FOLDER}: stages {', '.join(ran) or 'none'} ran; run webench validate {skipped} first"
        )
    for outcome in outcomes:
        if (outcome.baseline, outcome.candidate_release) != (pilot.baseline, pilot.candidate_release):
            raise StageMismatch(
                f"{outcome.stage} ran on {outcome.candidate_release} against {outcome.baseline}, the pilot on "
                f"{pilot.candidate_release} against {pilot.baseline}"
            )
    gates = {
        stage: read_json_record(stage_folder(out / VALIDATION_FOLDER, stage) / GATE_FILE, GateResult) for stage in ran
    }
    deciding = next((outcome for outcome in outcomes if outcome.can_change or not outcome.passed), None)
    missing = ORDER[len(ran) :]
    if deciding is not None:
        gate = gates[deciding.stage]
        verdict: ReleaseVerdict = "incomplete" if deciding.can_change else "gate_failed"
        failures = gate.failures if gate is not None else [f"{deciding.stage}: its gate failed"]
        stopped = deciding.stopped
    elif missing:
        verdict, failures = "incomplete", []
        stopped = f"{', '.join(missing)} not run yet: a release needs every stage through full"
    else:
        verdict, failures, stopped = "passed", [], None
    counted = deciding or outcomes[-1]
    return ReleaseResult(
        result=verdict,
        failures=failures,
        notes=[
            f"{stage}: {note}" if len(ran) > 1 else note
            for stage, gated in gates.items()
            if gated is not None
            for note in gated.notes
        ],
        stopped=stopped,
        failed=counted.failed,
        lost=counted.lost,
        not_asked=counted.not_asked,
        baseline=pilot.baseline,
        candidate_release=pilot.candidate_release,
        tables_release=pilot.tables_release,
        replaced=pilot.replaced,
        kept=pilot.kept,
        spent_usd=round(sum(outcome.spend.total_usd for outcome in outcomes), 6),
        budget_bound_usd=round(sum(outcome.estimate_usd for outcome in outcomes), 6),
        stages=ran,
    )


def _last_result(run: _Checked) -> ReleaseResult | None:
    """The recorded result; None too for a file that can't be read."""
    try:
        return read_json_record(run.result_file, ReleaseResult)
    except (CorruptRecord, UnknownSchemaVersion, OSError):
        return None


def _own_result(run: _Checked, *, complete: bool) -> ReleaseResult | None:
    """The recorded result, unless it is known to be about another build than today's: over an older release of the
    tables or, when the candidate on disk is ``complete``, about another one. A result recorded without its tables
    release counts whichever it is today."""
    last, baseline = _last_result(run), run.candidate.baseline
    if last is None or last.tables_release not in (None, baseline.tables_release):
        return None
    if complete and last.candidate_id != id_on_disk(run.candidate.folder, baseline.version):
        return None
    return last


def _remove_result(run: _Checked) -> None:
    run.result_file.unlink(missing_ok=True)
    (run.out / REPORT_FILE).unlink(missing_ok=True)


@contextmanager
def _no_result_on_error(run: _Checked, store: ObjectStore | None) -> Iterator[None]:
    """When the block raises, remove the last result and upload what there is, without an index. A run refused for the
    thresholds or models its candidate is held to, or for another candidate's later stage, asked nothing, so it leaves
    the last result and its upload."""
    try:
        yield
    except (GateThresholdsChanged, CheckedModelsChanged, StageMismatch):
        raise
    except Exception:
        with uploaded_on_error(
            lambda: upload_run(run.out, run.results, store, complete=False), f"{run.out} to {run.results}"
        ):
            _remove_result(run)
            raise


def _new_result(
    root: Path, run: _Checked, record: ReleaseRecord, last: ReleaseResult | None, env: Env, runtime: ValidationRuntime
) -> ReleaseResult:
    """Run every step not yet done and write the result; after an error, upload what there is. A validation folder that
    can't be continued, or a missing key when ``last`` shows there will be a pilot, is refused first. The keys the
    pilot needs are checked again once the candidate is built, before the recorded result is removed, whichever
    candidate that is about: a refusal keeps it and its upload, as one in ``_no_result_on_error`` does."""
    check_destinations(run.stage, run.pilot)
    if last is not None and last.result != "unchanged":
        asks = last.failed or last.lost or last.not_asked
        ready_scorer(run.pilot, env, runtime, run.inputs.models if asks else ())
    with _no_result_on_error(run, runtime.builds.store):
        plan = _free_steps(root, run, record, runtime)
    if plan is not None and _last_result(run) is not None:
        check_keys(root, run.pilot, env, runtime, run.stage)
    with _no_result_on_error(run, runtime.builds.store):
        _remove_result(run)
        if plan is None:
            result = ReleaseResult(
                result="unchanged",
                baseline=record.baseline,
                unchanged_candidate=id_on_disk(run.candidate.folder, record.baseline),
                tables_release=run.candidate.baseline.tables_release,
            )
        else:
            result = _piloted(root, run, plan, env, runtime)
            if result.result == "passed" and _later_stages(run.out):
                # A pilot run again under later stages: the verdict covers them too, as release report's does.
                result = combined_result(run.out, result)
        return write_result(run.out, result)


def write_result(out: Path, result: ReleaseResult) -> ReleaseResult:
    """Write ``result`` as ``release_result.json``, with its ``run_report.json``."""
    report = build_run_report(out, result)  # first: a file it can't point to leaves no result either
    atomic_write(out / RESULT_FILE, (result.model_dump_json(indent=2) + "\n").encode())
    write_run_report(out, report)
    return result


def _later_stages(out: Path) -> bool:
    return any(outcome.stage != PILOT for outcome in stage_outcomes(out))


def _report_again(run: _Checked, result: ReleaseResult) -> None:
    """Write a finished result's report again: a run stopped between the two files has none. One that can't be built
    leaves none, so no report points to a file that is gone."""
    try:
        report = build_run_report(run.out, result)
    except BaseException:
        (run.out / REPORT_FILE).unlink(missing_ok=True)
        raise
    write_run_report(run.out, report)


def upload_run(out: Path, results: str | None, store: ObjectStore | None, *, complete: bool) -> None:
    """Upload the run folder ``out`` to ``results``, when given."""
    upload_finished(out, results, store, complete=complete, outdated=(RESULT_FILE, REPORT_FILE))


def release_run(
    root: Path, request: ReleaseRunRequest, env: Env, runtime: ValidationRuntime | None = None
) -> ReleaseRunOutcome:
    """Run every step not yet done in ``request.out``, write ``release_result.json``, and upload the folder to
    ``request.results``. A refused run uploads nothing."""
    runtime = runtime or validation_runtime()
    run = _checked(root, request, runtime.builds)
    if (old := _last_result(run)) is not None and old.result != "unchanged" and not old.stages:
        raise OldRunFolder(f"{run.result_file}: a run from before validation stages; start a new --out")
    with FileLock(run.out / RECORD_FILE, owner=RELEASE_OWNER, clock=runtime.clock):
        record = _started(run, runtime.clock)
        if run.benchmark is not None:
            keep_benchmark(run.benchmark, run.out)
        if complete := is_complete(run.candidate, record):
            check_later_stages(run.out, record.baseline)
        last = _own_result(run, complete=complete)
        current = last if complete else None
        if current is not None and current.result != "unchanged" and _later_stages(run.out):
            # The pilot passed before later stages ran; asking it again would charge it what they asked.
            result = write_result(run.out, combined_result(run.out, current))
        # Running again can't improve a finished result.
        elif current is not None and current.result in FINISHED:
            result = current
            _report_again(run, result)
        else:
            result = _new_result(root, run, record, last, env, runtime)
        upload_run(run.out, run.results, runtime.builds.store, complete=True)
        return ReleaseRunOutcome(out=run.out, result=result)


def plan_release_run(
    root: Path, request: ReleaseRunRequest, runtime: ValidationRuntime | None = None
) -> ReleaseRunPlan:
    """The free steps (build, score, the unchanged check), then what the pilot would ask and cost. The run continues
    from the files built here; ``release_result.json`` and ``request.results`` are left alone."""
    runtime = runtime or validation_runtime()
    run = _checked(root, request, runtime.builds)
    with FileLock(run.out / RECORD_FILE, owner=RELEASE_OWNER, clock=runtime.clock):
        record = _started(run, runtime.clock)
        check_destinations(run.stage, run.pilot)
        pilot = _free_steps(root, run, record, runtime)
        later = [] if pilot is None else _later_plans(root, run.pilot, runtime)
        return ReleaseRunPlan(out=run.out, baseline=record.baseline, pilot=pilot, later=later)


def _later_plans(root: Path, pilot: ValidateRequest, runtime: ValidationRuntime) -> list[ValidatePlan]:
    """What each stage after the pilot would ask and cost, up to the first one the release file caps not."""
    later: list[ValidatePlan] = []
    for stage in ORDER[1:]:
        try:
            later.append(plan_validation(root, pilot.model_copy(update={"stage": stage, "max_usd": None}), runtime))
        except SpendCapMissing:
            break  # the release file caps no later stage, so none of them can run
    return later
