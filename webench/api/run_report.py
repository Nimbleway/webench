"""``run_report.json``: one file per release run that says how it ended and where each step's full record is.

The model here is the contract. ``docs/run-report.md`` explains it, and ``docs/run-report.schema.json`` is generated
from it with ``python -m webench.api.run_report``. Every path is relative to the run folder, so the report holds no
location of whoever ran it. It copies no number a step's own file holds: a reader opens that file."""

import json
from pathlib import Path
from typing import Literal

from webench.api.release_benchmark import COST_FILE as BENCHMARK_COST_JSON
from webench.api.release_benchmark import RESULT_FILE as BENCHMARK_RESULT_JSON
from webench.api.release_benchmark import BenchmarkCost, BenchmarkResult
from webench.api.release_models import ReleaseResult, ReleaseVerdict
from webench.api.release_record import RECORD_FILE, ReleaseRecord
from webench.errors import RunReportSourceMissing
from webench.models import Record
from webench.router.candidate import CANDIDATE_FILE as CANDIDATE_JSON
from webench.router.eval import ROUTER_EVAL_FILE as ROUTER_EVAL_JSON
from webench.store import atomic_write, read_json_record
from webench.validation.commands import GATE_FILE, OUTCOME_FILE, StageOutcome
from webench.validation.report import VALIDATION_REPORT_FILE
from webench.validation.stages import ORDER, Stage, stage_folder

REPORT_FILE = "run_report.json"
RESULT_FILE = "release_result.json"
CANDIDATE_FOLDER = "candidate"
CANDIDATE_FILE = f"{CANDIDATE_FOLDER}/{CANDIDATE_JSON}"
ROUTER_EVAL_FILE = f"{CANDIDATE_FOLDER}/{ROUTER_EVAL_JSON}"
VALIDATION_FOLDER = "validation"
ARMS = ("base", "candidate", "alone")

Step = Literal["benchmark", "benchmark_judge", "build", "router_eval", "pilot", "half", "full"]
BENCHMARK_FOLDER = "benchmark"
BENCHMARK_RESULT_FILE = f"{BENCHMARK_FOLDER}/{BENCHMARK_RESULT_JSON}"
BENCHMARK_COST_FILE = f"{BENCHMARK_FOLDER}/{BENCHMARK_COST_JSON}"


class Benchmark(Record):
    """The benchmark whose boards the provider table was built from, kept in the run folder."""

    result: str
    """``benchmark_result.json``: complete, and where each tool's board was."""
    cost: str
    """``cost.json``: per tool, each vendor config's, the answer writer's and the judge's estimate and spend."""
    location: str | None
    """Where the benchmark folder was uploaded; each tool's board is under it at the path ``result`` names. A run
    that reuses a benchmark names the same location, so its ``benchmark`` costs are that benchmark's, not new spend."""


class ValidationStage(Record):
    """One validation stage of the run: the base, the candidate and the agent alone, each asked the stage's
    questions."""

    stage: Stage
    arms: tuple[str, ...]
    report: str
    """The stage's ``report.json``: per model, each arm's scores, the candidate against the base, and each build's
    lift over alone."""
    gate: str
    """The stage's ``gate.json``: its thresholds, what passed, and what wasn't checked."""
    outcome: str | None = None
    """The stage's ``outcome.json``: how far it got, its cap, and its estimated and actual spend. None in a report
    from before stages wrote one."""


class Gate(Record):
    """How the run ended."""

    result: ReleaseVerdict
    failures: tuple[str, ...]
    """The gate's reasons, for ``gate_failed``."""
    stopped: str | None
    """Why answering stopped early, for ``incomplete``."""
    unchanged_against: str | None
    """For ``unchanged``: the baseline version whose files the candidate matches, so no stage ran."""


class StepCost(Record):
    """What a step may spend and what it did, in USD. Building and scoring the candidate call no paid service. For a
    validation stage, the estimate is its answers' budget bound plus judging them, and the actual is what its own
    questions cost, answers and judging, over every attempt. The benchmark's steps are its answers (vendor and answer
    writer) and its judging, each estimated before its first call and spent over every attempt; a cost no vendor
    reported is counted in ``cost.json``, not here."""

    step: Step
    estimate_usd: float
    actual_usd: float


class RunReport(Record):
    """``run_report.json``."""

    schema_version: Literal[2] = 2
    baseline: str
    """The released version the candidate is compared with."""
    inputs: str
    """``release_run.json``: the training date and the sha256 of every input, the boards' included."""
    result: str
    """``release_result.json``: the verdict the platform's check reads."""
    candidate: str
    """``candidate.json``: each router file built, its sha256, and whether it replaces the baseline's."""
    router_eval: str
    """``router_eval.json``: accuracy and macro F1 per evaluation set, for the tool table and the depth model."""
    boards: tuple[str, ...]
    """The sha256 of each judged board the provider table was trained on."""
    benchmark: Benchmark | None
    """The benchmark those boards came from; None when the boards were given, or there are none."""
    validation: tuple[ValidationStage, ...]
    """Each stage that finished a run, in stage order; none for an unchanged candidate."""
    gate: Gate
    cost: tuple[StepCost, ...]


def _required(out: Path, name: str) -> str:
    if not (out / name).is_file():
        raise RunReportSourceMissing(f"{out / name}: {REPORT_FILE} points to it, and it isn't there")
    return name


def stage_outcomes(out: Path, stages: tuple[Stage, ...] = ORDER) -> list[StageOutcome]:
    """The outcome of each of ``stages`` that finished a run in ``out``, in stage order."""
    found = (read_json_record(out / _stage_file(stage, OUTCOME_FILE), StageOutcome) for stage in stages)
    return [outcome for outcome in found if outcome is not None]


def stopped_midway(out: Path, stages: tuple[Stage, ...]) -> bool:
    """Whether one of ``stages`` has a report or a gate in ``out`` and no outcome: it was stopped before it finished,
    and which candidate it was about isn't known."""
    return any(
        not (out / _stage_file(stage, OUTCOME_FILE)).exists()
        and any((out / _stage_file(stage, name)).exists() for name in (VALIDATION_REPORT_FILE, GATE_FILE))
        for stage in stages
    )


def _stage_file(stage: Stage, name: str) -> str:
    return (stage_folder(Path(VALIDATION_FOLDER), stage) / name).as_posix()


def keep_benchmark(folder: Path, out: Path) -> None:
    """Copy the benchmark's result and cost into the run folder, for the report to point to."""
    for source, kept in ((BENCHMARK_RESULT_JSON, BENCHMARK_RESULT_FILE), (BENCHMARK_COST_JSON, BENCHMARK_COST_FILE)):
        atomic_write(out / kept, (folder / source).read_bytes())


def _benchmark_costs(out: Path) -> tuple[StepCost, ...]:
    if (cost := read_json_record(out / BENCHMARK_COST_FILE, BenchmarkCost)) is None:
        raise RunReportSourceMissing(f"{out / BENCHMARK_COST_FILE}: {REPORT_FILE} points to it, and it isn't there")
    answers = [spend for tool in cost.tools.values() for spend in (*tool.vendor_configs, tool.answer_writer)]
    judges = [tool.judge for tool in cost.tools.values()]
    return tuple(
        StepCost(
            step=step,
            estimate_usd=round(sum(spend.estimate_usd or 0 for spend in spends), 6),
            actual_usd=round(sum(spend.actual_usd for spend in spends), 6),
        )
        for step, spends in (("benchmark", answers), ("benchmark_judge", judges))
    )


def _benchmark(out: Path) -> Benchmark:
    kept = read_json_record(out / BENCHMARK_RESULT_FILE, BenchmarkResult)
    return Benchmark(
        result=BENCHMARK_RESULT_FILE, cost=_required(out, BENCHMARK_COST_FILE), location=kept.results if kept else None
    )


def build_run_report(out: Path, result: ReleaseResult) -> RunReport:
    """The report of the run folder ``out``, which ended in ``result``. RunReportSourceMissing for a file it would
    point to that isn't there: a report never points to nothing."""
    if (record := read_json_record(out / RECORD_FILE, ReleaseRecord)) is None:
        raise RunReportSourceMissing(f"{out / RECORD_FILE}: {REPORT_FILE} points to it, and it isn't there")
    piloted = result.result != "unchanged"
    # The stages the result is about: release run's covers the pilot until release report adds the later ones.
    outcomes = [outcome for outcome in stage_outcomes(out) if outcome.stage in result.stages] if piloted else []
    if piloted and not outcomes:
        raise RunReportSourceMissing(f"{out / _stage_file('pilot', OUTCOME_FILE)}: no validation stage finished")
    benchmarked = (out / BENCHMARK_RESULT_FILE).is_file()
    stages = tuple(
        ValidationStage(
            stage=outcome.stage,
            arms=ARMS,
            report=_required(out, _stage_file(outcome.stage, VALIDATION_REPORT_FILE)),
            gate=_required(out, _stage_file(outcome.stage, GATE_FILE)),
            outcome=_stage_file(outcome.stage, OUTCOME_FILE),
        )
        for outcome in outcomes
    )
    return RunReport(
        baseline=result.baseline,
        inputs=RECORD_FILE,
        result=RESULT_FILE,
        candidate=_required(out, CANDIDATE_FILE),
        router_eval=_required(out, ROUTER_EVAL_FILE),
        boards=record.inputs.boards,
        benchmark=_benchmark(out) if benchmarked else None,
        validation=stages,
        gate=Gate(
            result=result.result,
            failures=tuple(result.failures),
            stopped=result.stopped,
            unchanged_against=None if piloted else result.baseline,
        ),
        cost=(
            *(_benchmark_costs(out) if benchmarked else ()),
            StepCost(step="build", estimate_usd=0, actual_usd=0),
            StepCost(step="router_eval", estimate_usd=0, actual_usd=0),
            *(
                StepCost(step=outcome.stage, estimate_usd=outcome.estimate_usd, actual_usd=outcome.spend.total_usd)
                for outcome in outcomes
            ),
        ),
    )


def write_run_report(out: Path, report: RunReport) -> None:
    """Write the report, unless the file already holds these bytes: a finished run run again changes no file."""
    data = (report.model_dump_json(indent=2) + "\n").encode()
    path = out / REPORT_FILE
    if not path.is_file() or path.read_bytes() != data:
        atomic_write(path, data)


def read_run_report(path: Path) -> RunReport:
    """The report at ``path``. UnknownSchemaVersion for a version this code doesn't read, CorruptRecord for one that
    isn't valid JSON or isn't a RunReport, RunReportSourceMissing when there is no file."""
    if (report := read_json_record(path, RunReport)) is None:
        raise RunReportSourceMissing(f"{path}: no {REPORT_FILE} there")
    return report


if __name__ == "__main__":
    print(json.dumps(RunReport.model_json_schema(), indent=2))
