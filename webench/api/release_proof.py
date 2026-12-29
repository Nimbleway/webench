"""``webench release proof``: one file names the run, one command proves it.

The proof file (TOML) names the questions, the judge, the router's training data and the released WebRouter it is
compared with. The steps run in ``PROOF_STEPS``' order, each through the command that also runs it alone: ask every
vendor (``release benchmark``), check that the questions can rank vendors (``check``), build the router and run its
pilot (``release run``), the half and full stages (``validate``), the verdict over them (``release report``) and the
site's file (``site export``). A step that doesn't pass stops the proof.

Before anything is asked the questions must be the ones the file pins, no benchmark question may be a validation
question, and the judge must be the one the file names. ``proof.json`` is written after every step. The same command
again keeps the steps that passed and carries on; it refuses when a file such a step rests on was changed since.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from webench.api.check import check
from webench.api.layout import VENDOR_CONFIGS_FILE
from webench.api.models import Env
from webench.api.release_benchmark import (
    RESULT_FILE,
    BenchmarkPlan,
    BenchmarkRequest,
    BenchmarkResult,
    Tool,
    benchmark,
    plan_benchmark,
)
from webench.api.release_models import ReleaseResult, ReleaseRunRequest
from webench.api.release_report import release_report
from webench.api.release_run import release_run
from webench.api.run_report import CANDIDATE_FOLDER, REPORT_FILE, VALIDATION_FOLDER
from webench.api.run_report import RESULT_FILE as RELEASE_RESULT_FILE
from webench.api.runtime import Runtime
from webench.api.site_export import SiteExportRequest, export_site
from webench.api.validation import validation_runtime
from webench.datasets import Suite, load_prompts, suite_from_dataset
from webench.errors import (
    InvalidProofFile,
    ProofFileChanged,
    ProofInputsChanged,
    ProofJudgeMismatch,
    ProofQuestionsChanged,
    ProofQuestionsShared,
    ReleaseTargetMissing,
)
from webench.hashing import file_sha256, sha256_hex
from webench.models import Record
from webench.release import RELEASE_FILE, Release, parse_release, read_release_bytes
from webench.scoring.policy import EvidencePolicy
from webench.storage.locations import S3Location, parse_location
from webench.store import FileLock, atomic_write, read_json_record
from webench.toml_files import load_toml_model
from webench.validation.commands import OUTCOME_FILE, ValidationRuntime, validate
from webench.validation.setup import ValidateRequest
from webench.validation.stages import PILOT, PROOF_STEPS, ProofStepName, Stage, stage_folder

PROOF_FILE = "proof.json"
PROOF_OWNER = "webench release proof"
BENCHMARK_FOLDER = "benchmark"
RELEASE_FOLDER = "release"
SITE_FILE = "site/webbench.json"
StepState = Literal["passed", "failed", "unfinished"]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ProofQuestions(Record):
    benchmark: str
    """A dataset location (a folder or ``s3://``) with a folder per suite of the release file's ``[benchmark]``."""
    benchmark_sha256: dict[Tool, Sha256]
    """Each tool's ``manifest.toml``."""
    validation: str
    """The dataset the released WebRouter and the candidate both answer."""
    validation_sha256: Sha256


class ProofRouter(Record):
    datasets: str
    datasets_sha256: Sha256
    baseline: str = Field(min_length=1)
    """The released WebRouter the candidate is compared with."""
    depth: bool = False


class ProofSite(Record):
    base: str
    """The site's current webbench.json. The new one is written into the proof's folder, never over it."""
    run_date: date


class ProofConfig(Record):
    """The proof file. Paths in it are relative to the repo root."""

    judge: str = Field(min_length=1)
    """The judge's version, as in a scorer version before its ``@``."""
    benchmark_max_usd: float = Field(gt=0, allow_inf_nan=False)
    """Most to spend on the vendors' answers and judging them. It may change between attempts; nothing else may."""
    question_check: str = "vendor-questions"
    """The ``[check.stages.<name>]`` of the release file that the benchmark's questions must pass."""
    models: tuple[str, ...] | None = Field(default=None, min_length=1)
    """The agent models that answer the validation questions; all of ``agent_configs.toml`` when unset."""
    questions: ProofQuestions
    router: ProofRouter
    site: ProofSite | None = None


class ProofInputs(Record):
    """What the proof was started with: a folder is only continued with the same."""

    config: ProofConfig
    release_file: Sha256


class ProofStep(Record):
    state: StepState
    reasons: tuple[str, ...] = ()
    files: dict[str, Sha256] = {}
    """What the step rests on, by path in the proof's folder."""
    spent_usd: float = 0.0
    """Over every attempt."""


class ProofRecord(Record):
    """``proof.json``."""

    schema_version: Literal[1] = 1
    inputs: ProofInputs
    scorer_version: str
    steps: dict[ProofStepName, ProofStep] = {}

    @property
    def spent_usd(self) -> float:
        return round(sum(step.spent_usd for step in self.steps.values()), 6)


class ProofRequest(Record):
    config: Path
    out: Path
    through: ProofStepName = PROOF_STEPS[-1]
    """Stop after this step."""
    release: Path | None = None
    cache: Path = Path(".cache")


class ProofOutcome(Record):
    out: Path
    record: ProofRecord
    asked: tuple[ProofStepName, ...]
    """The steps up to ``through``, in order."""

    @property
    def exit_code(self) -> Literal[0, 1]:
        passed = all(name in self.record.steps and self.record.steps[name].state == "passed" for name in self.asked)
        return 0 if passed else 1


class ProofPlan(Record):
    out: Path
    kept: tuple[ProofStepName, ...]
    to_run: tuple[ProofStepName, ...]
    benchmark: BenchmarkPlan | None
    """None when the benchmark is done."""
    caps_usd: dict[ProofStepName, float]
    """The most each step still to run may spend. A step that asks nothing isn't in it."""


@dataclass(frozen=True)
class ProofRuntime:
    """The outside world of the vendor benchmark, and that of the router's stages."""

    vendors: Runtime = field(default_factory=Runtime)
    router: ValidationRuntime = field(default_factory=validation_runtime)


@dataclass(frozen=True)
class _Proof:
    root: Path
    out: Path
    config: ProofConfig
    """The proof file, its folders resolved under ``root``."""
    release_path: Path
    release: Release
    inputs: ProofInputs
    cache: Path
    env: Env
    runtime: ProofRuntime

    @property
    def benchmark_request(self) -> BenchmarkRequest:
        return BenchmarkRequest(
            out=self.out / BENCHMARK_FOLDER,
            max_usd=self.config.benchmark_max_usd,
            release=self.release_path,
            datasets=self.config.questions.benchmark,
        )

    @property
    def boards(self) -> dict[Tool, Path]:
        folder = self.out / BENCHMARK_FOLDER
        result = read_json_record(folder / RESULT_FILE, BenchmarkResult)
        return {tool: folder / board for tool, board in result.boards.items()} if result else {}

    def files(self, *paths: Path) -> dict[str, str]:
        return {path.relative_to(self.out).as_posix(): file_sha256(path) for path in paths}


def prove(root: Path, request: ProofRequest, env: Env, runtime: ProofRuntime | None = None) -> ProofOutcome:
    """Run every step not yet passed, up to ``request.through``, and stop at the first that doesn't pass."""
    proof = _read(root, request, env, runtime or ProofRuntime())
    scorer_version = _checked_inputs(proof)
    asked = _asked(proof.config, request.through)
    with FileLock(proof.out / PROOF_FILE, owner=PROOF_OWNER, clock=proof.runtime.router.clock):
        record = _recorded(proof) or ProofRecord(inputs=proof.inputs, scorer_version=scorer_version)
        for name in asked[len(_kept(proof, record, asked)) :]:
            step = _RUN[name](proof)
            before = {done: record.steps[done] for done in asked[: asked.index(name)]}
            record = record.model_copy(update={"steps": {**before, name: step}})
            atomic_write(proof.out / PROOF_FILE, (record.model_dump_json(indent=2) + "\n").encode())
            if step.state != "passed":
                break
        return ProofOutcome(out=proof.out, record=record, asked=asked)


def plan_proof(root: Path, request: ProofRequest, env: Env, runtime: ProofRuntime | None = None) -> ProofPlan:
    """The dry run: every check of the inputs, what is done, and the most each step left may spend. No paid call, and
    nothing written."""
    proof = _read(root, request, env, runtime or ProofRuntime())
    _checked_inputs(proof)
    asked = _asked(proof.config, request.through)
    record = _recorded(proof)
    kept = _kept(proof, record, asked) if record else ()
    to_run = asked[len(kept) :]
    stages = proof.release.validation.max_usd if proof.release.validation else None
    if stages is None:
        raise ReleaseTargetMissing(str(proof.release_path), "validation.max_usd")
    caps = {"benchmark": proof.config.benchmark_max_usd, **stages.model_dump(exclude_none=True)}
    return ProofPlan(
        out=proof.out,
        kept=kept,
        to_run=to_run,
        benchmark=(
            plan_benchmark(root, proof.benchmark_request, env, proof.runtime.vendors) if "benchmark" in to_run else None
        ),
        caps_usd={name: caps[name] for name in to_run if name in caps},
    )


def _read(root: Path, request: ProofRequest, env: Env, runtime: ProofRuntime) -> _Proof:
    config = load_toml_model(
        root / request.config, ProofConfig, lambda reason: InvalidProofFile(f"{request.config}: {reason}")
    )
    questions = config.questions.model_copy(
        update={
            "benchmark": _location(root, config.questions.benchmark),
            "validation": _location(root, config.questions.validation),
        }
    )
    router = config.router.model_copy(update={"datasets": _location(root, config.router.datasets)})
    release_path = root / (request.release or RELEASE_FILE)
    data = read_release_bytes(release_path)
    return _Proof(
        root=root,
        out=root / request.out,
        config=config.model_copy(update={"questions": questions, "router": router}),
        release_path=release_path,
        release=parse_release(data, release_path),
        inputs=ProofInputs(config=config, release_file=sha256_hex(data)),
        cache=request.cache,
        env=env,
        runtime=runtime,
    )


def _location(root: Path, uri: str) -> str:
    location = parse_location(uri)
    return uri if isinstance(location, S3Location) else str(root / location)


def _asked(config: ProofConfig, through: ProofStepName) -> tuple[ProofStepName, ...]:
    steps = PROOF_STEPS if config.site else PROOF_STEPS[:-1]
    return steps[: PROOF_STEPS.index(through) + 1]


def _recorded(proof: _Proof) -> ProofRecord | None:
    """The folder's record; ProofInputsChanged when it was started with other inputs, the spend cap aside."""
    if (record := read_json_record(proof.out / PROOF_FILE, ProofRecord)) is None:
        return None
    same_cap = {"benchmark_max_usd": proof.config.benchmark_max_usd}
    before = record.inputs.model_copy(update={"config": record.inputs.config.model_copy(update=same_cap)})
    if before != proof.inputs:
        raise ProofInputsChanged(
            f"{proof.out / PROOF_FILE}: this proof was started with another proof file or release file. Put them back "
            "as they were (only benchmark_max_usd may change), or give a new --out"
        )
    return record


def _kept(proof: _Proof, record: ProofRecord, asked: tuple[ProofStepName, ...]) -> tuple[ProofStepName, ...]:
    """The first steps that passed. ProofFileChanged when a file one of them rests on isn't the one it wrote."""
    kept: list[ProofStepName] = []
    for name in asked:
        step = record.steps.get(name)
        if step is None or step.state != "passed":
            break
        for path, sha256 in step.files.items():
            if not (proof.out / path).is_file() or file_sha256(proof.out / path) != sha256:
                raise ProofFileChanged(
                    f"{proof.out / path}: changed since the {name} step passed on it, and later steps may rest on it. "
                    "Put it back, or start again with a new --out"
                )
        kept.append(name)
    return tuple(kept)


def _checked_inputs(proof: _Proof) -> str:
    """The scorer version, once the questions are the pinned ones, the two sets share none, and the judge is the one
    named."""
    questions = proof.config.questions
    if (settings := proof.release.benchmark) is None:
        raise ReleaseTargetMissing(str(proof.release_path), "benchmark")
    asked: dict[str, str] = {}
    for tool, suite in settings.suites.items():
        location = f"{questions.benchmark.rstrip('/')}/{suite}"
        asked |= _texts(proof, location, questions.benchmark_sha256.get(tool, "nothing"))
    shared = sorted(set(asked) & set(_texts(proof, questions.validation, questions.validation_sha256)))
    if shared:
        raise ProofQuestionsShared(
            f"{len(shared)} questions are in the benchmark and in the validation set ({asked[shared[0]]} first): the "
            "router would be judged on what its table was built from. Take them out of one"
        )
    scorer_version = proof.runtime.vendors.scorer(proof.env, EvidencePolicy()).scorer_version
    if scorer_version.split("@", 1)[0] != proof.config.judge:
        raise ProofJudgeMismatch(
            f"the proof file names the judge {proof.config.judge!r}; this webench scores with {scorer_version!r}"
        )
    return scorer_version


def _texts(proof: _Proof, location: str, sha256: str) -> dict[str, str]:
    """The set's questions by their words alone, each with its id. ProofQuestionsChanged unless its manifest is the
    pinned one."""
    suite: Suite = suite_from_dataset(location, cache=proof.cache / "datasets", store=proof.runtime.router.builds.store)
    if suite.dataset_manifest_sha256 != sha256:
        raise ProofQuestionsChanged(
            f"{location}: its manifest.toml is {suite.dataset_manifest_sha256}, the proof file pins {sha256}"
        )
    return {" ".join(prompt.text.casefold().split()): prompt.id for prompt in load_prompts(suite)}


def _benchmark(proof: _Proof) -> ProofStep:
    outcome = benchmark(proof.root, proof.benchmark_request, proof.env, proof.runtime.vendors)
    complete = outcome.result.result == "complete"
    return ProofStep(
        state="passed" if complete else "unfinished",
        reasons=() if complete else (outcome.result.stopped or "some questions have no answer or verdict yet",),
        files=proof.files(outcome.out / RESULT_FILE, *proof.boards.values()),
        spent_usd=outcome.cost.actual_usd,
    )


def _question_check(proof: _Proof) -> ProofStep:
    reasons = [
        f"{tool}: {failure}"
        for tool, board in proof.boards.items()
        for failure in check(board.parent, release=proof.release_path, stage=proof.config.question_check).failures
    ]
    return ProofStep(state="failed" if reasons else "passed", reasons=tuple(reasons))


def _pilot(proof: _Proof) -> ProofStep:
    """Build and score the candidate from the benchmark's boards, then its pilot."""
    router = proof.config.router
    request = ReleaseRunRequest(
        datasets=router.datasets,
        datasets_manifest_sha256=router.datasets_sha256,
        suite=proof.config.questions.validation,
        out=proof.out / RELEASE_FOLDER,
        depth=router.depth,
        benchmark=proof.out / BENCHMARK_FOLDER,
        baseline=router.baseline,
        models=list(proof.config.models) if proof.config.models else None,
        release=proof.release_path,
        cache=proof.cache,
    )
    result = release_run(proof.root, request, proof.env, proof.runtime.router).result
    if result.result == "unchanged":
        same = f"the candidate says what webrouter {result.baseline} does: there is nothing to prove"
        return ProofStep(state="failed", reasons=(same,))
    return _verdict(proof, result, _outcome_file(proof, PILOT), request.out / CANDIDATE_FOLDER / "candidate.json")


def _verdict(proof: _Proof, result: ReleaseResult, *files: Path) -> ProofStep:
    states: dict[str, StepState] = {"passed": "passed", "gate_failed": "failed"}
    return ProofStep(
        state=states.get(result.result, "unfinished"),
        reasons=(*result.failures, *([result.stopped] if result.stopped else [])),
        files=proof.files(*files),
        spent_usd=result.spent_usd,
    )


def _outcome_file(proof: _Proof, stage: Stage) -> Path:
    return stage_folder(proof.out / RELEASE_FOLDER / VALIDATION_FOLDER, stage) / OUTCOME_FILE


def _stage(proof: _Proof, stage: Stage) -> ProofStep:
    release = proof.out / RELEASE_FOLDER
    request = ValidateRequest(
        stage=stage,
        suite=proof.config.questions.validation,
        candidate=str(release / CANDIDATE_FOLDER),
        baseline=proof.config.router.baseline,
        models=list(proof.config.models) if proof.config.models else None,
        out=release / VALIDATION_FOLDER,
        release=proof.release_path,
        cache=proof.cache,
    )
    outcome = validate(proof.root, request, proof.env, proof.runtime.router)
    decided: StepState = "passed" if outcome.gate.passed else "failed"
    return ProofStep(
        state="unfinished" if outcome.can_change else decided,
        reasons=(*outcome.gate.failures, *([outcome.stopped] if outcome.stopped else [])),
        files=proof.files(_outcome_file(proof, stage)),
        spent_usd=outcome.spend.total_usd,
    )


def _report(proof: _Proof) -> ProofStep:
    folder = proof.out / RELEASE_FOLDER
    result = release_report(folder, runtime=proof.runtime.router).result
    step = _verdict(proof, result, folder / RELEASE_RESULT_FILE, folder / REPORT_FILE)
    return step.model_copy(update={"spent_usd": 0.0})  # its stages' own steps count what they spent


def _site(proof: _Proof) -> ProofStep:
    site = proof.config.site
    assert site is not None  # _asked leaves the step out without one
    out = proof.out / SITE_FILE
    out.parent.mkdir(exist_ok=True)
    export_site(
        SiteExportRequest(
            boards=dict(proof.boards),
            base=proof.root / site.base,
            out=out,
            run_date=site.run_date,
            vendor_configs=proof.root / VENDOR_CONFIGS_FILE,
        )
    )
    return ProofStep(state="passed", files=proof.files(out))


_RUN: Mapping[ProofStepName, Callable[[_Proof], ProofStep]] = {
    "benchmark": _benchmark,
    "question_check": _question_check,
    "pilot": _pilot,
    "half": lambda proof: _stage(proof, "half"),
    "full": lambda proof: _stage(proof, "full"),
    "report": _report,
    "site": _site,
}
