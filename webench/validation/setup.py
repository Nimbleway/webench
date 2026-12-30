"""What ``validate`` is asked (``ValidateRequest``), and what one stage works from: the two builds compared, the
agent configs, the suite's questions and the stage's, the spend cap, and the folder.

Built the same way by the dry run and the real one, before anything is asked or written, so a bad settings file, an
unknown model, a wrong candidate or a candidate WebRouter that doesn't build stops both before any money is spent.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Self

from pydantic import Field, model_validator

from webench import datasets, hashing
from webench.agent import prompt as agent_prompt
from webench.built_from import BUILT_FROM_FILE, CHECKOUT, refuse_overlap
from webench.errors import (
    BaseNotPinned,
    CandidateCheckoutMismatch,
    CandidateSourceAmbiguous,
    QuestionListMissing,
    SpendCapMissing,
)
from webench.models import AgentConfig, Prompt, Record, ToolSource
from webench.release import RELEASE_FILE, StageCaps, read_validation_release
from webench.scoring.policy import EvidencePolicy
from webench.storage.locations import S3Location, parse_location
from webench.storage.results import check_results_destination
from webench.store import RunFolder, folder_name
from webench.validation.candidate_build import (
    RELEASE_VERSION,
    TABLES_PACKAGE,
    Baseline,
    BuildPorts,
    BuiltCandidate,
    build_candidate,
)
from webench.validation.config import AgentSettings, SideBuild, agent_configs, load_agent_settings, webrouter_models
from webench.validation.environments import GIT_BUILD, CandidateInstall, check_candidate_checkout, checkout_commit
from webench.validation.manifest import check_validation_folder
from webench.validation.stages import Stage, stage_prompts
from webench.validation.thresholds import Thresholds

AGENT_SETTINGS_FILE = "agent_configs.toml"
DATA_SETS = "data_sets"
RUNS = Path("runs") / "validation"  # under runs/, which is gitignored
BASELINES = "webrouter"  # the baselines' folder under the cache
COMMIT_CHARS = 12  # of the candidate's commit in its agent config
RELEASED = "webrouter[all]=={version}"  # the base side's requirement


class CandidateInputs(Record):
    """The two builds a validation compares: the baseline release, and the candidate (a folder or a checkout)."""

    candidate: str | None = None  # a candidate folder `webench router build` wrote: a folder or s3://
    candidate_checkout: Path | None = None  # or a WebRouter checkout at the candidate's commit, nothing uncommitted
    candidate_release: str | None = None  # the release a checkout's router logs; a built candidate names its own
    baseline: str | None = None  # the released WebRouter compared against, e.g. "0.18.0"; the latest when unset
    allow_identical: bool = False  # run a candidate that is the baseline's own files, as an A/A check
    built_from: Path | None = None  # the questions that built the candidate; the candidate folder's own when unset
    cache: Path = Path(".cache")


class ValidateRequest(CandidateInputs):
    stage: Stage
    suite: str  # a suite in data_sets/suites/, or a dataset location (a folder or s3://) with a manifest.toml
    results: str | None = None  # a folder or s3:// location the run folder is uploaded to at the end
    web_tool: ToolSource | None = None  # who serves the webrouter arm's tools; the settings file's when unset
    models: list[str] | None = None  # only these models of the settings file; all of them if unset
    name: str | None = None
    out: Path | None = None  # the validation folder; runs/validation/<suite>-<hash> when unset
    release: Path | None = None  # the release file for spend caps and gate thresholds; the repo's release.toml if unset
    max_usd: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    judge: bool = True
    evidence: EvidencePolicy = EvidencePolicy()  # who may fact-check the answers

    @model_validator(mode="after")
    def _out_or_name(self) -> Self:
        if self.out is not None and self.name is not None:
            raise ValueError("give out (the validation folder) or name (a label on the default one), not both")
        return self


@dataclass(frozen=True)
class Sides:
    """The two builds compared, and where the candidate's WebRouter is installed from."""

    baseline: Baseline
    base: SideBuild
    candidate: SideBuild
    install: CandidateInstall
    built: BuiltCandidate | None  # None for a checkout


@dataclass(frozen=True)
class StageInputs:
    """What a stage reads before either side is built."""

    folder: RunFolder
    settings: AgentSettings
    suite: datasets.Suite
    prompts: list[Prompt]  # every question of the suite
    run_hash: str
    max_usd: float
    thresholds: Thresholds
    settings_sha256: str  # of the bytes ``settings`` was read from
    judge_usd_per_answer: float


@dataclass(frozen=True)
class Setup:
    inputs: StageInputs
    stage: Stage
    staged: list[Prompt]  # this stage's questions
    configs: dict[str, AgentConfig]  # by agent config hash
    sides: Sides
    overlap: list[str]  # what the check for questions that built the candidate couldn't see


def check_inputs(request: CandidateInputs) -> None:
    """CandidateSourceAmbiguous unless exactly one candidate input is given, with the flags it takes;
    BaseNotPinned for a baseline that isn't one version."""
    if (request.candidate is None) == (request.candidate_checkout is None):
        raise CandidateSourceAmbiguous(
            "give exactly one of --candidate (a candidate folder) or --candidate-checkout (a WebRouter checkout)"
        )
    if request.candidate_checkout is not None and request.candidate_release is None:
        raise CandidateSourceAmbiguous("--candidate-checkout needs --candidate-release: the release its router logs")
    if request.candidate is not None and request.candidate_release is not None:
        raise CandidateSourceAmbiguous("--candidate names its own release; leave out --candidate-release")
    if request.candidate is None and request.allow_identical:
        raise CandidateSourceAmbiguous("--allow-identical is for a --candidate folder")
    if request.baseline is not None and not RELEASE_VERSION.fullmatch(request.baseline):
        raise BaseNotPinned(f"--baseline {request.baseline!r} isn't one release: name a version, as 0.18.0")


def sides_of(request: CandidateInputs, ports: BuildPorts) -> Sides:
    """The baseline fetched and the candidate built (or its checkout checked), as ``check_inputs`` allows."""
    cache = request.cache
    version = request.baseline or ports.baseline.latest()
    baseline = ports.baseline.fetch(version, cache / BASELINES)
    base = SideBuild(webrouter=RELEASED.format(version=version), release=baseline.release)
    if request.candidate_checkout is not None:
        commit = checkout_commit(request.candidate_checkout)[:COMMIT_CHARS]
        candidate = SideBuild(webrouter=f"{GIT_BUILD}{commit}", release=request.candidate_release or "")
        return Sides(baseline, base, candidate, CandidateInstall(checkout=request.candidate_checkout), None)
    assert request.candidate is not None  # check_inputs
    built = build_candidate(
        request.candidate, baseline, cache=cache, allow_identical=request.allow_identical, ports=ports
    )
    candidate = SideBuild(webrouter=built.webrouter, release=built.build.candidate_release)
    beside = base.webrouter if baseline.package == TABLES_PACKAGE else None
    return Sides(baseline, base, candidate, CandidateInstall(wheel=built.wheel, beside=beside), built)


def spend_cap(release: Path, caps: StageCaps | None, request: ValidateRequest) -> float:
    """The stage's cap in the release file, lowered to ``--max-usd`` when that is less; SpendCapMissing when neither
    is set. ``--max-usd`` never raises the release file's cap."""
    if caps is None:
        if request.max_usd is None:
            raise SpendCapMissing(f"no --max-usd, and {release} has no [validation.max_usd]: a run is never uncapped")
        return request.max_usd
    cap: float = getattr(caps, request.stage)
    return cap if request.max_usd is None else min(cap, request.max_usd)


def _suite(root: Path, request: ValidateRequest, ports: BuildPorts) -> tuple[datasets.Suite, Path]:
    """The suite and the folder its files are in: a dataset location's own, or ``data_sets/``."""
    if datasets.is_dataset_location(request.suite):
        suite = datasets.suite_from_dataset(request.suite, cache=request.cache / "datasets", store=ports.store)
        assert suite.root is not None  # suite_from_dataset always sets it
        return suite, suite.root
    return datasets.load_suite(request.suite, data_sets=root / DATA_SETS), root / DATA_SETS


def _check_out_of_checkout(folder: Path, request: ValidateRequest) -> None:
    """The run's own files would be uncommitted changes there, so the candidate would fail after the base is paid."""
    checkout = request.candidate_checkout
    if request.out is not None and checkout is not None and folder.resolve().is_relative_to(checkout.resolve()):
        raise CandidateCheckoutMismatch(f"--out {folder} is inside the candidate checkout {checkout}: give one outside")


def stage_inputs(
    root: Path, request: ValidateRequest, ports: BuildPorts, *, release_data: bytes | None = None
) -> StageInputs:
    """The settings, spend cap and questions of a stage, each checked; nothing is built or written.
    ``release_data`` is the release file's bytes when the caller has read them already."""
    check_inputs(request)
    path = root / AGENT_SETTINGS_FILE
    settings_data = path.read_bytes() if path.is_file() else None  # load_agent_settings refuses one that isn't there
    settings = load_agent_settings(path, models=request.models, data=settings_data)
    if request.web_tool is not None:
        settings = settings.model_copy(update={"web_tool": request.web_tool})
    webrouter_models(settings)  # a cheap check: none is refused here, before either build
    release = root / (request.release or RELEASE_FILE)
    validation = read_validation_release(release, required=request.release is not None, data=release_data)
    max_usd = spend_cap(release, validation.max_usd, request)
    suite, data_sets = _suite(root, request, ports)
    prompts = datasets.load_prompts(suite, data_sets=data_sets)
    run_hash = hashing.validation_run_hash(
        suite, agent_prompt.prompt_sha256(), agent_prompt.LOOP_VERSION, settings.requirements
    )
    default = root / RUNS / folder_name(suite.name, run_hash, request.name)
    return StageInputs(
        folder=RunFolder(default if request.out is None else root / request.out),
        settings=settings,
        suite=suite,
        prompts=prompts,
        run_hash=run_hash,
        max_usd=max_usd,
        thresholds=validation.gate,
        settings_sha256=hashing.sha256_hex(settings_data or b""),
        judge_usd_per_answer=validation.judge_usd_per_answer,
    )


def check_destinations(inputs: StageInputs, request: ValidateRequest) -> None:
    """Refuse a validation folder or a ``--results`` location the stage couldn't write to."""
    _check_out_of_checkout(inputs.folder.root, request)
    check_validation_folder(inputs.folder, inputs.run_hash, inputs.prompts, named=request.out is not None)
    if request.results is not None:
        check_results_destination(inputs.folder.root, request.results)


def _built_from(request: CandidateInputs) -> Path:
    if request.built_from is not None:
        return request.built_from
    if request.candidate is None or isinstance(parse_location(request.candidate), S3Location):
        raise QuestionListMissing(
            f"pass --built-from: the questions that built {request.candidate or request.candidate_checkout}"
        )
    return Path(request.candidate) / BUILT_FROM_FILE


def _changed_files(sides: Sides) -> dict[str, str | None]:
    """The candidate's files that aren't the baseline's own, with their sha256; a checkout as one entry."""
    if sides.built is None:
        return {CHECKOUT: None}
    replaced = sides.built.build.replaced
    return {name: file.new_sha256 for name, file in replaced.items() if file.new_sha256 != file.old_sha256}


def set_up(root: Path, request: ValidateRequest, ports: BuildPorts, checked: StageInputs | None = None) -> Setup:
    """The stage's setup: the cheap checks first, then the baseline and the candidate's build. InvalidAgentConfigs,
    CandidateCheckoutMismatch, a refused candidate or a failed build before anything is asked.
    ``checked`` is this request's ``stage_inputs`` when they were read before: they are used as they were then."""
    inputs = checked or stage_inputs(root, request, ports)
    check_destinations(inputs, request)
    sides = sides_of(request, ports)
    overlap = refuse_overlap(_built_from(request), _changed_files(sides), inputs.prompts)
    configs = agent_configs(inputs.settings, base=sides.base, candidate=sides.candidate)
    for config in configs:
        check_candidate_checkout(config, request.candidate_checkout)
    return Setup(
        inputs=inputs,
        stage=request.stage,
        staged=stage_prompts(inputs.prompts, request.stage),
        configs={hashing.agent_config_hash(config): config for config in configs},
        sides=sides,
        overlap=overlap,
    )
