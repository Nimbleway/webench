"""``webench validate``: one stage of a validation, start to finish.

A stage is a pipeline: set up (``setup.set_up``: the baseline fetched and the candidate WebRouter built), open the
folder, ask every model on both sides and alone what it hasn't answered yet, judge the answers, write the stage's
``report.json``, gate it into ``gate.json``, write ``outcome.json``, and upload the folder to ``--results`` when
given. The stages share one folder, named for the suite unless ``--out`` names it, so a later stage keeps an earlier
one's answers, and the same command again resumes. Each stage's own files are in ``stages/<stage>/``.

The stage's cap holds answers and judging of the questions it adds to the stage before, over every attempt: what
earlier attempts spent is read back from the folder (``stage_spend``), so running again never resets it. No new
question is asked once that spend, with the release file's ``judge_usd_per_answer`` held back for each answer made,
reaches the cap; the answers under way when it does are kept and judged, so a stage can end a little past its cap.

The upload's ``index.json`` is written once ``report.json`` and ``gate.json`` are (a failed gate is a finished
result). A run that crashes uploads what it has, without an index. Worker logs (``logs/``) are never uploaded: they
are raw stderr, not redacted.
"""

import asyncio
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from webench.errors import ModelKeyMissing, ScorerNotConfigured
from webench.models import AgentConfig, Record, Response
from webench.parity.check import ParityReport, Probe
from webench.ports import Clock
from webench.rules import final_responses, unanswered
from webench.scoring.policy import EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.secrets import redactor
from webench.storage import upload_folder
from webench.storage.objects import ObjectStore
from webench.storage.results import uploaded_on_error
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl
from webench.validation.candidate_build import BuildPorts, record_candidate
from webench.validation.environments import CandidateInstall
from webench.validation.gate import GateResult, gate
from webench.validation.judging import has_unjudged, judge
from webench.validation.manifest import is_leftover, open_validation
from webench.validation.parity import check_parity
from webench.validation.report import ValidationReport, build_report, write_report
from webench.validation.run import StartWorker, ValidationTally, run_validation
from webench.validation.setup import Setup, StageInputs, ValidateRequest, set_up
from webench.validation.stage_spend import ZERO, StageSpend, preloaded, stage_spend, total
from webench.validation.stages import ORDER, Stage, own_prompts, stage_folder
from webench.validation.thresholds import Thresholds
from webench.vendors.keys import secret_values

Env = Mapping[str, str]
NOT_UPLOADED = ("logs", "locks")  # raw worker stderr, and the folder's own lock files


class ValidatePlan(Record):
    """What a stage would ask. ``budget_bound_usd`` is every answer still to make at its model's budget, once.
    It is a guide, not a cap: a question may take three attempts, and on the server's tools the budget isn't a limit.
    ``--max-usd`` is the cap."""

    run_dir: Path
    questions: int
    agent_configs: list[str]
    answers_to_make: int
    budget_bound_usd: float
    judge_bound_usd: float  # judging those answers, at the release file's judge_usd_per_answer
    spent: StageSpend  # what the stage's own questions already cost, every earlier attempt included
    max_usd: float  # the spend cap: --max-usd, else the stage's default in the release file
    thresholds: Thresholds
    baseline: str  # the WebRouter version on the base side
    base_release: str
    candidate: str  # the candidate side's build: "built:<baseline>+<id>" or "git:<commit>"
    candidate_release: str
    replaced: list[str] = []  # the candidate's files that replace the baseline's
    kept: list[str] = []  # the baseline's files kept, the candidate having none of its own
    identical: bool = False  # the candidate's files are the baseline's own: an A/A check
    overlap: list[str] = []  # what the check for questions that built the candidate couldn't see
    parity: list[str] = []  # how the servers to test differ from default installations, each with its reason

    @property
    def remaining_usd(self) -> float:
        """What is still to ask and judge, at the bounds: unlike a stage's ``estimate_usd``, which is all of it."""
        return self.budget_bound_usd + self.judge_bound_usd


class StageOutcome(Record):
    """A stage's ``outcome.json``: how far it got, and what it may spend, was estimated to and did. Written last, so
    a stage that has one finished a run; ``webench release report`` reads it."""

    schema_version: Literal[1] = 1
    stage: Stage
    answered: int
    failed: int
    lost: int
    not_asked: int
    stopped: str | None
    scored: int
    unscored: int
    judge_failed: int = 0
    """Of the unscored, those whose judging failed in this run, wholly or in part: the next run judges them again."""
    passed: bool  # the gate's verdict; its reasons are in gate.json
    unfinished: bool
    """Whether a question wasn't asked or got nothing back, or judging stopped."""
    max_usd: float
    estimate_usd: float  # its own questions at each model's whole budget, and judging them
    spend: StageSpend  # every question it asks, every attempt, less what earlier stages recorded
    spend_by_config: dict[str, StageSpend]  # ``spend`` per agent config hash: what a later stage subtracts
    baseline: str  # the WebRouter version on the base side
    candidate_release: str  # the router release the candidate logs: every stage of a release is about one

    @property
    def can_change(self) -> bool:
        """Whether running the stage again can change its verdict: it is unfinished, or its gate failed with judgings
        that failed, which the next run judges again."""
        return self.unfinished or bool(self.judge_failed and not self.passed)


class ValidateOutcome(StageOutcome):
    run_dir: Path
    spent_usd: float  # this attempt's answers
    scorer_version: str | None
    gate: GateResult
    a_a_check: bool = False  # the candidate's files were the baseline's own

    @property
    def exit_code(self) -> Literal[0, 1]:
        """0 when the gate passed and every question was asked and got an answer back (ok or failed); 1 otherwise.
        A failed answer is asked again by the next run, but it came back, so the stage ran to its end."""
        return 0 if self.passed and not self.unfinished else 1


@dataclass(frozen=True)
class ValidationRuntime:
    """What ``validate`` takes from the outside world. ``api.validation_runtime`` builds the production one; tests
    pass fakes."""

    start: Callable[[Path, Env, Sequence[str], CandidateInstall, Path], StartWorker]
    scorer: Callable[[Env, EvidencePolicy], Scorer]
    clock: Clock
    versions: Callable[[], dict[str, str]]
    builds: BuildPorts
    probe: Callable[[Path], Probe]
    """What starts a build's server to read it, for the repo at a root."""
    note: Callable[[str], None] = lambda line: None
    """Where what is worth knowing before the first question goes."""
    missing_model_keys: Callable[[Iterable[str], Env], Sequence[str]] = lambda models, env: ()
    """The key names these models need that aren't set. None by default: a fake worker asks no real model."""


GATE_FILE = "gate.json"
OUTCOME_FILE = "outcome.json"
PARITY_FILE = "parity.json"


def _spent(setup: Setup, folder: RunFolder) -> dict[str, StageSpend]:
    """What the stage spent per agent config: every question it asks, less what the stages before it recorded for
    that config when they ended."""
    asked = stage_spend(folder, {prompt.id for prompt in setup.staged}, setup.configs)
    ended = [
        outcome
        for stage in ORDER[: ORDER.index(setup.stage)]
        if (outcome := read_json_record(stage_folder(folder.root, stage) / OUTCOME_FILE, StageOutcome)) is not None
    ]
    return {
        config_hash: spend.less(total(outcome.spend_by_config.get(config_hash, ZERO) for outcome in ended))
        for config_hash, spend in asked.items()
    }


def _estimate(setup: Setup) -> float:
    """What the questions the stage adds to the one before cost, at each model's whole budget and judging: the same
    on every attempt, as the cap it is set against."""
    own = len(own_prompts(setup.inputs.prompts, setup.stage))
    per_question = sum(config.guide_usd() + setup.inputs.judge_usd_per_answer for config in setup.configs.values())
    return round(own * per_question, 6)


def _to_make(setup: Setup) -> list[AgentConfig]:
    """The agent config of every (question, agent config) of the stage with no ok answer yet."""
    finals = final_responses(read_jsonl(setup.inputs.folder.responses, Response))
    return [
        config for config_hash, config in setup.configs.items() for _ in unanswered(setup.staged, finals, config_hash)
    ]


def plan_validation(
    root: Path, request: ValidateRequest, runtime: ValidationRuntime, checked: StageInputs | None = None
) -> ValidatePlan:
    """What the stage would ask, with no paid call and nothing written to the run folder. The baseline is fetched
    and the candidate WebRouter built (into the cache), since that is what is worth checking before money is spent.
    ``checked`` as for ``set_up``."""
    setup = set_up(root, request, runtime.builds, checked)
    to_make = _to_make(setup)
    parity = _parity(root, setup, to_make, runtime)
    sides, built = setup.sides, setup.sides.built
    return ValidatePlan(
        run_dir=setup.inputs.folder.root,
        questions=len(setup.staged),
        agent_configs=[config.name for config in setup.configs.values()],
        answers_to_make=len(to_make),
        budget_bound_usd=sum(config.guide_usd() for config in to_make),
        judge_bound_usd=len(to_make) * setup.inputs.judge_usd_per_answer,
        spent=total(_spent(setup, setup.inputs.folder).values()),
        max_usd=setup.inputs.max_usd,
        thresholds=setup.inputs.thresholds,
        baseline=sides.baseline.version,
        base_release=sides.base.release,
        candidate=sides.candidate.webrouter,
        candidate_release=sides.candidate.release,
        replaced=sorted(built.build.replaced) if built else [],
        kept=built.build.kept if built else [],
        identical=built.build.identical if built else False,
        overlap=setup.overlap,
        parity=parity.lines,
    )


def _parity(root: Path, setup: Setup, to_make: Sequence[AgentConfig], runtime: ValidationRuntime) -> ParityReport:
    requirements = setup.inputs.settings.requirements
    return check_parity(root, to_make, requirements, setup.sides.install, runtime.probe(root))


def _answer(
    root: Path, setup: Setup, folder: RunFolder, env: Env, runtime: ValidationRuntime, before: StageSpend
) -> ValidationTally:
    """Ask what isn't answered, stopping at the cap less what the stage spent before, with each answer's judging held
    back from it."""
    start = runtime.start(root, env, setup.inputs.settings.requirements, setup.sides.install, folder.root / "logs")
    meter = preloaded(setup.inputs.max_usd, before)
    redact = redactor(secret_values(env))
    return asyncio.run(
        run_validation(
            folder,
            setup.staged,
            setup.configs,
            start=start,
            meter=meter,
            clock=runtime.clock,
            redact=redact,
            reserve_usd=setup.inputs.judge_usd_per_answer,
        )
    )


def _report_and_gate(
    folder: RunFolder, setup: Setup, request: ValidateRequest, scorer_version: str | None, clock: Clock
) -> tuple[ValidationReport, GateResult]:
    report = build_report(
        folder,
        stage=request.stage,
        scorer_version=scorer_version,
        evidence=request.evidence if scorer_version is not None else None,
        clock=clock,
        config_hashes=list(setup.configs),  # the folder may hold earlier candidates' agent configs too
        a_a_check=setup.sides.built is not None and setup.sides.built.build.identical,
    )
    write_report(folder, report)
    gated = gate(report, setup.inputs.thresholds)
    path = stage_folder(folder.root, request.stage) / GATE_FILE
    atomic_write(path, (gated.model_dump_json(indent=2) + "\n").encode("utf-8"))
    return report, gated


def uploaded_names(folder: Path) -> tuple[str, ...]:
    """Every file of the folder but logs and locks, those of a run nested in it too."""
    return tuple(
        path.relative_to(folder).as_posix()
        for path in sorted(folder.rglob("*"))
        if path.is_file() and not is_leftover(path.name) and not set(path.relative_to(folder).parts) & set(NOT_UPLOADED)
    )


def upload_finished(
    out: Path, results: str | None, store: ObjectStore | None, *, complete: bool, outdated: tuple[str, ...]
) -> None:
    """Upload the folder ``out`` to ``results``, when given, with the ``outdated`` files there removed. A write in
    progress is a dotfile, which a crash leaves behind; no finished file is one."""
    if results is None:
        return
    names = tuple(name for name in uploaded_names(out) if not Path(name).name.startswith("."))
    upload_folder(out, results, store=store, names=names, complete=complete, outdated=outdated)


def _upload(folder: RunFolder, request: ValidateRequest, runtime: ValidationRuntime, *, complete: bool) -> None:
    if request.results is not None:
        names = uploaded_names(folder.root)
        upload_folder(folder.root, request.results, store=runtime.builds.store, names=names, complete=complete)


def ready_scorer(
    request: ValidateRequest, env: Env, runtime: ValidationRuntime, models: Collection[str], setup: Setup | None = None
) -> Scorer | None:
    """The scorer ``request`` judges with, None when it judges nothing. Raises before any answer is paid for, naming
    every key not set: those of ``models``, the ones to ask (ModelKeyMissing), the judge's, and the evidence vendors'
    unless ``setup`` shows nothing is left to ask or judge (ScorerNotConfigured)."""
    unset = runtime.missing_model_keys(models, env)
    missing = [f"{name} is not set: the agent's models need it" for name in unset]
    scorer = runtime.scorer(env, request.evidence) if request.judge else None
    if scorer is not None:
        uses_evidence = setup is None or bool(models) or has_unjudged(setup.inputs.folder, setup, scorer)
        for check in (scorer.check, *([scorer.check_evidence] if uses_evidence else [])):
            try:
                check()
            except ScorerNotConfigured as error:
                missing.append(str(error))
    if missing:
        raise (ModelKeyMissing if unset else ScorerNotConfigured)("; ".join(missing))
    return scorer


def validate(
    root: Path, request: ValidateRequest, env: Env, runtime: ValidationRuntime, checked: StageInputs | None = None
) -> ValidateOutcome:
    """Run one stage: ask what isn't answered yet, judge, write ``report.json`` and ``gate.json``, and upload the
    folder to ``request.results`` (with its index once both are written; without one when the run crashed).
    ``checked`` as for ``set_up``."""
    setup = set_up(root, request, runtime.builds, checked)
    to_make = _to_make(setup)
    scorer = ready_scorer(request, env, runtime, {config.model for config in to_make}, setup)
    parity = _parity(root, setup, to_make, runtime)
    folder = open_validation(
        setup.inputs.folder.root,
        setup.inputs.suite,
        prompts=setup.inputs.prompts,
        configs=list(setup.configs.values()),
        requirements=setup.inputs.settings.requirements,
        versions=runtime.versions(),
        clock=runtime.clock,
    )
    with uploaded_on_error(
        lambda: _upload(folder, request, runtime, complete=False), f"{folder.root} to {request.results}"
    ):
        for line in [*setup.overlap, *parity.lines]:
            runtime.note(line)
        if to_make:  # a rerun that only judges keeps the check its answers were made under
            written = parity.model_dump_json(indent=2) + "\n"
            atomic_write(stage_folder(folder.root, setup.stage) / PARITY_FILE, written.encode())
        outcome = _stage(root, setup, folder, request, env, runtime, scorer)
    _upload(folder, request, runtime, complete=True)
    return outcome


def _stage(
    root: Path,
    setup: Setup,
    folder: RunFolder,
    request: ValidateRequest,
    env: Env,
    runtime: ValidationRuntime,
    scorer: Scorer | None,
) -> ValidateOutcome:
    if setup.sides.built is not None:
        record_candidate(setup.sides.built, folder.root)
    before = total(_spent(setup, folder).values())
    tally = _answer(root, setup, folder, env, runtime, before)
    # Every answer paid for is judged: asking stopped with its judging held back from the cap.
    judged = judge(folder, setup, scorer, runtime.clock)
    report, gated = _report_and_gate(folder, setup, request, judged.scorer_version, runtime.clock)
    stopped = tally.stopped or judged.stopped
    spent = _spent(setup, folder)
    spend = total(spent.values())
    outcome = ValidateOutcome(
        stage=request.stage,
        run_dir=folder.root,
        answered=tally.answered,
        failed=tally.failed,
        lost=tally.lost,
        not_asked=tally.not_asked,
        stopped=stopped,
        unfinished=bool(tally.lost or tally.not_asked or stopped),
        passed=gated.passed,
        spent_usd=round(spend.answers_usd - before.answers_usd, 6),
        scorer_version=judged.scorer_version,
        scored=report.n_scored,
        unscored=report.n_unscored,
        judge_failed=judged.failed,
        gate=gated,
        a_a_check=report.a_a_check,
        estimate_usd=_estimate(setup),
        spend=spend,
        spend_by_config=spent,
        baseline=setup.sides.baseline.version,
        candidate_release=setup.sides.candidate.release,
        max_usd=setup.inputs.max_usd,
    )
    written = outcome.model_dump_json(include=set(StageOutcome.model_fields), indent=2)
    atomic_write(stage_folder(folder.root, outcome.stage) / OUTCOME_FILE, (written + "\n").encode())
    return outcome
