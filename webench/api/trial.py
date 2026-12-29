"""``webench try <experiment.toml>``: starts every side for free, then asks and judges them at the same time and reads
the trial once."""

import asyncio
from collections.abc import Callable, Mapping
from pathlib import Path

from webench.agent.wire import AnswerLine, Hello, Job
from webench.api.change import CHANGE_FILE, ChangeReport
from webench.api.harness_run import ANSWER_MARGIN_S
from webench.api.models import Env
from webench.api.runtime import Runtime
from webench.datasets import load_prompts
from webench.errors import MissingKeys
from webench.explain.standard import explain_scored
from webench.harness.build_check import CHECKED_SERVERS, CheckedBuild, check_providers, unchecked_build
from webench.harness.environment import BuildEnvironment, programs
from webench.harness.launch import inherited_env
from webench.harness.providers import RESULTS, submitted
from webench.harness.session import HarnessPlan, HarnessSession, RunProcess, run_process
from webench.hashing import file_sha256, sha256_hex
from webench.models import AgentConfig, Prompt, Record
from webench.ports import Clock
from webench.scoring.protocol import Scorer
from webench.secrets import redactor
from webench.store import FileLock, RunFolder, atomic_write, read_json_record, read_jsonl
from webench.trial.asking import BLOCKS_FILE, TRY_OWNER, AnswerCosts, Asked, EndedBlock, Ports, ask_trial
from webench.trial.estimate import TrialEstimate
from webench.trial.look import Look
from webench.trial.plan import TRIAL_FILE, PlannedSide, TrialPlan
from webench.trial.reading import TrialReport, read_trial
from webench.trial.stand_in import StandInModel
from webench.trial.start_check import StartCheck, Started, compare_started
from webench.validation.run import StartWorker, WorkerSession
from webench.vendors.keys import secret_values

REPORT_FILE = "report.json"


class StartedTrial(Record):
    """Every side's installed build with the keys its processes get, by side name, and what the start check found."""

    builds: dict[str, CheckedBuild]
    check: StartCheck


class TrialOutcome(Record):
    asked: Asked
    report: TrialReport | None  # None: not finished, so nothing was read


def read_before(plan: TrialPlan) -> TrialReport | None:
    """The report of a trial that was read already."""
    return read_json_record(plan.folder / REPORT_FILE, TrialReport)


def _keyed_builds(plan: TrialPlan, env: Env, *, environment: BuildEnvironment, into: Path) -> dict[str, CheckedBuild]:
    """Every side's build, by side name. MissingKeys names what any of the sides lacks."""
    requirements = dict.fromkeys(planned.side.webrouter for planned in plan.sides)
    installed = {one: environment.install(one, into / f"build-{n}") for n, one in enumerate(requirements)}
    builds: dict[str, CheckedBuild] = {}
    missing: list[str] = []
    for planned in plan.sides:
        try:
            builds[planned.side.name] = unchecked_build(
                planned.arm,
                planned.settings,
                installed[planned.side.webrouter],
                env,
                environment=environment,
                codex_auth=None,
            )
        except MissingKeys as error:
            missing += error.names
    if missing:
        raise MissingKeys(tuple(dict.fromkeys(missing)))
    return builds


def _session_plan(root: Path, planned: PlannedSide, config: AgentConfig, build: CheckedBuild, env: Env) -> HarnessPlan:
    """What a side's runs with one model are started from."""
    tool = config.web_tool()
    return HarnessPlan(
        model=config.model,
        arm=planned.arm,
        settings=planned.settings,
        programs=programs(root, build.installed),
        budgets={},
        keys=build.keys,
        server_key_names=build.server_key_names,
        prices=planned.settings.models[config.model],
        hello=Hello(webrouter=tool.webrouter, router=tool.router),
        inherited=inherited_env(env),
    )


async def _start(
    root: Path,
    planned: PlannedSide,
    config: AgentConfig,
    build: CheckedBuild,
    env: Env,
    *,
    question: Prompt,
    model: StandInModel,
    scratch: Path,
) -> Started:
    """Has one side answer ``question`` with one model, as in the paid run, but for ``model`` in that one's place."""
    name, session_plan = f"{planned.side.name} {config.model}", _session_plan(root, planned, config, build, env)
    session = HarnessSession(session_plan, model.run(planned.arm.harness, name), scratch)
    await session.receive()  # its hello
    await session.send(
        Job(
            prompt_id=question.id,
            text=question.asked_text(),
            model=config.model,
            budget_usd=config.budget_usd,
            price_in_per_m=config.price_in_per_m,
            price_out_per_m=config.price_out_per_m,
            max_calls=config.max_calls,
            max_turns=config.max_turns,
        )
    )
    line = await session.receive()
    assert isinstance(line, AnswerLine)  # the one job's
    return Started(side=planned.side.name, model=config.model, tools=model.given(name), error=line.error)


def start_trial(
    root: Path, plan: TrialPlan, env: Env, *, environment: BuildEnvironment, into: Path, run: RunProcess = run_process
) -> StartedTrial:
    """Installs each different build once, under ``into``, and starts every side with every model against a stand-in
    model. Bills nothing. MissingKeys when a side's server has no provider key."""
    builds = _keyed_builds(plan, env, environment=environment, into=into)

    async def start_all(model: StandInModel) -> list[Started]:
        starts = [
            _start(
                root,
                planned,
                config,
                builds[planned.side.name],
                env,
                question=plan.prompts[0],
                model=model,
                scratch=into,
            )
            for planned in plan.sides
            for config in planned.configs.values()
        ]
        return await asyncio.gather(*starts)

    with StandInModel(run) as model:
        started = asyncio.run(start_all(model))
    return StartedTrial(builds=builds, check=compare_started(plan, started))


def _check_providers(
    plan: TrialPlan, builds: Mapping[str, CheckedBuild], *, environment: BuildEnvironment, clock: Clock
) -> None:
    """Checks each different build and server, unless every question has its answer. Holds the trial meanwhile, so that
    nothing is billed for a trial that another process is asking."""
    with FileLock(plan.folder / TRIAL_FILE, owner=TRY_OWNER, clock=clock):
        ended = read_jsonl(plan.folder / BLOCKS_FILE, EndedBlock)
        if len(ended) == len(plan.blocks) * plan.experiment.repeats:
            return
        servers = {
            (planned.side.webrouter, planned.arm.server): planned
            for planned in plan.sides
            if planned.arm.server in CHECKED_SERVERS
        }
        for planned in servers.values():
            build = builds[planned.side.name]
            check_providers(build, planned.arm, RunFolder(plan.folder), environment=environment, clock=clock)


def _checks_usd(folder: RunFolder) -> float:
    """The list prices of the calls that every provider check in ``folder`` sent."""
    checks = [RESULTS.validate_json(path.read_bytes()) for path in folder.provider_checks()]
    return sum(result.list_price_usd or 0.0 for results in checks for result in submitted(results))


def _starts(
    root: Path, plan: TrialPlan, builds: Mapping[str, CheckedBuild], env: Env, *, run: RunProcess, scratch: Path
) -> dict[str, StartWorker]:
    def start_of(planned: PlannedSide) -> StartWorker:
        async def start(config: AgentConfig) -> WorkerSession:
            session_plan = _session_plan(root, planned, config, builds[planned.side.name], env)
            return HarnessSession(session_plan, run, scratch)

        return start

    return {planned.side.name: start_of(planned) for planned in plan.sides}


def _read(plan: TrialPlan, scorer_version: str, look: Look | None) -> TrialReport:
    """Reads the trial and writes what it says, the report last: a trial that has one is never read again."""
    passes = [RunFolder(plan.folder / f"pass-{number}") for number in range(1, plan.experiment.repeats + 1)]
    report = read_trial(
        [folder.root for folder in passes],
        plan.experiment,
        plan.rule,
        scorer_version=scorer_version,
        first=plan.first_questions,
        look=look,
    )
    read = [file_sha256(path) for folder in passes for path in (folder.responses, folder.verdicts(scorer_version))]
    noted = ChangeReport(
        rule=report.rule, read_sha256=sha256_hex(" ".join(read).encode()), exclusions=[], verdicts=report.verdicts
    )
    for folder in passes:
        atomic_write(folder.root / CHANGE_FILE, noted.model_dump_json(indent=2).encode() + b"\n")
    today = plan.experiment.today.name
    explain_scored(passes[0].root, plan.folder, scorer_version=scorer_version, reference=today)
    atomic_write(plan.folder / REPORT_FILE, report.model_dump_json(indent=2).encode() + b"\n")
    return report


def run_trial(
    root: Path,
    plan: TrialPlan,
    estimate: TrialEstimate,
    started: StartedTrial,
    scorer: Scorer,
    env: Env,
    *,
    environment: BuildEnvironment,
    scratch: Path,
    progress: Callable[[Asked], None],
    skip_provider_check: bool = False,
    run: RunProcess = run_process,
    runtime: Runtime | None = None,
) -> TrialOutcome:
    """Checks the providers, asks what isn't asked yet, and reads the trial once everything is asked and judged."""
    production = runtime or Runtime()
    if not skip_provider_check:
        _check_providers(plan, started.builds, environment=environment, clock=production.clock)
    asked = ask_trial(
        plan,
        Ports(
            start=_starts(root, plan, started.builds, env, run=run, scratch=scratch),
            scorer=scorer,
            clock=production.clock,
            redact=redactor(secret_values(env)),
            versions=production.versions(),
            suite_prompts=load_prompts(plan.suite, data_sets=root / "data_sets"),
            answer_timeout_s=plan.sides[0].settings.timeout_s + ANSWER_MARGIN_S,
            progress=progress,
        ),
        AnswerCosts(
            per_answer_usd=estimate.per_answer_usd,
            judge_usd=estimate.judge_usd,
            judge_web_usd=estimate.judge_web_usd,
            spent_before=_checks_usd(RunFolder(plan.folder)),
        ),
    )
    return TrialOutcome(asked=asked, report=_read(plan, scorer.scorer_version, asked.look) if asked.finished else None)
