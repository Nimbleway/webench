"""``webench agent --harness``: one coding-agent CLI (Claude Code or Codex) on one arm over a suite's test
questions, each answered by one run with the arm's MCP server as its only web access. The answers land in a run
folder as agent answers, which ``webench agent`` judges as it judges any agent's, and ``check --rules`` compares
runs of them."""

import asyncio
import tempfile
from collections.abc import Callable
from pathlib import Path

from webench.agent.wire import Hello
from webench.api.models import Env
from webench.api.one_arm import RUNS
from webench.api.runtime import Runtime
from webench.datasets import Suite, load_prompts, load_suite
from webench.errors import HarnessConfigChanged, InvalidAgentConfigs
from webench.harness.arms import NIMBLE, HarnessArm, QuestionBudget, time_limit_s
from webench.harness.budget_files import arm_budgets, keep_budgets, resolve_budgets
from webench.harness.budgets import BudgetsFile, BudgetSources
from webench.harness.build_check import CheckedBuild, checked_build, model_keys, server_keys
from webench.harness.environment import PROXY_REQUIREMENTS, BuildEnvironment, programs
from webench.harness.launch import inherited_env
from webench.harness.parity import check_harness_parity
from webench.harness.plan import cli_version, harness_config, redo
from webench.harness.providers import submitted
from webench.harness.session import HarnessPlan, HarnessSession, RunProcess, run_process
from webench.harness.settings import DEFAULT_SETUP, HARNESS_SETTINGS, HarnessSettings, load_harness_settings, with_setup
from webench.hashing import agent_config_hash, validation_run_hash
from webench.models import AgentConfig, Harness, Prompt, Record, Response
from webench.rules import final_responses, unanswered
from webench.scoring.policy import EvidencePolicy
from webench.secrets import redactor
from webench.spend import SpendMeter
from webench.store import RunFolder, atomic_write, folder_name, read_jsonl
from webench.validation.candidate_build import BUILT
from webench.validation.config import SideBuild
from webench.validation.environments import GIT_BUILD, CandidateInstall
from webench.validation.manifest import open_validation, read_validation
from webench.validation.run import ValidationTally, WorkerSession, run_validation
from webench.vendors.keys import require_keys, secret_values

ANSWER_MARGIN_S = 120.0  # past a run's own time limit, how long its killed process gets before the answer is lost

PARITY_FILE = "parity.json"  # in the run folder, beside validation.json
NIMBLE_ONLY_BASE = "planned-methods"  # the setup the nimble-only arm's own settings go over


class HarnessRunPlan(Record):
    """The one config, its questions and their budgets, and the folder its answers go to."""

    config: AgentConfig
    arm: HarnessArm
    settings: HarnessSettings
    setup: str  # how the WebRouter server is set up: a name the run rules for parity go by
    candidate: CandidateInstall  # where a candidate build is installed from
    suite: Suite
    prompts: tuple[Prompt, ...]
    budgets: dict[str, QuestionBudget]
    budget_sources: BudgetSources
    budgets_file: BudgetsFile | None  # what ask_harness keeps in budgets.json, once it is about to ask
    folder: Path


class HarnessAsked(Record):
    """What ``ask_harness`` did: the run folder its answers are in, the tally, and the plan to judge them by (on a
    judge-only rerun, with the config the folder stored them under)."""

    folder: Path
    tally: ValidationTally
    plan: HarnessRunPlan


def plan_harness(
    root: Path,
    *,
    model: str,
    arm: HarnessArm,
    suite: str,
    build: SideBuild,
    candidate: CandidateInstall | None = None,
    server_setup: str = DEFAULT_SETUP,
    limit: int = 0,
    ids: list[str] | None = None,
    name: str | None = None,
    budgets_from: Path | None = None,
    time_budgets_from: Path | None = None,
    budgets_ids: list[str] | None = None,
    cost_budgets_file: Path | None = None,
    time_budgets_file: Path | None = None,
    version: Callable[[Harness], str] | None = None,
) -> HarnessRunPlan:
    """The config (with the CLI's version, from ``version``, default ``plan.cli_version``), the test-split questions
    (``ids`` first, then the first ``limit``), the folder ``runs/agent/<suite>-<hash>-<config name>[-<name>]``, and
    each question's budgets, set over the whole test split so every stage gets the same ones (``resolve_budgets``
    with the budget options), writing nothing. ``candidate`` is where a ``git:`` or ``built:`` build is installed
    from: InvalidAgentConfigs for one without it. The nimble-only arm has a server setup of its own."""
    if build.webrouter.startswith((GIT_BUILD, BUILT)) and candidate is None:
        raise InvalidAgentConfigs(
            f"--webrouter {build.webrouter} names a candidate build: pass --candidate or --candidate-checkout, or a "
            "pinned requirement such as webrouter[all]==0.18.0, or a commit as webrouter @ "
            "git+https://github.com/<org>/webrouter@<commit>"
        )
    nimble_only = arm.server == "webrouter-nimble-only"
    if nimble_only and server_setup != DEFAULT_SETUP:
        raise InvalidAgentConfigs(f"--server-setup {server_setup} is for webrouter-mcp; {arm.server} has its own")
    loaded_settings = load_harness_settings(root / HARNESS_SETTINGS)
    settings = with_setup(loaded_settings, NIMBLE_ONLY_BASE if nimble_only else server_setup)
    config = harness_config(settings, model, arm, build, (version or cli_version)(arm.harness))
    data_sets = root / "data_sets"
    loaded = load_suite(suite, data_sets)
    tests = load_prompts(loaded, split="test", data_sets=data_sets)
    selected = [p for p in tests if ids is None or p.id in ids]
    prompts = tuple(selected[:limit] if limit else selected)
    run_hash = validation_run_hash(loaded, config.prompt_sha256, config.loop, PROXY_REQUIREMENTS)
    folder = root / RUNS / folder_name(loaded.name, run_hash, config.name)
    if name:
        folder = folder.with_name(f"{folder.name}-{name}")
    sources = BudgetSources(
        reference=budgets_from,
        time_reference=time_budgets_from,
        reference_ids=None if budgets_ids is None else tuple(budgets_ids),
        cost_file=cost_budgets_file,
        time_file=time_budgets_file,
    )
    stored = resolve_budgets(folder, prompts, arm, sources, settings, draw_over=tests)
    return HarnessRunPlan(
        config=config,
        arm=arm,
        settings=settings,
        setup=arm.server if nimble_only else server_setup,
        candidate=candidate or CandidateInstall(),
        suite=loaded,
        prompts=prompts,
        budgets={} if stored is None else arm_budgets(stored, prompts, arm),
        budget_sources=sources,
        budgets_file=stored,
        folder=folder,
    )


def longest_time_limit_s(plan: HarnessRunPlan) -> float:
    """The longest time limit of the plan's questions, by their budgets."""
    return max(
        (time_limit_s(plan.budgets.get(p.id, QuestionBudget()), plan.settings) for p in plan.prompts),
        default=plan.settings.timeout_s,
    )


def _as_stored(plan: HarnessRunPlan, again: Callable[[Response], bool]) -> HarnessRunPlan:
    """The plan with the config its folder holds under the plan's config name (the plan itself when the folder holds
    none, or the same): its answers are stored under that config. HarnessConfigChanged when they differ and a
    question is left to ask, which would add a second config to the folder."""
    folder = RunFolder(plan.folder)
    if not folder.validation.exists():
        return plan
    config_hash = agent_config_hash(plan.config)
    for stored_hash, stored in read_validation(folder).agent_configs.items():
        if stored.name != plan.config.name or stored_hash == config_hash:
            continue
        kept = plan.model_copy(update={"config": stored})
        if _to_ask(kept, again):
            raise HarnessConfigChanged(
                f"{plan.folder} holds {stored.name} as config {stored_hash[:12]}, but this command's is "
                f"{config_hash[:12]} ({_differences(stored, plan.config)}): resuming it would ask every question "
                "again under a second config. Pick a new --name"
            )
        return kept
    return plan


def _differences(stored: AgentConfig, config: AgentConfig) -> str:
    """The fields, the harness setup's included, whose values differ: ``cli_version '2.1' -> '2.2'``."""
    old, new = (
        {**c.model_dump(exclude={"harness"}), **(c.harness.model_dump() if c.harness else {})} for c in (stored, config)
    )
    changed = [
        f"{name} {old.get(name)!r} -> {new.get(name)!r}" for name in sorted(old | new) if old.get(name) != new.get(name)
    ]
    return "; ".join(changed) or "the same fields, hashed by another webench"


def _to_ask(plan: HarnessRunPlan, again: Callable[[Response], bool]) -> list[Prompt]:
    """The plan's questions without a final answer in its folder that ``again`` keeps, by ``run_validation``'s rule."""
    finals = final_responses(read_jsonl(RunFolder(plan.folder).responses, Response))
    return unanswered(plan.prompts, finals, agent_config_hash(plan.config), again)


def _session_plan(
    root: Path, plan: HarnessRunPlan, build: CheckedBuild, env: Env, codex_auth: Path | None
) -> HarnessPlan:
    """What each question's run is started from: the plan's model, arm and budgets, and the checked build's programs
    and keys."""
    config = plan.config
    return HarnessPlan(
        model=config.model,
        arm=plan.arm,
        settings=plan.settings,
        programs=programs(root, build.installed),
        budgets=plan.budgets,
        keys=build.keys,
        server_key_names=build.server_key_names,
        codex_auth=codex_auth,
        prices=None if codex_auth is not None else plan.settings.models[config.model],
        hello=Hello(webrouter=config.web_tool().webrouter, router=config.web_tool().router),
        inherited=inherited_env(env),
    )


def ask_harness(
    root: Path,
    plan: HarnessRunPlan,
    env: Env,
    *,
    environment: BuildEnvironment,
    max_usd: float | None = None,
    concurrency: int = 4,
    retry_failed: bool = False,
    codex_auth: Path | None = None,
    run: RunProcess = run_process,
    runtime: Runtime | None = None,
    skip_provider_check: bool = False,
    note: Callable[[str], None] = lambda line: None,
) -> HarnessAsked:
    """Ask the plan's questions that need asking, each with one run, ``concurrency`` at once, until ``max_usd``
    (the provider check's calls at list price, then model and web spend; an unknown cost is counted apart). With
    nothing to ask (a rerun to judge), nothing is installed, checked or needed, and the answers are judged under the
    config the folder stored them under, even when this command's differs (a CLI update, say). Else
    HarnessConfigChanged when the folder holds the config's name under another hash; then, before anything is set
    up, MissingKeys without the model key or a Nimble arm's key; then ``checked_build``."""
    config = plan.config

    def again(response: Response) -> bool:
        return redo(response, retry_failed=retry_failed)

    def verify(installed: Path, key_names: list[str]) -> None:
        report = check_harness_parity(
            root,
            config,
            plan.arm,
            plan.settings,
            plan.setup,
            environment=environment,
            installed=installed,
            key_names=key_names,
        )
        RunFolder(plan.folder).root.mkdir(parents=True, exist_ok=True)
        atomic_write(plan.folder / PARITY_FILE, (report.model_dump_json(indent=2) + "\n").encode())
        for line in report.lines:
            note(line)

    stored = _as_stored(plan, again)
    if not _to_ask(stored, again):
        return HarnessAsked(folder=plan.folder, tally=ValidationTally(), plan=stored)
    require_keys([*model_keys(plan.arm, codex_auth), *server_keys(plan.arm, plan.settings, ())], env)
    production = runtime or Runtime()
    with tempfile.TemporaryDirectory() as scratch:
        build = checked_build(
            plan.arm,
            plan.settings,
            config.web_tool().webrouter,
            plan.folder,
            env,
            environment=environment,
            into=Path(scratch) / "env",
            codex_auth=codex_auth,
            skip_provider_check=skip_provider_check,
            clock=production.clock,
            verify=verify,
        )
        opened = open_validation(
            plan.folder,
            plan.suite,
            prompts=load_prompts(plan.suite, data_sets=root / "data_sets"),
            configs=[config],
            requirements=PROXY_REQUIREMENTS,
            versions=production.versions(),
            clock=production.clock,
            prompt_sha256=config.prompt_sha256,
            loop=config.loop,
        )
        keep_budgets(plan.folder, plan.budgets_file)
        meter = SpendMeter(max_usd)
        for result in submitted(build.provider_check):
            meter.add(result.list_price_usd)
        session_plan = _session_plan(root, plan, build, env, codex_auth)

        async def start(_: AgentConfig) -> WorkerSession:
            return HarnessSession(session_plan, run, Path(scratch))

        tally = asyncio.run(
            run_validation(
                opened,
                plan.prompts,
                {agent_config_hash(config): config},
                start=start,
                meter=meter,
                clock=production.clock,
                redact=redactor(secret_values(env)),
                window=concurrency,
                answer_timeout_s=longest_time_limit_s(plan) + ANSWER_MARGIN_S,
                redo=again,
            )
        )
    return HarnessAsked(folder=opened.root, tally=tally, plan=plan)


HARNESS_EVIDENCE = EvidencePolicy(exclude=(NIMBLE,), exclude_only_when_none_left=True)
"""Nimble never checks a harness answer: the comparison is Nimble against WebRouter, and WebRouter can route to it.
An answer that used every other evidence vendor is checked by one of them."""
