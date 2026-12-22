"""One model on one arm over a suite's test questions. ``validate`` stays the two-build comparison."""

import asyncio
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from webench.agent import prompt as agent_prompt
from webench.api.models import Env
from webench.api.runtime import Runtime
from webench.datasets import Suite, load_prompts, load_suite
from webench.errors import ScorerNotConfigured
from webench.hashing import agent_config_hash, validation_run_hash
from webench.models import AgentConfig, Prompt, Record, Response, Verdict
from webench.rules import final_responses, select_prompts, unjudged
from webench.scoring.policy import DEFAULT_POLICY, EvidencePolicy
from webench.scoring.protocol import Scorer
from webench.secrets import redactor
from webench.spend import SpendMeter
from webench.store import RunFolder, folder_name, read_jsonl
from webench.validation.config import SideBuild, load_agent_settings, one_config
from webench.validation.judging import score_owned
from webench.validation.manifest import open_validation
from webench.validation.process import one_arm_workers
from webench.validation.run import StartWorker, ValidationTally, run_validation
from webench.vendors.keys import missing_judge_keys, secret_values

RUNS = Path("runs") / "agent"
SETTINGS = "agent_configs.toml"


class OneArmJudge(Record):
    """How judging one arm finished: how many answers this pass scored, how many of the plan's ok answers still have no
    ok verdict (``judge``'s rule) with the first such error, and why judging stopped if it did."""

    scored: int
    unscored: int = 0
    first_error: str | None = None
    stopped: str | None = None


@dataclass(frozen=True)
class OneArmPlan:
    """The one config, the suite's prompts the folder records, and the test questions it will be asked."""

    config: AgentConfig
    suite: Suite
    suite_prompts: tuple[Prompt, ...]
    prompts: tuple[Prompt, ...]
    requirements: tuple[str, ...]


def plan_one_arm(
    root: Path, *, model: str, arm: str, suite: str, build: SideBuild | None = None, limit: int = 0
) -> OneArmPlan:
    """The config and the test-split questions. No worker, no paid call."""
    settings = load_agent_settings(root / SETTINGS)
    config = one_config(settings, model, arm, build=build)
    loaded = load_suite(suite, root / "data_sets")
    every = tuple(load_prompts(loaded, data_sets=root / "data_sets"))
    tests = select_prompts(every, split="test")
    kept = tuple(tests[:limit] if limit else tests)
    return OneArmPlan(config, loaded, every, kept, tuple(settings.requirements))


def ask_one_arm(
    root: Path,
    plan: OneArmPlan,
    env: Env,
    runtime: Runtime | None = None,
    start: StartWorker | None = None,
    folder: Path | None = None,
) -> tuple[Path, ValidationTally]:
    """Ask ``plan``'s questions of its one config, resuming the folder named for that config. Returns the folder
    and the tally."""
    production = runtime or Runtime()
    run_hash = validation_run_hash(
        plan.suite, agent_prompt.prompt_sha256(), agent_prompt.LOOP_VERSION, plan.requirements
    )
    path = folder or (root / RUNS / folder_name(plan.suite.name, run_hash, plan.config.name))
    opened = open_validation(
        path,
        plan.suite,
        prompts=plan.suite_prompts,
        configs=[plan.config],
        requirements=plan.requirements,
        versions=production.versions(),
        clock=production.clock,
    )
    starter = start or one_arm_workers(root, env, plan.requirements, opened.root / "logs")
    tally = asyncio.run(
        run_validation(
            opened,
            plan.prompts,
            {agent_config_hash(plan.config): plan.config},
            start=starter,
            meter=SpendMeter(None),
            clock=production.clock,
            redact=redactor(secret_values(env)),
        )
    )
    return opened.root, tally


def judge_ready(env: Env, runtime: Runtime | None = None, policy: EvidencePolicy = DEFAULT_POLICY) -> Scorer:
    """The scorer, after its configuration check, so a missing judge key fails before any answer is billed.
    ScorerNotConfigured names every missing key of the judge and its evidence vendors."""
    if missing := missing_judge_keys(env):
        raise ScorerNotConfigured(f"missing {', '.join(missing)}: set it, or pass --answers-only")
    production = runtime or Runtime()
    ready = production.scorer(env, policy)
    ready.check()
    return ready


class AnsweredPlan(Protocol):
    """A plan whose one config's answers are judged: a ``OneArmPlan`` or a harness run's plan."""

    @property
    def config(self) -> AgentConfig: ...

    @property
    def prompts(self) -> tuple[Prompt, ...]: ...


def judge_one_arm(
    folder: Path, plan: AnsweredPlan, env: Env, runtime: Runtime | None = None, scorer: Scorer | None = None
) -> OneArmJudge:
    """Score the plan's unscored ok answers, then count those still without an ok verdict, as ``judge`` does."""
    production = runtime or Runtime()
    judge = scorer or production.scorer(env, DEFAULT_POLICY)
    run = RunFolder(folder)
    config_hash = agent_config_hash(plan.config)
    summary = score_owned(run, plan.prompts, [config_hash], judge, production.clock)
    finals = final_responses(read_jsonl(run.responses, Response))
    ok = {
        finals[key].response_id
        for key in ((prompt.id, config_hash) for prompt in plan.prompts)
        if key in finals and finals[key].status == "ok"
    }
    left = unjudged(read_jsonl(run.verdicts(judge.scorer_version), Verdict), finals, judge.scorer_version, ok)
    return OneArmJudge(
        scored=summary.scored, unscored=len(left.response_ids), first_error=left.first_error, stopped=summary.stopped
    )
