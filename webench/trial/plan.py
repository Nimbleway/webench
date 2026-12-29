"""What a trial will ask: its sides as agent configs, its questions in blocks, its rule and its folder, and the record
of it all that a later run of the same file has to agree with."""

import itertools
import random
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Literal, get_args

from webench.change.rule import ChangeRule, load_rule
from webench.datasets import Suite, load_prompts, load_suite
from webench.errors import InvalidExperiment, TrialChanged
from webench.explain.run_folders import QUALITY
from webench.harness.arms import HarnessArm
from webench.harness.plan import cli_version, harness_config, setup_of
from webench.harness.settings import HARNESS_SETTINGS, HarnessSettings, load_harness_settings, with_setup
from webench.hashing import agent_config_hash
from webench.models import AgentConfig, Harness, Prompt, Record
from webench.rules import select_prompts
from webench.store import atomic_write, read_json_record
from webench.trial.experiment import Experiment, Measure, Side, load_experiment
from webench.validation.config import SideBuild

TRIALS = Path("runs") / "try"
TRIAL_FILE = "trial.json"
FEWEST_QUESTIONS = 2  # no rule gives a verdict on fewer


class PlannedSide(Record):
    """One side as it will be asked: how its server is started, and one agent config for each model, by hash."""

    side: Side
    arm: HarnessArm
    settings: HarnessSettings
    configs: dict[str, AgentConfig]


class TrialPlan(Record):
    experiment: Experiment
    rule: ChangeRule
    suite: Suite
    prompts: tuple[Prompt, ...]
    blocks: tuple[tuple[Prompt, ...], ...]  # of one pass
    sides: tuple[PlannedSide, ...]  # today first
    folder: Path
    first_blocks: int = 0  # how many of ``blocks`` hold the first set of a trial with a ``stop``; 0 without one

    @property
    def first_questions(self) -> frozenset[str]:
        """The ids of the first set; none without a ``stop``."""
        return frozenset(prompt.id for block in self.blocks[: self.first_blocks] for prompt in block)


class TrialRecord(Record):
    """``trial.json``: what a trial was begun with."""

    schema_version: Literal[1] = 1
    experiment: Experiment
    rule: ChangeRule
    questions: tuple[str, ...]  # the sha256 of every file of the suite: they decide which questions there are
    blocks: tuple[tuple[str, ...], ...]
    sides: dict[str, dict[str, AgentConfig]]  # by side and model


def _refuse_rule(path: Path, experiment: Experiment, rule: ChangeRule) -> None:
    """InvalidExperiment when the rule asks for what no trial reports, or can't say anything about a change."""
    found = []
    if rule.contrasts:
        found.append("contrasts: a trial compares every change with today's version, so its rule names none")
    if unknown := [name for name in rule.measures if name not in get_args(Measure)]:
        found.append(f"measures: a trial reports no {', '.join(unknown)}, only {', '.join(get_args(Measure))}")
    if unknown := [name for name in rule.floors if name != QUALITY.name]:
        found.append(f"floors: {', '.join(unknown)} can't have one in a trial, only {QUALITY.name} can")
    if (too_few := rule.too_few_swaps(len(rule.measures) * len(experiment.changes))) is not None:
        found.append(too_few)
    if experiment.choose_by is not None and experiment.choose_by not in rule.measures:
        found.append(f"measures: choose_by is {experiment.choose_by}, which isn't one of them")
    if idle := [change.name for change in experiment.changes if not set(rule.measures) & set(change.best_gain)]:
        found.append(f"measures: {', '.join(idle)} has a best_gain in none of them, so it could never be kept")
    if found:
        raise InvalidExperiment(f"{path} and its rule {experiment.rule} don't fit: {'; '.join(found)}")


def _questions(path: Path, experiment: Experiment, tests: Sequence[Prompt]) -> tuple[Prompt, ...]:
    if unknown := sorted(set(experiment.ids) - {prompt.id for prompt in tests}):
        raise InvalidExperiment(f"{path}: {experiment.suite} has no test question {', '.join(unknown)}; fix ids")
    chosen = select_prompts(tests, ids=experiment.ids or None, limit=experiment.limit or None)
    if len(chosen) < FEWEST_QUESTIONS:
        raise InvalidExperiment(
            f"{path}: {len(chosen)} test questions of {experiment.suite} are left to ask, and a verdict needs at "
            f"least {FEWEST_QUESTIONS}: name more, or another suite"
        )
    if experiment.stop is not None and experiment.stop.after >= len(chosen):
        raise InvalidExperiment(
            f"{path}: stop.after is {experiment.stop.after}, and the trial asks {len(chosen)} questions, so none is "
            "left to ask after it: make it smaller, or ask more questions"
        )
    return tuple(chosen)


def _planned(side: Side, experiment: Experiment, settings: HarnessSettings, version: str) -> PlannedSide:
    arm = HarnessArm(harness=experiment.harness, server=side.server)
    own = with_setup(settings, setup_of(arm, side.server_setup))
    build = SideBuild(webrouter=side.webrouter, release=side.release)
    configs = [
        harness_config(own, model, arm, build, version).model_copy(update={"name": side.name})
        for model in experiment.models
    ]
    return PlannedSide(
        side=side, arm=arm, settings=own, configs={agent_config_hash(config): config for config in configs}
    )


def _refuse_equal(path: Path, sides: Iterable[PlannedSide]) -> None:
    name_of: dict[str, str] = {}
    for planned in sides:
        for config_hash in planned.configs:
            if config_hash in name_of:
                raise InvalidExperiment(
                    f"{path}: {name_of[config_hash]} and {planned.side.name} would start the same thing; "
                    "change one of them, or leave it out"
                )
            name_of[config_hash] = planned.side.name


def _blocks(prompts: Iterable[Prompt], at_once: int, seed: int) -> tuple[tuple[Prompt, ...], ...]:
    """The questions in an order drawn by ``seed``. Each kind's questions are shuffled and spread evenly from the
    first block to the last, so that any stretch of blocks holds about its share of each kind."""
    rng = random.Random(seed)
    kinds: dict[str, list[Prompt]] = {}
    for prompt in prompts:
        kinds.setdefault(prompt.vertical, []).append(prompt)
    places: list[tuple[float, Prompt]] = []
    for of_kind in kinds.values():
        rng.shuffle(of_kind)
        places += [((n + rng.random()) / len(of_kind), prompt) for n, prompt in enumerate(of_kind)]
    order = [prompt for _, prompt in sorted(places, key=lambda place: place[0])]
    return tuple(itertools.batched(order, at_once))


def _record(plan: TrialPlan) -> TrialRecord:
    suite = plan.suite
    return TrialRecord(
        experiment=plan.experiment,
        rule=plan.rule,
        questions=tuple(file.sha256 for file in (*suite.files, *([suite.ids_file] if suite.ids_file else []))),
        blocks=tuple(tuple(prompt.id for prompt in block) for block in plan.blocks),
        sides={
            planned.side.name: {config.model: config for config in planned.configs.values()} for planned in plan.sides
        },
    )


def _changed(begun: object, now: object, where: str) -> list[str]:
    """The dotted names of what differs between two dumps."""
    if begun == now:
        return []
    if not isinstance(begun, dict) or not isinstance(now, dict):
        return [where]
    return [
        name
        for key in {**begun, **now}
        for name in _changed(begun.get(key), now.get(key), f"{where}.{key}" if where else key)
    ]


def _refuse_changed(folder: Path, now: TrialRecord) -> None:
    begun = read_json_record(folder / TRIAL_FILE, TrialRecord)
    if begun is None:
        return
    before, after = (record.model_dump(mode="json", exclude={"experiment": {"max_usd"}}) for record in (begun, now))
    if changed := _changed(before, after, ""):
        raise TrialChanged(
            f"{folder} holds a trial that was begun otherwise. What changed since: {', '.join(changed)}. Undo that, "
            "or give the changed trial a file of its own"
        )


def begin_trial(plan: TrialPlan) -> None:
    """Writes the record of the trial into its folder. TrialChanged when the folder holds another one."""
    record = _record(plan)
    _refuse_changed(plan.folder, record)
    atomic_write(plan.folder / TRIAL_FILE, record.model_dump_json(indent=2).encode() + b"\n")


def plan_trial(root: Path, path: Path, *, version: Callable[[Harness], str] = cli_version) -> TrialPlan:
    """The trial that ``path`` describes, writing nothing. InvalidExperiment when it could show nothing, TrialChanged
    when its folder was begun with something else."""
    experiment = load_experiment(path)
    rule = load_rule(root / experiment.rule)
    _refuse_rule(path, experiment, rule)
    data_sets = root / "data_sets"
    suite = load_suite(experiment.suite, data_sets)
    prompts = _questions(path, experiment, load_prompts(suite, split="test", data_sets=data_sets))
    settings, installed = load_harness_settings(root / HARNESS_SETTINGS), version(experiment.harness)
    sides = tuple(_planned(side, experiment, settings, installed) for side in (experiment.today, *experiment.changes))
    _refuse_equal(path, sides)
    first_set = experiment.stop.after if experiment.stop else 0
    first_blocks, other_blocks = (
        _blocks(of_set, experiment.at_once, experiment.seed) for of_set in (prompts[:first_set], prompts[first_set:])
    )
    plan = TrialPlan(
        experiment=experiment,
        rule=rule.model_copy(update={"min_questions": len(prompts)}),
        suite=suite,
        prompts=prompts,
        blocks=(*first_blocks, *other_blocks),
        sides=sides,
        folder=root / TRIALS / path.name.removesuffix(".toml"),
        first_blocks=len(first_blocks),
    )
    _refuse_changed(plan.folder, _record(plan))
    return plan
