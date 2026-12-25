"""``webench validate`` with the production outside world: worker processes, the web-evals judge, the system clock.

Built here, beside ``Runtime``, so ``validation`` never imports ``api``: the validation package takes its runtime as a
parameter, and only the CLI's facade knows which one is real.
"""

import os
import sys
from pathlib import Path

from webench.agent.models import missing_model_keys
from webench.api.models import Env
from webench.api.runtime import Runtime
from webench.parity.check import UvProbe
from webench.validation.candidate_build import BuildPorts
from webench.validation.commands import ValidateOutcome, ValidatePlan, ValidationRuntime
from webench.validation.commands import plan_validation as plan_stage
from webench.validation.commands import validate as validate_stage
from webench.validation.process import process_workers
from webench.validation.pypi import PyPI
from webench.validation.replay_command import SRC, ReplayOutcome, ReplayRequest, ReplayRuntime, replay_stage
from webench.validation.replay_planner import planner_env
from webench.validation.setup import CandidateInputs, Sides, ValidateRequest, check_inputs, sides_of
from webench.validation.wheels import UvWheels


def validation_runtime(runtime: Runtime | None = None) -> ValidationRuntime:
    """The production runtime: ``runtime``'s scorer, clock and versions (``Runtime()``'s by default), a worker
    process per agent config, and the baseline from PyPI with the candidate built by uv."""
    production = runtime or Runtime()
    return ValidationRuntime(
        start=process_workers,
        scorer=production.scorer,
        clock=production.clock,
        versions=production.versions,
        builds=BuildPorts(baseline=PyPI(), wheels=UvWheels()),
        probe=lambda root: UvProbe(root, os.environ),
        note=lambda line: print(line, file=sys.stderr),
        missing_model_keys=missing_model_keys,
    )


def candidate_sides(request: CandidateInputs) -> Sides:
    """A candidate built, or its checkout checked, as ``validate`` does: what ``agent --harness`` installs."""
    check_inputs(request)
    return sides_of(request, BuildPorts(baseline=PyPI(), wheels=UvWheels()))


def plan_validation(root: Path, request: ValidateRequest, runtime: ValidationRuntime | None = None) -> ValidatePlan:
    """What one validation stage would ask and cost (``validation.commands.plan_validation``); it fetches the
    baseline and builds the candidate, but makes no paid call."""
    return plan_stage(root, request, runtime or validation_runtime())


def validate(
    root: Path, request: ValidateRequest, env: Env, runtime: ValidationRuntime | None = None
) -> ValidateOutcome:
    """Run one validation stage (``validation.commands.validate``) against the outside world."""
    return validate_stage(root, request, env, runtime or validation_runtime())


def replay(root: Path, request: ReplayRequest, env: Env, runtime: ReplayRuntime | None = None) -> ReplayOutcome:
    """The free replay stage (``validation.replay_command``): the baseline from PyPI, the candidate built by uv, and
    each side planning in its own environment."""
    return replay_stage(
        root,
        request,
        env,
        runtime
        or ReplayRuntime(builds=BuildPorts(baseline=PyPI(), wheels=UvWheels(replay_env=planner_env(env, src=SRC)))),
    )
