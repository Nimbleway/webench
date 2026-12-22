"""``webench agent --harness --dry-run``: the checks of a harness plan and the bound on what its run may spend and
take, none of which bills anything or installs the build."""

from pathlib import Path

from pydantic import ValidationError

from webench.api.harness_run import HarnessRunPlan, longest_time_limit_s
from webench.api.models import Check, Env
from webench.errors import BudgetsChanged, NoReferenceAnswers, NotARunFolder
from webench.harness.arms import HarnessArm
from webench.harness.budgets import BUDGETS_FILE
from webench.harness.build_check import any_of, model_keys, server_keys
from webench.harness.providers import key_names_of_installed_build
from webench.models import Record
from webench.vendors.keys import is_set, missing_keys

BUDGET_ERRORS = (NoReferenceAnswers, NotARunFolder, BudgetsChanged, OSError, ValidationError)  # a budget file too
"""What ``plan_harness`` raises when the budget options can't set the run's budgets."""


class HarnessBound(Record):
    """What the dry run bounds: the questions' web budgets in all (None: the arm has no cost budget) and the longest
    time limit."""

    web_budget_usd: float | None
    longest_time_limit_s: float


def harness_checks(plan: HarnessRunPlan, env: Env, *, codex_auth: Path | None) -> list[Check]:
    """The dry run's checks: the CLI and its version, the model key (or a Codex login), the server's key (for a
    WebRouter arm, any key webench's own WebRouter names: the run reads its build's), and where the plan's budgets
    came from."""
    assert plan.config.harness is not None  # plan_harness made it a harness config
    return [
        Check(name="cli", ok=True, detail=plan.config.harness.cli_version),
        _model_key_check(plan.arm, env, codex_auth),
        _server_key_check(server_keys(plan.arm, plan.settings, tuple(key_names_of_installed_build())), env),
        _budgets_check(plan),
    ]


def _model_key_check(arm: HarnessArm, env: Env, codex_auth: Path | None) -> Check:
    if not (names := model_keys(arm, codex_auth)):
        return Check(name="model key", ok=True, detail=f"Codex login {codex_auth}")
    if not is_set(names[0], env):
        login = " or pass --codex-auth" if arm.harness == "codex" else ""
        return Check(name="model key", ok=False, detail=f"set {names[0]}{login}")
    return Check(name="model key", ok=True, detail=names[0])


def _server_key_check(names: tuple[str, ...], env: Env) -> Check:
    if missing := missing_keys([any_of(names)], env):
        return Check(name="server key", ok=False, detail=f"set {missing[0]}")
    return Check(name="server key", ok=True, detail=", ".join(name for name in names if is_set(name, env)))


def _budgets_check(plan: HarnessRunPlan) -> Check:
    if plan.budgets_file is None:
        return Check(name="budgets", ok=True, detail="none")
    if (kept := plan.folder / BUDGETS_FILE).exists():
        return Check(name="budgets", ok=True, detail=f"kept in {kept}")
    return Check(name="budgets", ok=True, detail=f"from {plan.budgets_file.source}")


def harness_bound(plan: HarnessRunPlan) -> HarnessBound:
    """The bound on the plan's questions by the budgets its run asks with."""
    return HarnessBound(
        web_budget_usd=None
        if plan.arm.cost_budget == "none"
        else sum(b.cost_usd or 0.0 for b in plan.budgets.values()),
        longest_time_limit_s=longest_time_limit_s(plan),
    )
