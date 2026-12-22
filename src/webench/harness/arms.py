"""A harness arm: which coding agent answers, the one MCP server it reaches the web through, and the budgets it
answers under. Every behaviour follows from these fields, never from an arm's name."""

from webench.harness.settings import HarnessSettings
from webench.models import CostBudget, Harness, Record, Server, TimeBudget

NIMBLE = "nimble"
"""Nimble's provider name: the one the webrouter-nimble-only arm's router may pick, the one a web call names in
``served_by`` when Nimble served it, and the evidence vendor that never checks a harness answer."""


class HarnessArm(Record):
    harness: Harness
    server: Server
    cost_budget: CostBudget = "none"
    time_budget: TimeBudget = "none"


class QuestionBudget(Record):
    """One question's budgets: web spend in USD and wall-clock seconds. None where the arm has none."""

    cost_usd: float | None = None
    time_s: float | None = None


def harness_prompt(arm: HarnessArm, question: str, budget: QuestionBudget, settings: HarnessSettings) -> str:
    """What the agent is asked: the prompt, the safety line, and the budgets the arm tells."""
    wording = settings.wording
    prompt = wording.prompt.format(q=question) + "\n\n" + wording.safety
    if arm.cost_budget == "told":
        prompt += "\n\n" + wording.budget_told.format(b=budget.cost_usd)
    if arm.time_budget == "told" and budget.time_s is not None:
        prompt += " " + wording.time_told.format(t=budget.time_s, cap=settings.time_cap_x * budget.time_s)
    return prompt


def time_limit_s(budget: QuestionBudget, settings: HarnessSettings) -> float:
    """When the run is stopped: ``time_cap_x`` times its time budget, else ``timeout_s``."""
    if budget.time_s is None:
        return settings.timeout_s
    return settings.time_cap_x * budget.time_s
