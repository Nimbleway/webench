"""Per-question budgets of each kind, cost or time: from a budget file as it is or drawn from a reference run's typical
value. A draw gives each question the typical value times 2^u, u evenly spaced within its tool and shuffled with a
fixed seed. The draw never looks at a question's tool to set its level; tools only balance the spread. How a run folder
sets and keeps them in ``budgets.json`` is ``webench.harness.budget_files``."""

import random
import statistics
from collections.abc import Callable, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from webench.errors import NoReferenceAnswers
from webench.harness.answer import ISOLATION
from webench.harness.arms import QuestionBudget
from webench.harness.settings import DrawSettings, HarnessSettings
from webench.models import HarnessSetup, Prompt, Record, Response
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.validation.manifest import read_validation
from webench.validation.records import EMPTY_ANSWER

BUDGETS_FILE = "budgets.json"


def draw(questions: Sequence[tuple[str, str]], typical: float, settings: DrawSettings) -> dict[str, float]:
    """``{question id: budget}`` for ``questions`` given as ``(id, tool)`` pairs, in any order."""
    if not questions:
        return {}
    rng = random.Random(settings.seed)
    ids_by_tool: dict[str, list[str]] = {}
    for question_id, tool in sorted(questions):
        ids_by_tool.setdefault(tool, []).append(question_id)
    multipliers: dict[str, float] = {}
    span = settings.u_high - settings.u_low
    for tool in sorted(ids_by_tool):
        ids = ids_by_tool[tool]
        us = [settings.u_low + span * (i + 0.5) / len(ids) for i in range(len(ids))]
        rng.shuffle(us)
        multipliers.update({question_id: 2.0**u for question_id, u in zip(ids, us, strict=True)})
    if not settings.scale_to_mean:
        return {question_id: round(typical * m, settings.decimals) for question_id, m in multipliers.items()}
    scale = len(multipliers) / sum(multipliers.values())
    # Bit-for-bit parity with the original harness's files: keep this summation order and typical * m * scale.
    return {question_id: round(typical * m * scale, settings.decimals) for question_id, m in multipliers.items()}


class Typical(Record):
    """A reference run's typical web spend per answer (mean) and wall time (median), and how many answers gave the
    spend (None when it came from a budget file). A kind is None when the run's arm has none and nothing gave it."""

    cost_usd: float | None
    time_s: float | None
    answers: int | None


class BudgetsFile(Record):
    """``budgets.json`` in a harness run folder: where the budgets came from and each question's."""

    source: str  # the reference run folder, or where each kind of budget came from
    cost_seed: int
    time_seed: int
    typical: Typical
    budgets: dict[str, QuestionBudget]
    reference_ids: tuple[str, ...] | None = None  # the questions the cost typical counted; None: all, or not recorded


class BudgetSources(Record):
    """Where a run's budgets come from: the reference run folders (the time typical's when it isn't the cost one's),
    the questions the cost typical counts (all when None), and budget files imported as they are."""

    reference: Path | None = None
    time_reference: Path | None = None
    reference_ids: tuple[str, ...] | None = None
    cost_file: Path | None = None
    time_file: Path | None = None


class _BudgetFile(BaseModel):
    """An earlier research harness's budget file. Its other keys (``from_runs``, ``source``) differ from file to file
    and aren't read."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    seed: int
    budgets: dict[str, float]


class _CostFile(_BudgetFile):
    typical: float = Field(validation_alias="typical_usd")


class _TimeFile(_BudgetFile):
    typical: float = Field(validation_alias="typical_s")


class KindBudgets(Record):
    """One kind of budget, cost or time, as a run gets it: its typical value, seed, each question's value, and how
    many reference answers gave the typical value (None when it was imported or is a time)."""

    typical: float
    seed: int
    budgets: dict[str, float]
    answers: int | None = None


def web_cost_usd(response: Response) -> float:
    """An answer's web spend: its web calls' known costs, an unknown one counted 0."""
    return sum(step.cost_usd or 0.0 for step in response.steps if step.kind == "web_call")


def model_seconds(response: Response) -> float:
    """An answer's time in model turns, what a time budget measures."""
    return sum(step.latency_s for step in response.steps if step.kind == "model_turn")


def _harness_finals(reference: Path, counted: Callable[[HarnessSetup], bool]) -> list[Response]:
    """The final responses, whatever their status, of the reference run's harness configs ``counted`` accepts."""
    folder = RunFolder(reference)
    hashes = {
        config_hash
        for config_hash, config in read_validation(folder).agent_configs.items()
        if config.harness is not None and counted(config.harness)
    }
    finals = final_responses(read_jsonl(folder.responses, Response))
    return [response for (_, config_hash), response in finals.items() if config_hash in hashes]


def _no_budget_nimble(setup: HarnessSetup) -> bool:
    return setup.server == "nimble-mcp" and setup.cost_budget == "none" and setup.time_budget == "none"


def _cost_told_nimble(setup: HarnessSetup) -> bool:
    return setup.server == "nimble-mcp" and setup.cost_budget == "told" and setup.time_budget == "none"


def _counts_for_cost(response: Response) -> bool:
    """Whether the cost typical counts this answer: an ok one, or one that failed only for being empty or for reaching
    past its server, as the original harness counted them."""
    if response.status == "ok":
        return True
    error = response.error or ""
    return response.status == "vendor_error" and (error == EMPTY_ANSWER or error.startswith(ISOLATION))


def _web_costs(reference: Path, reference_ids: Sequence[str] | None) -> list[float]:
    """The web spend of each final answer of the reference's no-budget ``nimble-mcp`` config that
    ``_counts_for_cost`` (only ``reference_ids`` when given), for the cost typical. NoReferenceAnswers when there is
    none."""
    answers = [
        response
        for response in _harness_finals(reference, _no_budget_nimble)
        if _counts_for_cost(response) and (reference_ids is None or response.prompt_id in reference_ids)
    ]
    if not answers:
        raise NoReferenceAnswers(
            f"{reference} has no counted answers of a no-budget nimble-mcp harness config; pass a reference run that "
            "answered with one"
        )
    return [web_cost_usd(answer) for answer in answers]


def _typical_time(reference: Path) -> float:
    """The median model-turn time over every final answer of the reference's cost-told ``nimble-mcp`` config, else of
    its no-budget one. NoReferenceAnswers when it has neither."""
    answers = _harness_finals(reference, _cost_told_nimble) or _harness_finals(reference, _no_budget_nimble)
    if not answers:
        raise NoReferenceAnswers(
            f"{reference} has no answers of a cost-told or no-budget nimble-mcp harness config to time; pass a "
            "reference run that answered with one"
        )
    return statistics.median([model_seconds(answer) for answer in answers])


def _imported(path: Path, kind: type[_CostFile] | type[_TimeFile]) -> KindBudgets:
    budgets = kind.model_validate_json(path.read_text())
    return KindBudgets(typical=budgets.typical, seed=budgets.seed, budgets=budgets.budgets)


def _pairs(prompts: Sequence[Prompt]) -> list[tuple[str, str]]:
    return [(p.id, p.vertical) for p in prompts]


def cost_budgets(path: Path, over: Sequence[Prompt], sources: BudgetSources, settings: HarnessSettings) -> KindBudgets:
    if sources.cost_file is not None:
        return _imported(sources.cost_file, _CostFile)
    if sources.reference is None:
        raise NoReferenceAnswers(
            f"{path} doesn't exist yet: pass --budgets-from <reference run folder> to draw the budgets, or "
            "--cost-budgets-file"
        )
    costs = _web_costs(sources.reference, sources.reference_ids)
    typical = statistics.mean(costs)
    drawn = draw(_pairs(over), typical, settings.budgets.cost)
    return KindBudgets(typical=typical, seed=settings.budgets.cost.seed, budgets=drawn, answers=len(costs))


def time_budgets(path: Path, over: Sequence[Prompt], sources: BudgetSources, settings: HarnessSettings) -> KindBudgets:
    if sources.time_file is not None:
        return _imported(sources.time_file, _TimeFile)
    reference = sources.time_reference or sources.reference
    if reference is None:
        raise NoReferenceAnswers(
            f"{path} doesn't exist yet: pass --budgets-from or --time-budgets-from <reference run folder>, or "
            "--time-budgets-file"
        )
    typical = _typical_time(reference)
    drawn = draw(_pairs(over), typical, settings.budgets.time)
    return KindBudgets(typical=typical, seed=settings.budgets.time.seed, budgets=drawn)


def source_name(sources: BudgetSources) -> str:
    """Where the cost and time budgets come from: one folder when both come from it."""
    cost = sources.cost_file or sources.reference
    time = sources.time_file or sources.time_reference or sources.reference
    cost_name, time_name = (str(path.resolve()) if path else "nothing" for path in (cost, time))
    return cost_name if cost_name == time_name else f"cost from {cost_name}; time from {time_name}"


def cost_seed(sources: BudgetSources, settings: HarnessSettings) -> int | None:
    """The seed of the cost budgets the command gives: its budget file's, else the draw's when it gives a reference;
    None when it gives neither, as a plain resume does."""
    if sources.cost_file is not None:
        return _imported(sources.cost_file, _CostFile).seed
    return None if sources.reference is None else settings.budgets.cost.seed


def time_seed(sources: BudgetSources, settings: HarnessSettings) -> int | None:
    """The seed of the time budgets the command gives, as ``cost_seed`` decides it for the cost."""
    if sources.time_file is not None:
        return _imported(sources.time_file, _TimeFile).seed
    return None if (sources.time_reference or sources.reference) is None else settings.budgets.time.seed
