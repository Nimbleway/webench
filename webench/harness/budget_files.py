"""A harness run folder's ``budgets.json``: set once from the command's budget sources, then read back by every
resume, which is refused when the command now gives another source, seed or question."""

from collections.abc import Sequence
from pathlib import Path

from webench.errors import BudgetsChanged
from webench.harness.arms import HarnessArm, QuestionBudget
from webench.harness.budgets import (
    BUDGETS_FILE,
    BudgetsFile,
    BudgetSources,
    Typical,
    cost_budgets,
    cost_seed,
    source_name,
    time_budgets,
    time_seed,
)
from webench.harness.settings import HarnessSettings
from webench.models import Prompt
from webench.store import atomic_write


def _missing(stored: BudgetsFile, prompts: Sequence[Prompt], arm: HarnessArm) -> list[str]:
    if missing := sorted(p.id for p in prompts if p.id not in stored.budgets):
        return [f"they have no budget for {', '.join(missing)}"]
    kinds = (("cost", arm.cost_budget, "cost_usd"), ("time", arm.time_budget, "time_s"))
    return [
        f"they have no {kind} budget for {', '.join(lacking)}"
        for kind, setting, field in kinds
        if setting != "none"
        and (lacking := sorted(p.id for p in prompts if getattr(stored.budgets[p.id], field) is None))
    ]


def _refuse(path: Path, changes: list[str]) -> None:
    if changes:
        raise BudgetsChanged(
            f"{path}: {'; '.join(changes)}. Start a new run with another --name, or resume with the original "
            "reference, budget files and settings"
        )


def _resolved(
    path: Path,
    prompts: Sequence[Prompt],
    over: Sequence[Prompt],
    arm: HarnessArm,
    sources: BudgetSources,
    settings: HarnessSettings,
) -> BudgetsFile:
    """The budgets of every question in ``over``: each kind the arm has, and the other kind too when the command
    gives a source for that kind alone (its budget file, or ``--time-budgets-from``), as the original harness kept
    both, where that source has the question. ``--budgets-from`` serves only the kinds the arm has. BudgetsChanged
    when one of ``prompts`` lacks a kind the arm has. Writes nothing."""
    cost_given = arm.cost_budget != "none" or sources.cost_file is not None
    time_given = arm.time_budget != "none" or sources.time_file is not None or sources.time_reference is not None
    cost = cost_budgets(path, over, sources, settings) if cost_given else None
    time = time_budgets(path, over, sources, settings) if time_given else None
    needed = [
        kind.budgets
        for kind, setting in ((cost, arm.cost_budget), (time, arm.time_budget))
        if kind is not None and setting != "none"
    ]
    stored = BudgetsFile(
        source=source_name(sources),
        reference_ids=sources.reference_ids,
        cost_seed=settings.budgets.cost.seed if cost is None else cost.seed,
        time_seed=settings.budgets.time.seed if time is None else time.seed,
        typical=Typical(
            cost_usd=None if cost is None else cost.typical,
            time_s=None if time is None else time.typical,
            answers=None if cost is None else cost.answers,
        ),
        budgets={
            p.id: QuestionBudget(
                cost_usd=None if cost is None else cost.budgets.get(p.id),
                time_s=None if time is None else time.budgets.get(p.id),
            )
            for p in over
            if all(p.id in budgets for budgets in needed)
        },
    )
    _refuse(path, _missing(stored, prompts, arm))
    return stored


def _kept(
    path: Path, prompts: Sequence[Prompt], arm: HarnessArm, sources: BudgetSources, settings: HarnessSettings
) -> BudgetsFile:
    """The budgets in ``path``. BudgetsChanged when the command now gives another source, seed, question or
    ``--budgets-ids``; a kind's seed is compared only when the command gives that kind's budget file or reference, and
    the ids only when it gives them."""
    stored = BudgetsFile.model_validate_json(path.read_text())
    changes = []
    given = (sources.reference, sources.time_reference, sources.cost_file, sources.time_file)
    if any(given) and (source := source_name(sources)) != stored.source:
        changes.append(f"they came from {stored.source}, not {source}")
    seeds = (
        ("cost", stored.cost_seed, cost_seed(sources, settings)),
        ("time", stored.time_seed, time_seed(sources, settings)),
    )
    changes += [f"the {kind} seed was {was}, not {now}" for kind, was, now in seeds if now is not None and now != was]
    if (ids := sources.reference_ids) is not None and sorted(ids) != sorted(stored.reference_ids or ()):
        counted = "every reference answer" if stored.reference_ids is None else ", ".join(stored.reference_ids)
        changes.append(f"the cost typical counted {counted}, not {', '.join(ids)}")
    _refuse(path, changes + _missing(stored, prompts, arm))
    return stored


def resolve_budgets(
    folder: Path,
    prompts: Sequence[Prompt],
    arm: HarnessArm,
    sources: BudgetSources,
    settings: HarnessSettings,
    *,
    draw_over: Sequence[Prompt] | None = None,
) -> BudgetsFile | None:
    """A run's budgets, writing nothing (``keep_budgets`` writes them): None for an arm with no budget;
    ``folder/budgets.json`` read back when it exists (BudgetsChanged when the source, a seed or a question differs
    from it); else each kind the arm has set for every question of ``draw_over`` (default ``prompts``) from its budget
    file as it is, or drawn from a reference's typical value. NoReferenceAnswers when a kind the arm has has no
    source."""
    if arm.cost_budget == "none" and arm.time_budget == "none":
        return None
    path = folder / BUDGETS_FILE
    if path.exists():
        return _kept(path, prompts, arm, sources, settings)
    return _resolved(path, prompts, prompts if draw_over is None else draw_over, arm, sources, settings)


def keep_budgets(folder: Path, stored: BudgetsFile | None) -> None:
    """Write ``stored`` (``resolve_budgets``) to ``folder/budgets.json``, which every resume then reads back; nothing
    when the arm has no budget or the folder already keeps them. Call it only once the run is about to ask, so a
    refused first attempt pins no draw."""
    path = folder / BUDGETS_FILE
    if stored is not None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(path, stored.model_dump_json(indent=2).encode("utf-8") + b"\n")


def arm_budgets(stored: BudgetsFile, prompts: Sequence[Prompt], arm: HarnessArm) -> dict[str, QuestionBudget]:
    """Each prompt's budgets in ``stored`` of the kinds ``arm`` has."""
    return {
        p.id: QuestionBudget(
            cost_usd=stored.budgets[p.id].cost_usd if arm.cost_budget != "none" else None,
            time_s=stored.budgets[p.id].time_s if arm.time_budget == "told" else None,
        )
        for p in prompts
    }
