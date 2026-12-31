"""Turn events and quotas into candidates: which event, tool, freshness, difficulty, writer, style and recipe."""

import math
import random
from collections import defaultdict
from dataclasses import dataclass

from question_generation.builds import BuildRecipe
from question_generation.modes import (
    BALANCED_MODES,
    BALANCED_STYLE_PICKS,
    DEFAULT_SEARCH_RECIPE_MIX,
    DIFFICULTY,
    DIFFICULTY_FILL,
    EFFORT_MODES,
    FRESH_SHARE,
    OVERSAMPLE,
    PROBE_RECIPES,
    ROUND1_STYLES,
    ROUND3_STYLES,
    SEARCH_RECIPE_MIX,
)
from question_generation.records import Candidate, Cell, Event
from question_generation.writing import STYLES


@dataclass
class Draw:
    """One quota cell's candidate count and its drawn difficulties, styles and recipes."""

    tool: str
    category: str
    mode: str
    reference_date: str
    n: int
    n_fresh: int
    diffs: list[str]
    styles: list[str]
    recipes: list[str]
    picks: list[str | None]
    """The styles a balanced cell draws from, None for no style."""
    keeps_designs: bool = False
    """A recipe file names the designs, so an event's own one doesn't replace them."""


def draw(tool: str, cat: str, n_keep: int, mode: str, reference_date: str, rng: random.Random) -> Draw:
    """A cell's counts and shuffled difficulties; the random draws happen in the order the original script made them."""
    n = n_keep if mode == "smoke" else math.ceil(n_keep * OVERSAMPLE)
    n_fresh = round(n * FRESH_SHARE[cat])
    diffs = [d for d, share in DIFFICULTY for _ in range(round(n * share))]
    diffs = (diffs + [rng.choice(DIFFICULTY_FILL) for _ in range(n)])[:n]
    styles, recipes = list(STYLES[tool]), ["effort"] * n
    if mode in PROBE_RECIPES:
        diffs, recipes = ["hard"] * n, [PROBE_RECIPES[mode]] * n
    if mode in BALANCED_MODES:
        styles = ROUND3_STYLES[tool]
        if tool == "search" and mode not in PROBE_RECIPES:
            recipes = (SEARCH_RECIPE_MIX.get(mode, DEFAULT_SEARCH_RECIPE_MIX) * n)[:n]
            rng.shuffle(recipes)
    elif mode in EFFORT_MODES:
        n_fresh, diffs, styles = n, ["hard"] * n, ROUND1_STYLES[tool]
    rng.shuffle(diffs)
    picks = BALANCED_STYLE_PICKS.get(mode) or [None, *styles]
    return Draw(tool, cat, mode, reference_date, n, n_fresh, diffs, styles, recipes, picks)


def draw_from_recipe(recipe: BuildRecipe, cat: str, n_keep: int, reference_date: str, rng: random.Random) -> Draw:
    """A cell's counts for a recipe file: its difficulties and designs evenly, each in its own random order."""
    n = math.ceil(n_keep * OVERSAMPLE)
    share = FRESH_SHARE[cat] if recipe.fresh_share is None else recipe.fresh_share
    diffs, designs = (list(recipe.difficulties) * n)[:n], (list(recipe.designs) * n)[:n]
    rng.shuffle(diffs)
    rng.shuffle(designs)
    picks = list(recipe.styles)
    return Draw(
        recipe.tool,
        cat,
        recipe.name,
        reference_date,
        n,
        round(n * share),
        diffs,
        [],
        designs,
        picks,
        keeps_designs=True,
    )


def candidate(
    d: Draw, k: int, freshness: str, writer: str, style: str | None, e: Event, effort: bool, recipe: str | None
) -> Candidate:
    """The k-th candidate of a cell."""
    return {
        "cid": f"{d.tool}:{d.category}:{k}",
        "tool": d.tool,
        "category": d.category,
        "freshness": freshness,
        "difficulty": d.diffs[k],
        "writer_family": writer,
        "method": "benchmark_style" if style else "answer_to_question",
        "style_source": style,
        "reference_date": d.reference_date,
        "event": e,
        "effort_design": effort,
        "round": d.mode,
        "recipe": recipe if d.keeps_designs else e.get("recipe", recipe),
    }


def balanced(d: Draw, order: list[Event], rng: random.Random) -> list[Candidate]:
    """Writer, style, freshness, difficulty and recipe each drawn independently and balanced within the cell.

    A parity-based assignment tied writer to style, so these modes shuffle every factor on its own.
    """
    fresh = ["fresh"] * d.n_fresh + ["evergreen"] * (d.n - d.n_fresh)
    writers = (["anthropic", "openai"] * d.n)[: d.n]
    styles = (d.picks * d.n)[: d.n]
    for xs in (fresh, writers, styles):
        rng.shuffle(xs)
    return [
        candidate(d, k, fresh[k], writers[k], styles[k], order[k % len(order)], True, d.recipes[k]) for k in range(d.n)
    ]


def alternating(d: Draw, order: list[Event], start: int) -> list[Candidate]:
    """Writers alternate across the whole run (from `start`); every other candidate takes the next style in turn."""
    effort = d.mode in EFFORT_MODES
    return [
        candidate(
            d,
            k,
            "fresh" if k < d.n_fresh else "evergreen",
            "anthropic" if (start + k) % 2 == 0 else "openai",
            d.styles[(k // 2) % len(d.styles)] if k % 2 else None,
            order[k % len(order)],
            effort,
            d.recipes[k] if effort else None,
        )
        for k in range(d.n)
    ]


def plan(
    events: list[Event],
    tgt: dict[Cell, int],
    mode: str,
    rng: random.Random,
    reference_date: str,
    recipe: BuildRecipe | None = None,
) -> list[Candidate]:
    """Candidates for every quota cell that has events, oversampled so the checks can drop some."""
    by_cat: defaultdict[str, list[Event]] = defaultdict(list)
    for e in events:
        by_cat[e["category"]].append(e)
    cands: list[Candidate] = []
    for (tool, cat), n_keep in sorted(tgt.items()):
        if not by_cat[cat]:
            continue
        if recipe is not None:
            d = draw_from_recipe(recipe, cat, n_keep, reference_date, rng)
        else:
            d = draw(tool, cat, n_keep, mode, reference_date, rng)
        order = by_cat[cat][:]
        rng.shuffle(order)
        cands += balanced(d, order, rng) if recipe or mode in BALANCED_MODES else alternating(d, order, len(cands))
    return cands
