"""Merge settings for named question sets (`recipes.toml`)."""

import tomllib
from dataclasses import dataclass
from functools import cache
from importlib.resources import files
from types import MappingProxyType
from typing import Literal, cast

RECIPES_FILE = "recipes.toml"
OVERLAP_MODES = ("fail", "drop")
STEP_FIELDS = MappingProxyType({"per_tool": int, "seed": int, "split": str})
"""Each merge-step field and the TOML type it must have (read-only)."""


class RecipeError(ValueError):
    """A recipe in recipes.toml is malformed; the message names the recipe and what is wrong."""


@dataclass(frozen=True)
class MergeStep:
    """The seeded draw: N per tool, its seed, and the split name each row gets."""

    per_tool: int
    seed: int
    split: str


@dataclass(frozen=True)
class Recipe:
    """The merge options a command can apply."""

    merge: MergeStep | None
    overlap: Literal["fail", "drop"]


@cache
def load() -> dict[str, Recipe]:
    """Every recipe by name."""
    return parse(files("question_generation").joinpath(RECIPES_FILE).read_text())


def parse(text: str) -> dict[str, Recipe]:
    """Recipes from TOML text. Refused with RecipeError, naming the recipe: a value that is not a table,
    an unknown key, a wrong type, a quota below 1, an unknown overlap mode."""
    return {name: recipe(name, table) for name, table in tomllib.loads(text).items()}


def recipe(name: str, table: object) -> Recipe:
    """One recipe table, checked."""
    if not isinstance(table, dict):
        raise RecipeError(f"recipe {name!r}: must be a table, not {table!r}")
    if unknown := set(table) - {"merge", "overlap"}:
        raise RecipeError(f"recipe {name!r}: unknown keys {sorted(unknown)}")
    mode = table.get("overlap", "fail")
    if mode not in OVERLAP_MODES:
        raise RecipeError(f"recipe {name!r}: overlap must be one of {OVERLAP_MODES}, not {mode!r}")
    step = table.get("merge")
    return Recipe(merge_step(name, step) if step is not None else None, cast(Literal["fail", "drop"], mode))


def merge_step(name: str, step: object) -> MergeStep:
    """A recipe's merge table: exactly STEP_FIELDS, each of its type (a TOML boolean is not an int); per_tool >= 1."""
    if not isinstance(step, dict) or set(step) != set(STEP_FIELDS):
        keys = sorted(step) if isinstance(step, dict) else step
        raise RecipeError(f"recipe {name!r}: merge must have exactly {sorted(STEP_FIELDS)}, not {keys}")
    for field, kind in STEP_FIELDS.items():
        if not isinstance(step[field], kind) or isinstance(step[field], bool):
            raise RecipeError(f"recipe {name!r}: merge {field} must be {kind.__name__}, not {step[field]!r}")
    if step["per_tool"] < 1:
        raise RecipeError(f"recipe {name!r}: merge per_tool must be at least 1, not {step['per_tool']}")
    return MergeStep(**step)


def get(name: str) -> Recipe:
    """One recipe; an unknown name lists the known ones."""
    recipes = load()
    if name not in recipes:
        raise KeyError(f"no recipe {name!r}; known: {', '.join(sorted(recipes))}")
    return recipes[name]
