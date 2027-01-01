"""A build recipe: one TOML file that says what a build asks, from which feeds and in what way.

A new idea for questions is then a file, not code. The build copies the file into its run folder, so its questions can
be traced to it.
"""

import tomllib
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from question_generation import deep_feeds, feeds
from question_generation.feeds import Feed
from question_generation.modes import CATEGORIES, TOOLS
from question_generation.recipes import RecipeError
from question_generation.writing import RECIPE_BLOCKS, STYLES

NO_STYLE = "none"
"""A question in no public benchmark's style, as a recipe file writes it."""
DIFFICULTIES = ("easy", "medium", "hard")
DESIGNS = ("effort", *RECIPE_BLOCKS)
"""The writing designs that come with the package; a file adds its own under [own_designs]."""
KEYS = MappingProxyType(
    {
        "tool": str,
        "categories": list,
        "kept_per_category": int,
        "designs": list,
        "own_designs": dict,
        "feeds": list,
        "styles": list,
        "difficulties": list,
        "fresh_share": float,
    }
)
"""Each key of a recipe file and its TOML type."""
REQUIRED = ("tool", "categories", "kept_per_category", "designs")


@dataclass(frozen=True)
class BuildRecipe:
    """What one build asks. A list's values are drawn evenly within each category; naming one twice doubles it."""

    name: str
    text: str
    """The file as it was read."""
    tool: str
    categories: tuple[str, ...]
    kept_per_category: int
    designs: tuple[str, ...]
    """What makes the question hard to answer: a name in ``DESIGNS`` or one of the file's own."""
    own_designs: MappingProxyType[str, str]
    """The file's own designs: name -> the lines the writer is given."""
    feeds: tuple[Feed, ...]
    styles: tuple[str | None, ...]
    difficulties: tuple[str, ...]
    fresh_share: float | None
    """Share asked as fresh; each category's own when None."""


def every_feed() -> dict[str, Feed]:
    """Every feed by name: the ordinary ones, then those of the deep modes."""
    deep = [feed for read in deep_feeds.FEEDS_BY_MODE.values() for feed in read]
    return {feed.name: feed for feed in [*feeds.FEEDS, *deep]}


def load(path: Path) -> BuildRecipe:
    """The recipe in the file at ``path``, named for the file. RecipeError says which key is wrong and what fits."""
    try:
        text = path.read_text(encoding="utf-8")
        table = tomllib.loads(text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as ex:
        raise RecipeError(f"{path}: can't be read as TOML: {ex}") from ex
    _check_types(path, table)
    own = table.get("own_designs", {})
    if clash := sorted(set(own) & set(DESIGNS)):
        raise RecipeError(f"{path}: own_designs {clash} are the package's names; give yours other ones")
    if bad := sorted(name for name, lines in own.items() if not isinstance(lines, str) or not lines.strip()):
        raise RecipeError(f"{path}: own_designs {bad} must each be the lines the writer is given")
    if table["kept_per_category"] < 1:
        raise RecipeError(f"{path}: kept_per_category must be at least 1, not {table['kept_per_category']}")
    share = table.get("fresh_share")
    if share is not None and not 0 <= share <= 1:
        raise RecipeError(f"{path}: fresh_share must be from 0 to 1, not {share}")
    _one_of(path, "tool", [table["tool"]], TOOLS)
    categories = _one_of(path, "categories", table["categories"], CATEGORIES)
    styles = _one_of(path, "styles", table.get("styles", [NO_STYLE]), [NO_STYLE, *STYLES[table["tool"]]])
    return BuildRecipe(
        name=path.stem,
        text=text,
        tool=table["tool"],
        categories=categories,
        kept_per_category=table["kept_per_category"],
        designs=_one_of(path, "designs", table["designs"], [*DESIGNS, *own]),
        own_designs=MappingProxyType(dict(own)),
        feeds=_feeds(path, table.get("feeds"), categories),
        styles=tuple(None if style == NO_STYLE else style for style in styles),
        difficulties=_one_of(path, "difficulties", table.get("difficulties", ["hard"]), DIFFICULTIES),
        fresh_share=share,
    )


def _check_types(path: Path, table: dict[str, object]) -> None:
    if unknown := sorted(set(table) - set(KEYS)):
        raise RecipeError(f"{path}: unknown keys {unknown}; it takes {sorted(KEYS)}")
    if missing := [key for key in REQUIRED if key not in table]:
        raise RecipeError(f"{path}: needs {missing}")
    for key, value in table.items():
        kinds = (int, float) if KEYS[key] is float else KEYS[key]
        if isinstance(value, bool) or not isinstance(value, kinds):
            raise RecipeError(f"{path}: {key} must be a {KEYS[key].__name__}, not {value!r}")


def _one_of(path: Path, key: str, values: list[str], known: Collection[str]) -> tuple[str, ...]:
    if not values:
        raise RecipeError(f"{path}: {key} is empty")
    if unknown := [value for value in values if value not in known]:
        raise RecipeError(f"{path}: {key} {unknown} not known; use any of {sorted(known)}")
    return tuple(values)


def _feeds(path: Path, names: list[str] | None, categories: tuple[str, ...]) -> tuple[Feed, ...]:
    """The named feeds, or every ordinary feed of the categories. Each category needs one, or it would be skipped."""
    if names is None:
        chosen = [feed for feed in feeds.FEEDS if feed.category in categories]
    else:
        known = every_feed()
        chosen = [known[name] for name in _one_of(path, "feeds", names, known)]
    fed = {feed.category for feed in chosen}
    if fed != set(categories):
        raise RecipeError(
            f"{path}: feeds and categories don't match: no feed for {sorted(set(categories) - fed)}, no question for "
            f"{sorted(fed - set(categories))}"
        )
    return tuple(chosen)
