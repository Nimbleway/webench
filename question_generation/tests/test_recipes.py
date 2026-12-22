"""Merge options for the named question sets."""

import pytest

from question_generation import recipes

NAMED = ("lift_mix", "dev_mix", "confirm_mix", "train_mix", "vertical")


def test_every_named_set_has_a_recipe() -> None:
    assert set(NAMED) <= set(recipes.load())


def test_lift_mix_merge_uses_the_source_settings() -> None:
    step = recipes.load()["lift_mix"].merge
    assert step is not None
    assert (step.per_tool, step.seed, step.split) == (50, 2025, "lift_test")


def test_train_mix_draws_thirty_per_tool() -> None:
    step = recipes.load()["train_mix"].merge
    assert step is not None
    assert step.per_tool == 30


def test_vertical_recipe_drops_overlapping_rows() -> None:
    assert recipes.load()["vertical"].overlap == "drop"


def test_unknown_recipe_names_the_known_ones() -> None:
    with pytest.raises(KeyError, match="lift_mix"):
        recipes.get("nope")


@pytest.mark.parametrize(
    ("text", "complaint"),
    [
        ('[bad]\noverlap = "dorp"', "overlap"),
        ('[bad]\nmerge = { per_tool = "50", seed = 1, split = "s" }', "per_tool"),
        ('[bad]\nmerge = { per_tool = true, seed = 1, split = "s" }', "per_tool"),
        ('[bad]\nmerge = { per_tool = 5, seed = 1.5, split = "s" }', "seed"),
        ("[bad]\nmerge = { per_tool = 5, seed = 1, split = 3 }", "split"),
        ("[bad]\nmerge = { per_tool = 5, seed = 1 }", "split"),
        ('[bad]\nmerge = { per_tool = 5, seed = 1, split = "s", batch = 2 }', "batch"),
        ('[bad]\nmerge = { per_tool = 0, seed = 1, split = "s" }', "per_tool"),
        ('[bad]\nmerge = { per_tool = -3, seed = 1, split = "s" }', "per_tool"),
        ("bad = 1", "table"),
        ('bad = "lift_mix"', "table"),
    ],
)
def test_a_malformed_recipe_is_refused_naming_it(text: str, complaint: str) -> None:
    with pytest.raises(recipes.RecipeError, match=f"recipe 'bad'.*{complaint}"):
        recipes.parse(text)


def test_the_merge_step_fields_cannot_be_changed() -> None:
    with pytest.raises(TypeError):
        recipes.STEP_FIELDS["batch"] = int  # type: ignore[index]
