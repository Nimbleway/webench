"""A harness run keeps its budgets in ``budgets.json`` only once its checks pass and it is about to ask: a first
attempt refused before that pins no draw, so the corrected command sets the budgets afresh."""

from pathlib import Path

import pytest

from tests.harness_fakes import KEYS, NIMBLE_TOLD, FakeAgent, FakeEnvironment, make_root, plan_for, reference
from webench.api.harness_run import ask_harness
from webench.errors import MissingKeys
from webench.harness.budgets import BUDGETS_FILE, BudgetsFile


def test_a_first_ask_refused_for_a_missing_key_pins_no_budgets(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    wrong, right = reference(tmp_path / "wrong-ref"), reference(tmp_path / "right-ref")
    first = plan_for(root, NIMBLE_TOLD, budgets_from=wrong, limit=1)
    no_model_key = {name: value for name, value in KEYS.items() if name != "ANTHROPIC_API_KEY"}
    agent = FakeAgent([p.text for p in first.prompts])

    with pytest.raises(MissingKeys):
        ask_harness(root, first, no_model_key, environment=FakeEnvironment(), run=agent)
    assert not (first.folder / BUDGETS_FILE).exists()

    corrected = plan_for(root, NIMBLE_TOLD, budgets_from=right, limit=1)
    asked = ask_harness(root, corrected, KEYS, environment=FakeEnvironment(), run=agent)

    assert asked.tally.answered == 1
    stored = BudgetsFile.model_validate_json((corrected.folder / BUDGETS_FILE).read_text())
    assert stored.source == str(right.resolve())
