"""A score made by hand under other settings, the agent models' keys, and an upload folder a crash leaves behind."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import NEXT_DAY, PAIRS, Outside, attempt, make_root, snapshot, stop_at_the_cap
from tests.test_validation_release import OneQuestionFails
from webench.api import validation_runtime
from webench.errors import ModelKeyMissing
from webench.router.eval import RouterEvalRequest, evaluate_router
from webench.validation.commands import ValidationRuntime


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


@dataclass
class NoOpenAIKey(Outside):
    """No OpenAI key is set, whichever models are asked; ``checked`` lists the models whose keys were looked for."""

    checked: tuple[str, ...] = ()

    def _missing(self, models: Iterable[str], env: Mapping[str, str]) -> tuple[str, ...]:
        self.checked = tuple(models)
        return ("OPENAI_API_KEY",) if self.checked else ()

    def runtime(self) -> ValidationRuntime:
        return replace(super().runtime(), missing_model_keys=self._missing)


@pytest.mark.parametrize("by_hand", ["another eval release", "another set"])
def test_a_score_made_by_hand_under_other_settings_is_made_again(root: Path, by_hand: str) -> None:
    assert attempt(root, Outside()).result.result == "passed"
    score = root / "out" / "candidate" / "router_eval.json"
    ours = score.read_bytes()
    other = root / "other.toml"
    other.write_text((root / "release.toml").read_text() + "\n# edited\n")
    over: dict[str, Any] = {"eval_release": other} if by_hand == "another eval release" else {"sets": ("test.jsonl",)}
    evaluate_router(
        RouterEvalRequest(
            candidate=score.parent,
            release=root / "release.toml",
            datasets=str(root / "data"),
            cache=root / ".cache",
            **over,
        )
    )
    assert score.read_bytes() != ours

    second = Outside(day=NEXT_DAY)
    assert attempt(root, second).result.result == "passed"
    assert score.read_bytes() == ours and second.asked() == []


def test_a_missing_model_key_stops_a_run_before_anything_is_asked(root: Path) -> None:
    outside = NoOpenAIKey()
    with pytest.raises(ModelKeyMissing, match="OPENAI_API_KEY"):
        attempt(root, outside)
    assert outside.started == 0 and len(outside.checked) > 0


def test_a_missing_model_key_leaves_the_last_result(root: Path) -> None:
    assert attempt(root, Outside(workers=OneQuestionFails())).result.result == "gate_failed"
    before = snapshot(root / "out")
    with pytest.raises(ModelKeyMissing):
        attempt(root, NoOpenAIKey(day=NEXT_DAY))
    assert snapshot(root / "out") == before


def test_the_models_to_ask_after_a_stopped_run_need_their_keys(root: Path) -> None:
    asked = stop_at_the_cap(root)
    with pytest.raises(ModelKeyMissing):
        attempt(root, NoOpenAIKey(day=NEXT_DAY))
    rest = Outside(day=NEXT_DAY)
    assert attempt(root, rest).result.result == "passed" and len(asked) + len(rest.asked()) == PAIRS


def test_the_production_runtime_names_each_models_key() -> None:
    missing = validation_runtime().missing_model_keys
    models = ["claude-sonnet-5-5", "gpt-6.1-sol", "gpt-6.2-astra", "grok-4.7"]
    assert missing(models, {}) == ("ANTHROPIC_API_KEY", "OPENAI_API_KEY")
    assert missing(models, {"ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": " "}) == ("OPENAI_API_KEY",)
    assert missing(["claude-sonnet-5-5"], {"ANTHROPIC_API_KEY": "a"}) == ()


def test_a_crash_takes_the_last_result_out_of_a_local_results_folder(root: Path) -> None:
    results = root / "uploaded"
    first = attempt(root, Outside(workers=OneQuestionFails()), results=str(results))
    assert first.result.result == "gate_failed" and (results / "release_result.json").is_file()

    def crash() -> None:
        raise RuntimeError("no worker")

    with pytest.raises(RuntimeError, match="no worker"):
        attempt(root, Outside(day=NEXT_DAY, on_start=crash), results=str(results))
    left = {path.name for path in results.iterdir()}
    assert "release_run.json" in left and not {"index.json", "release_result.json"} & left
