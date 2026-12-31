"""``webench release run`` after answers came back failed: one of ours leaves the run incomplete until it is asked
again, and a run with only final failures has its verdict, which the same command gives again for nothing."""

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import FIRST_DAY, RELEASE, Outside, attempt, make_root, written
from tests.test_release_run_chain import NO_GATE
from tests.test_release_run_cli import ReleaseApi, release_run
from tests.test_validation_final_failures import (
    CANDIDATE,
    CONNECTION_LOST,
    EMPTY_TWICE,
    TOO_LONG,
    Scripted,
    Scripts,
    a_try,
    sent,
)
from webench import api as real_api
from webench.api import ReleaseRunOutcome, ReleaseRunRequest
from webench.errors import ModelKeyMissing
from webench.validation.commands import ValidationRuntime

OTHER_CANDIDATE = "gpt-6.1-sol@candidate"
FAILED_FOR_GOOD: Scripts = {
    CANDIDATE: {"s1": EMPTY_TWICE},
    OTHER_CANDIDATE: {"e1": (a_try((3.0, 0.02), error=TOO_LONG),)},
}


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@dataclass
class NoModelKeys(Outside):
    """No model's key is set. ``wanted`` lists the models whose keys were looked for."""

    wanted: list[str] = field(default_factory=list)

    def _missing(self, models: Iterable[str], env: Mapping[str, str]) -> tuple[str, ...]:
        self.wanted += models
        return tuple(f"KEY_OF_{model}" for model in self.wanted)

    def runtime(self) -> ValidationRuntime:
        return replace(super().runtime(), missing_model_keys=self._missing)


def on_day(day: int, scripts: Scripts | None = None, kind: type[Outside] = Outside) -> Outside:
    return kind(workers=Scripted(scripts), day=FIRST_DAY + timedelta(days=day))


@pytest.mark.parametrize("gate_table", ["", NO_GATE], ids=["gate failed", "gate passed"])
def test_an_answer_of_ours_leaves_the_run_incomplete_and_the_same_command_finishes_it(
    root: Path, gate_table: str
) -> None:
    (root / "release.toml").write_text(RELEASE + gate_table)
    first = attempt(root, on_day(0, {CANDIDATE: {"s1": CONNECTION_LOST}}))
    assert (first.exit_code, first.result.result) == (1, "incomplete")
    assert (first.result.failed, first.result.lost, first.result.not_asked) == (0, 1, 0)
    assert written(root, "release_result.json")["result"] == "incomplete"
    assert written(root, "validation/stages/pilot/gate.json")["passed"] is bool(gate_table)
    assert first.result.spent_usd == pytest.approx(0.47 + 0.02)  # the 47 other answers' cents, and its two turns

    second = on_day(1)
    outcome = attempt(root, second)
    assert sent(second.workers) == [(CANDIDATE, "s1")]
    assert (outcome.exit_code, outcome.result.result, outcome.result.lost) == (0, "passed", 0)
    assert outcome.result.spent_usd == pytest.approx(0.48 + 0.02)


def test_an_answer_of_ours_needs_its_models_key_when_the_run_goes_on(root: Path) -> None:
    attempt(root, on_day(0, {CANDIDATE: {"s1": CONNECTION_LOST}}))
    keyless = on_day(1, kind=NoModelKeys)
    with pytest.raises(ModelKeyMissing, match="KEY_OF_claude-sonnet-5-5"):
        attempt(root, keyless)
    assert keyless.started == 0


def test_a_run_with_only_final_failures_gives_its_verdict_again_with_no_model_key_and_no_worker(root: Path) -> None:
    first = attempt(root, on_day(0, FAILED_FOR_GOOD))
    assert (first.exit_code, first.result.result) == (1, "gate_failed")
    assert (first.result.failed, first.result.lost, first.result.not_asked) == (2, 0, 0)
    assert any("87.5% answered" in failure for failure in first.result.failures)

    for later in (on_day(1), on_day(2, kind=NoModelKeys)):
        again = attempt(root, later)
        assert later.workers.sessions == {}
        assert (again.exit_code, again.result) == (1, first.result)
        assert written(root, "release_result.json") == first.result.model_dump(mode="json")


def test_a_run_with_both_kinds_of_failure_asks_only_the_one_that_is_ours_and_then_has_its_verdict(root: Path) -> None:
    both: Scripts = {CANDIDATE: {"s1": EMPTY_TWICE, "e1": CONNECTION_LOST}}
    first = attempt(root, on_day(0, both))
    assert (first.result.result, first.result.failed, first.result.lost) == ("incomplete", 1, 1)

    second = on_day(1)
    settled = attempt(root, second)
    assert sent(second.workers) == [(CANDIDATE, "e1")]
    assert (settled.exit_code, settled.result.result, settled.result.lost) == (1, "gate_failed", 0)

    third = on_day(2, kind=NoModelKeys)
    assert attempt(root, third).result.result == "gate_failed"
    assert third.workers.sessions == {}


def test_a_runs_failed_count_holds_the_final_failures_of_every_attempt(root: Path) -> None:
    """The first attempt leaves e1 to ask, the second is stopped by its cap before it asks it, the third asks it."""
    both: Scripts = {CANDIDATE: {"s1": EMPTY_TWICE, "e1": CONNECTION_LOST}}
    counts = []
    for outside, cap in ((on_day(0, both), None), (on_day(1), 0.001), (on_day(2), None)):
        result = attempt(root, outside, max_usd=cap).result
        counts.append((result.failed, result.not_asked))
    assert counts == [(1, 0), (1, 1), (1, 0)]


class RunsFor(ReleaseApi):
    """``webench.api`` whose release run is the real one, in ``outside``."""

    def __init__(self, outside: Outside) -> None:
        super().__init__()
        self.outside = outside

    def release_run(
        self, root: Path, request: ReleaseRunRequest, env: dict[str, str], runtime: Any = None
    ) -> ReleaseRunOutcome:
        return real_api.release_run(root, request, env, self.outside.runtime())


def test_the_command_says_to_run_again_for_an_answer_of_ours_and_never_for_a_final_failure(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def printed(outside: Outside, out: str) -> str:
        assert release_run(RunsFor(outside), root, out=out) == 1
        return capsys.readouterr().out.replace(str(root), "")

    ours = printed(on_day(0, {CANDIDATE: {"s1": CONNECTION_LOST}}), "ours")
    assert "0 failed, 1 lost" in ours and "run the same command again" in ours

    both = printed(on_day(0, {CANDIDATE: {"s1": EMPTY_TWICE, "e1": CONNECTION_LOST}}), "both")
    assert "1 failed, 1 lost" in both and "Some answers failed: run the same command again" not in both

    for day in (0, 1):
        final = printed(on_day(day, FAILED_FOR_GOOD), "final")
        assert "gate_failed" in final and "87.5% answered" in final
        assert re.search(r"\bagain\b|\bre-?run\b|\bresume", final, re.IGNORECASE) is None
