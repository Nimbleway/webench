"""A ``webench release run`` refused because the candidate's thresholds or models are fixed otherwise keeps the result
the folder and its upload already hold."""

from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import RELEASE, attempt, make_root
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_validation_release import OneQuestionFails
from tests.validation_fakes import Workers
from webench.errors import CheckedModelsChanged, GateThresholdsChanged, WebenchError


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def half_that_crashed(root: Path, **over: Any) -> None:
    """A half run into the release's validation folder that fixed what it was given, then died before it asked."""

    def crash() -> None:
        raise RuntimeError("no worker")

    with pytest.raises(RuntimeError, match="no worker"):
        stage(root, "half", StoredOutside(on_start=crash), **over)


@pytest.mark.parametrize(
    ("workers", "cap", "verdict"), [(OneQuestionFails, None, "gate_failed"), (Workers, 0.10, "incomplete")]
)
@pytest.mark.parametrize("refused_for", [GateThresholdsChanged, CheckedModelsChanged])
def test_a_refused_release_run_leaves_the_last_result_and_its_upload(
    root: Path, refused_for: type[WebenchError], workers: type[Workers], cap: float | None, verdict: str
) -> None:
    store = MemoryStore()
    first = attempt(root, StoredOutside(store=store, workers=workers()), results=RESULTS, max_usd=cap)
    assert first.result.result == verdict
    if refused_for is GateThresholdsChanged:
        (root / "stricter.toml").write_text(f"{RELEASE}\n[validation.gate]\nmax_cost_rise = 0.2\n")
        half_that_crashed(root, release=root / "stricter.toml")
    else:
        half_that_crashed(root, models=["gpt-6.1-sol"])

    results = [root / "out" / name for name in ("release_result.json", "run_report.json")]
    held = [path.read_bytes() for path in results]
    uploaded = dict(store.objects), list(store.written), list(store.deleted)
    again = StoredOutside(store=store)
    assert {"index.json", "release_result.json", "run_report.json"} <= set(again.uploaded())

    with pytest.raises(refused_for):
        attempt(root, again, results=RESULTS)

    assert (again.asked(), again.judge.scored) == ([], [])
    assert [path.read_bytes() if path.exists() else None for path in results] == held
    assert (store.objects, store.written, store.deleted) == uploaded
