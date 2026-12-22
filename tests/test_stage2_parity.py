"""Optional historical parity; data and cached research features remain outside git."""

import json
import os
import re
from collections.abc import Callable
from importlib import import_module
from importlib.resources import files
from pathlib import Path

import pytest
from web_router.routing.data_driven import stage2 as runtime
from web_router.routing.data_driven.stage2_features import featurize_stage2

from tests.router_fakes import manifest_toml
from webench.hashing import sha256_hex
from webench.release import read_release
from webench.router import stage2_fit
from webench.router.stage2_rows import stage2_inputs, stage2_rows, weighted_rows
from webench.storage import fetch_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASETS_ENV = "WEBENCH_STAGE2_DATASETS"
SHIPPED_QUESTION_RUNS = (
    "pilot",
    "pilot_weather",
    "smoke",
    "round1",
    "round2",
    "round3",
    "research_v21",
    "research_v22",
    "search_v21",
    "research_e2e",
    "search_e2e",
)
"""The question runs the shipped stage2.json was trained on; release.toml no longer names them."""


def shipped_release(folder: Path) -> Path:
    """release.toml as the shipped stage2.json was built: with its question runs."""
    text = (ROOT / "release.toml").read_text(encoding="utf-8")
    runs = ", ".join(f'"{run}"' for run in SHIPPED_QUESTION_RUNS)
    path = folder / "shipped_release.toml"
    path.write_text(re.sub(r"^question_runs = \[\]$", f"question_runs = [{runs}]", text, count=1, flags=re.M))
    return path


def test_the_pinned_stage2_is_the_model_the_installed_router_ships() -> None:
    data = (files("web_router") / "data/data_driven/stage2.json").read_bytes()
    assert sha256_hex(data) == "5068a158d3c9cd5a23b6525c5047e448548a1aa2a8a60b47839474613afd23c3"


@pytest.mark.skipif(not os.environ.get(DATASETS_ENV), reason=f"{DATASETS_ENV} is not set")
def test_historical_features_reproduce_the_shipped_probabilities(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property: Callable[[str, object], None]
) -> None:
    pd = import_module("pandas")

    source = Path(os.environ[DATASETS_ENV]).resolve()
    config = read_release(ROOT / "release.toml").stage2
    assert config is not None
    config = config.model_copy(update={"excluded_sources": (), "question_runs": SHIPPED_QUESTION_RUNS})
    names = [*config.inputs, *[f"v2/{run}/kept.jsonl" for run in (*config.question_runs, *config.test_question_runs)]]
    for name in names:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).symlink_to(source / name)
    (tmp_path / "manifest.toml").write_text(manifest_toml(tmp_path, names))
    dataset = fetch_dataset(str(tmp_path), cache=tmp_path / "cache")
    rows = weighted_rows(stage2_rows(stage2_inputs(dataset, config), config), config)
    reference = pd.read_parquet(source / "feats.parquet", columns=["query", "answer_type", "constraints"])
    assert len(reference) == 6278
    assert reference["query"].is_unique
    historical = {row["query"]: row for row in reference.to_dict("records")}

    def historical_features(query: str, features: tuple[str, ...]) -> dict[str, str]:
        values = featurize_stage2(query, features)
        for name in ("answer_type", "constraints"):
            if name in features:
                values[name] = str(historical[query][name])
        return values

    with monkeypatch.context() as patched:
        patched.setattr(stage2_fit, "featurize_stage2", historical_features)
        patched.setattr(runtime, "featurize_stage2", historical_features)
        fitted = stage2_fit.fit_stage2(rows, config)
    shipped_data = json.loads((files("web_router") / "data/data_driven/stage2.json").read_bytes())
    shipped = runtime.checked_stage2(shipped_data)
    model = runtime.checked_stage2(fitted.model_dump())
    assert len(rows) == 4783
    assert list(fitted.terms) == list(shipped_data["terms"])
    assert list(fitted.onehot) == list(shipped_data["onehot"])
    assert {key: value[0] for key, value in fitted.terms.items()} == {
        key: value[0] for key, value in shipped_data["terms"].items()
    }
    assert model.threshold == shipped.threshold
    max_gap = 0.0
    flips = 0
    for query in reference["query"]:
        predicted, expected = model.p_research(query), shipped.p_research(query)
        max_gap = max(max_gap, abs(predicted - expected))
        flips += (predicted > model.threshold) != (expected > shipped.threshold)
    record_property("decision_flips", flips)
    record_property("max_probability_gap", max_gap)
    assert flips == 0
    assert max_gap < 1e-4
