"""Compare the saved V1 inputs with the reported three-decimal targets in ``REPORTED``.

WEBENCH_V1_DATASETS points at the common dataset root containing data/ and v2/. Held-out
scores always require fold-specific refits. On the other sets, also score the depth file
distributed in WebRouter, which differs from a depth model rebuilt by this release.
"""

import os
from collections.abc import Callable
from datetime import date
from pathlib import Path

import pytest
from web_router.routing.data_driven import DataDrivenRouter

from tests.router_fakes import manifest_toml
from tests.test_stage2_parity import shipped_release
from tests.test_tool_table_parity import SHIPPED_TOOL_TABLE_SHA256
from webench import api
from webench.hashing import file_sha256
from webench.router import eval as router_eval
from webench.router.eval import RouterEvalRequest, Routers, evaluate_router
from webench.router.metrics import macro_f1, ordinal_scores
from webench.router.rows import pinned_inputs
from webench.storage import fetch_dataset

ROOT = Path(__file__).resolve().parents[1]
DATASETS_ENV = "WEBENCH_V1_DATASETS"
OWN_SET = "data/test_owned.jsonl"
# (macro F1, soft ordinal) for the table and two-stage router respectively.
REPORTED = {
    "benchmark_test": ((0.883, 0.949), (0.913, 0.958)),
    "benchmark_held_out_sources": ((0.883, 0.948), (0.875, 0.949)),
    "v2_test": ((0.808, 0.932), (0.842, 0.944)),
    OWN_SET: ((0.701, 0.867), (0.750, 0.884)),
}
# The shipped depth file and a fresh release fit both use production inference features.
# Only the latter can be refitted with one source held out. Keep each baseline separate
# from the historical research model.
PRODUCTION_DEPTH = {
    "two_stage": {
        "benchmark_test": (0.9163902065172627, 0.9588541666666667),
        "benchmark_held_out_sources": (0.8779085907399341, 0.9479166666666666),
        "v2_test": (0.858150442787637, 0.9437403993855606),
        OWN_SET: (0.7792872436756022, 0.890461215932914),
    },
    "shipped_depth": {
        "benchmark_test": (0.9112520486311417, 0.9572916666666667),
        "v2_test": (0.8594840882065531, 0.9443164362519201),
        OWN_SET: (0.7612794922888863, 0.8857442348008385),
    },
}
pytestmark = pytest.mark.skipif(not os.environ.get(DATASETS_ENV), reason=f"{DATASETS_ENV} is not set")


@pytest.fixture(scope="module")
def measured(tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, str], tuple[float, float]]:
    tmp = tmp_path_factory.mktemp("router-parity")
    source = Path(os.environ[DATASETS_ENV]).resolve()
    release = shipped_release(tmp)
    settings = router_eval._settings(release, depth=True)
    stage2 = settings.stage2
    assert stage2 is not None
    named = dict(settings.router_eval.sets)
    extra_sets = (OWN_SET,) if (source / OWN_SET).is_file() else ()
    if extra_sets:
        named[OWN_SET] = extra_sets
    names = {*settings.tool_table.inputs, *stage2.inputs, settings.router_eval.benchmark_test}
    names.update(f"v2/{run}/kept.jsonl" for run in (*stage2.question_runs, *stage2.test_question_runs))
    names.update(name for files in named.values() for name in files)
    folder = tmp / "datasets"
    for name in sorted(names):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).symlink_to(source / name)
    (folder / "manifest.toml").write_text(manifest_toml(folder, sorted(names)))

    build = api.BuildToolTableRequest(
        datasets=str(folder), cache=tmp / "cache", out=tmp / "candidate", release=release, trained_at=date(2026, 11, 24)
    )
    api.build_tool_table(ROOT, build)
    assert file_sha256(build.out / "tool_table.json") == SHIPPED_TOOL_TABLE_SHA256
    api.build_stage2(ROOT, build)
    request = RouterEvalRequest(
        candidate=build.out, datasets=str(folder), cache=build.cache, release=release, sets=extra_sets
    )
    results: dict[tuple[str, str], tuple[float, float]] = {
        (r.router, r.set): (r.score.macro_f1, r.score.ordinal.soft) for r in evaluate_router(request).evaluation.results
    }

    runtime = DataDrivenRouter(browse=True)
    assert runtime.stage2 is not None
    shipped = Routers(table=runtime.table, depth=runtime.stage2)
    dataset = fetch_dataset(str(folder), cache=build.cache)
    labels = settings.tool_table.labels
    benchmark = router_eval._benchmark_test(dataset, settings)
    sets = [
        benchmark,
        *(
            router_eval._labelled_set(name, pinned_inputs(dataset, files, name), labels)
            for name, files in named.items()
        ),
    ]
    for labelled in sets:
        truth = [row.label for row in labelled.rows]
        predicted = [shipped.route(row.query)["two_stage"] for row in labelled.rows]
        results["shipped_depth", labelled.name] = (
            macro_f1(truth, predicted, labels),
            ordinal_scores(truth, predicted).soft,
        )
    return results


@pytest.mark.parametrize(
    ("router", "name"),
    [
        (router, name)
        for name in REPORTED
        for router in ("table", "two_stage", "shipped_depth")
        if (router, name) != ("shipped_depth", "benchmark_held_out_sources")
    ],
)
def test_f1_and_soft_ordinal(
    measured: dict[tuple[str, str], tuple[float, float]],
    router: str,
    name: str,
    record_property: Callable[[str, object], None],
) -> None:
    if name == OWN_SET and (router, name) not in measured:
        pytest.skip(f"optional labelled file {OWN_SET} absent")
    f1, soft = measured[router, name]
    published_f1, published_soft = REPORTED[name][0 if router == "table" else 1]
    record_property("macro_f1_minus_published", f1 - published_f1)
    record_property("soft_ordinal_minus_published", soft - published_soft)
    if router == "table":
        assert (round(f1, 3), round(soft, 3)) == (published_f1, published_soft)
    else:
        assert (f1, soft) == pytest.approx(PRODUCTION_DEPTH[router][name], abs=1e-12, rel=0)
