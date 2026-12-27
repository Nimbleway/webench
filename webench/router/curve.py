"""``webench router curve``: does the router learn what a request needs, or which source it came from? No keys, no
paid call, no candidate: routers are trained by the build's own code on parts of the training rows."""

import random
from collections.abc import Callable, Iterator, Sequence
from functools import cache, lru_cache
from importlib.metadata import version
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import Field
from web_router.routing.data_driven.stage2 import Stage2

from webench.errors import ReleaseTargetMissing, Stage2FitFailed
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import RouterCurveRelease, Stage2Release, ToolTableRelease, parse_release, read_release_bytes
from webench.router.candidate import write_atomically
from webench.router.curve_folds import (
    CurveRows,
    Draws,
    Fold,
    Training,
    curve_rows,
    family_folds,
    fewer_families,
    random_folds,
    same_rows,
)
from webench.router.curve_scores import RouterScores
from webench.router.eval import DEPTH_TOOLS, RouterName, Routers, held_out_depth, held_out_table
from webench.router.metrics import Confusion, confusion, grouped_interval
from webench.router.stage2 import fit_library_versions
from webench.storage import fetch_dataset

ROUTER_CURVE_SCHEMA = 1

CurveTest = Literal[
    "own_rows",
    "random_folds",
    "held_out_families",
    "benchmark_only",
    "fewer_families",
    "same_rows",
    "regularization_c",
    "features",
]


class RouterCurveRequest(Record):
    datasets: str
    """A dataset folder or ``s3://<bucket>/<prefix>`` whose manifest.toml pins every file trained on."""
    datasets_manifest_sha256: str | None = None
    cache: Path
    release: Path
    out: Path
    """The JSON file to write."""


class CurvePoint(Record):
    test: CurveTest
    setting: float | None = None
    """The number of families, the penalty's inverse or the number of features tried; none for the other tests."""
    router: RouterName
    train_rows: float
    """Tool table training rows per router trained, on average."""
    question_rows: float | None = None
    """Question-run rows that trained the depth model too, on average; none for ``table``."""
    macro_f1: float
    macro_f1_ci95: tuple[float, float]
    """Over redraws of whole families, not of rows."""
    recall: dict[str, float]
    """Per tool the scored rows hold: the share of its rows routed to it."""
    by_family: dict[str, float]
    """Per scored family: the share of its rows routed right."""


class CurveGain(Record):
    """What the depth model adds: ``two_stage`` less ``table``, on the same rows and folds."""

    test: CurveTest
    setting: float | None = None
    macro_f1: float
    macro_f1_ci95: tuple[float, float]
    """Over redraws of whole families, each redraw scoring both routers on the same families."""


class UnavailablePoint(Record):
    test: CurveTest
    setting: float | None = None
    router: RouterName
    reason: str


Measured = CurvePoint | CurveGain | UnavailablePoint


class RouterCurve(Record):
    schema_version: int = ROUTER_CURVE_SCHEMA
    release_sha256: str
    datasets_manifest_sha256: str
    libraries: dict[str, str]
    """web_router's version and, with a depth model, the fitting libraries'."""
    seed: int
    resamples: int
    folds: int
    draws: int
    families: dict[str, tuple[str, ...]]
    """Each scored family's sources that train either router."""
    scored_rows: int
    points: tuple[CurvePoint, ...]
    gains: tuple[CurveGain, ...] = ()
    """One per test and setting at which both routers have a score."""
    unavailable: tuple[UnavailablePoint, ...] = ()


class RouterCurveOutcome(Record):
    file: Path
    sha256: str
    curve: RouterCurve


class _Size(Record):
    """The size of the routers trained: the release's own, or one a test tries."""

    features: int
    """How many of the release's features key the tool table."""
    stage2: Stage2Release | None


class _FoldRoutes(Record):
    """Where the routers trained for a fold send its scored rows."""

    picks: tuple[dict[RouterName, str], ...] = ()
    untrained: dict[RouterName, str] = Field(default_factory=dict)
    """Why each router that has no picks couldn't be trained."""


class _Curve:
    """The release's routers, trained on parts of ``rows`` and scored. A fold's routers are trained once per
    size, however many tests score them."""

    def __init__(
        self, table: ToolTableRelease, stage2: Stage2Release | None, settings: RouterCurveRelease, rows: CurveRows
    ) -> None:
        self._table, self._settings, self._rows = table, settings, rows
        self._size = _Size(features=len(table.features), stage2=stage2)
        self._routers: tuple[RouterName, ...] = ("table",) if stage2 is None else ("table", "two_stage")
        self._labels = tuple(dict.fromkeys([*table.labels, *DEPTH_TOOLS]))
        self._every_family = range(len(rows.families))
        self._routes = cache(self._fold_routes)
        # Folds that drew the same rows share a depth model, as do tables of every size. Each model holds all its
        # words, so only one test's are kept.
        self._depth = lru_cache(maxsize=len(rows.families) * settings.draws)(held_out_depth)

    def measure(self) -> Iterator[Measured]:
        rows, settings = self._rows, self._settings
        everything = Training(table=rows.table, depth=rows.depth or (), questions=rows.questions)
        yield from self._points("own_rows", ((Fold(scored=rows.benchmark, training=everything),),))
        yield from self._points("random_folds", (random_folds(rows, settings.folds, settings.seed),))
        held_out = (family_folds(rows),)
        yield from self._points("held_out_families", held_out)
        for features in settings.feature_counts:
            size = self._size.model_copy(update={"features": features})
            yield from self._points("features", held_out, setting=features, size=size)
        if (stage2 := self._size.stage2) is not None:
            for value in settings.regularization_c:
                fitted = stage2.model_copy(update={"regularization_c": value})
                size = self._size.model_copy(update={"stage2": fitted})
                yield from self._points("regularization_c", held_out, setting=value, size=size, routers=("two_stage",))
        benchmark_only = family_folds(rows, benchmark_only=True)
        if rows.some_only_train:
            yield from self._points("benchmark_only", (benchmark_only,))
        for count in settings.family_counts:
            yield from self._family_count_points(benchmark_only, count)

    def _family_count_points(self, folds: Sequence[Fold], count: int) -> Iterator[Measured]:
        if count >= len(folds):
            reason = f"{count} families can't train beside the one scored: there are {len(folds)} in all"
            tests: tuple[CurveTest, ...] = ("fewer_families", "same_rows")
            for test in tests:
                for router in self._routers:
                    yield UnavailablePoint(test=test, setting=count, router=router, reason=reason)
            return
        rng = random.Random(f"{self._settings.seed} {count}")
        fewer = fewer_families(self._rows, folds, count, self._settings.draws, rng)
        yield from self._points("fewer_families", fewer, setting=count)
        yield from self._points("same_rows", same_rows(self._rows, folds, fewer, rng), setting=count)

    def _points(
        self,
        test: CurveTest,
        draws: Draws,
        *,
        setting: float | None = None,
        size: _Size | None = None,
        routers: tuple[RouterName, ...] | None = None,
    ) -> Iterator[Measured]:
        routes = [[self._routes(fold, size or self._size) for fold in folds] for folds in draws]
        train_rows = fmean(len(fold.training.table) for folds in draws for fold in folds)
        question_rows = fmean(len(fold.training.questions) for folds in draws for fold in folds)
        for router in routers or self._routers:
            untrained = [fold.untrained[router] for folds in routes for fold in folds if router in fold.untrained]
            if untrained:
                yield UnavailablePoint(test=test, setting=setting, router=router, reason=untrained[0])
                continue
            scores = self._scores(draws, routes, router)
            yield CurvePoint(
                test=test,
                setting=setting,
                router=router,
                train_rows=train_rows,
                question_rows=question_rows if router == "two_stage" else None,
                macro_f1=scores.macro_f1(self._every_family),
                macro_f1_ci95=self._interval(scores.macro_f1),
                recall=scores.recall,
                by_family=scores.by_family,
            )
            if router == "two_stage":
                # A fold without a table has no depth model either, so the table has picks in every fold here.
                yield self._gain(test, setting, two_stage=scores, table=self._scores(draws, routes, "table"))

    def _gain(
        self, test: CurveTest, setting: float | None, *, two_stage: RouterScores, table: RouterScores
    ) -> CurveGain:
        def added(families: Sequence[int]) -> float:
            return two_stage.macro_f1(families) - table.macro_f1(families)

        return CurveGain(
            test=test, setting=setting, macro_f1=added(self._every_family), macro_f1_ci95=self._interval(added)
        )

    def _interval(self, score: Callable[[Sequence[int]], float]) -> tuple[float, float]:
        """Of ``score``, which takes positions in ``self._rows.families``."""
        settings = self._settings
        return grouped_interval(score, groups=len(self._every_family), seed=settings.seed, resamples=settings.resamples)

    def _fold_routes(self, fold: Fold, size: _Size) -> _FoldRoutes:
        training = fold.training
        if not training.table:
            return _FoldRoutes(untrained=dict.fromkeys(self._routers, "a fold has no row left to train on"))
        config = self._table.model_copy(update={"features": self._table.features[: size.features]})
        depth: Stage2 | None = None
        untrained: dict[RouterName, str] = {}
        if size.stage2 is not None and fold.no_depth is not None:
            untrained["two_stage"] = fold.no_depth
        elif size.stage2 is not None:
            try:
                depth = self._depth(training.depth, training.questions, size.stage2)
            except Stage2FitFailed as error:
                untrained["two_stage"] = str(error)
        routers = Routers(table=held_out_table(training.table, config, config.version), depth=depth)
        return _FoldRoutes(picks=tuple(routers.route(row.query) for row in fold.scored), untrained=untrained)

    def _scores(self, draws: Draws, routes: Sequence[Sequence[_FoldRoutes]], router: RouterName) -> RouterScores:
        return RouterScores(
            families=tuple(self._rows.families),
            draws=tuple(
                self._family_tables(folds, routed, router) for folds, routed in zip(draws, routes, strict=True)
            ),
        )

    def _family_tables(
        self, folds: Sequence[Fold], routes: Sequence[_FoldRoutes], router: RouterName
    ) -> tuple[Confusion, ...]:
        """Per family, its rows' right tools against ``router``'s picks, whichever folds they were scored in."""
        picked: dict[str, list[tuple[str, str]]] = {name: [] for name in self._rows.families}
        for fold, fold_routes in zip(folds, routes, strict=True):
            for row, picks in zip(fold.scored, fold_routes.picks, strict=True):
                picked[self._rows.family(row)].append((row.vertical, picks[router]))
        return tuple(
            confusion([right for right, _ in pairs], [routed for _, routed in pairs], self._labels)
            for pairs in picked.values()
        )


def measure_router_curve(request: RouterCurveRequest) -> RouterCurveOutcome:
    """Train and score the routers on every split the release names, and write the report to ``request.out``."""
    release_bytes = read_release_bytes(request.release)
    release = parse_release(release_bytes, request.release)
    table, stage2, settings = release.tool_table, release.stage2, release.router_curve
    if table is None:
        raise ReleaseTargetMissing(str(request.release), "tool_table")
    if settings is None:
        raise ReleaseTargetMissing(str(request.release), "router_curve")
    libraries = {"webrouter": version("webrouter")} | ({} if stage2 is None else fit_library_versions())
    dataset = fetch_dataset(request.datasets, cache=request.cache, manifest_sha256=request.datasets_manifest_sha256)
    rows = curve_rows(dataset, table, stage2, settings.families)
    measured = list(_Curve(table, stage2, settings, rows).measure())
    curve = RouterCurve(
        release_sha256=sha256_hex(release_bytes),
        datasets_manifest_sha256=dataset.manifest_sha256,
        libraries=libraries,
        seed=settings.seed,
        resamples=settings.resamples,
        folds=settings.folds,
        draws=settings.draws,
        families={
            name: tuple(sorted({row.source for row in rows.all_rows if rows.family(row) == name}))
            for name in rows.families
        },
        scored_rows=len(rows.benchmark),
        points=tuple(point for point in measured if isinstance(point, CurvePoint)),
        gains=tuple(gain for gain in measured if isinstance(gain, CurveGain)),
        unavailable=tuple(point for point in measured if isinstance(point, UnavailablePoint)),
    )
    data = (curve.model_dump_json(indent=2) + "\n").encode()
    request.out.parent.mkdir(parents=True, exist_ok=True)
    write_atomically(request.out, data)
    return RouterCurveOutcome(file=request.out, sha256=sha256_hex(data), curve=curve)
