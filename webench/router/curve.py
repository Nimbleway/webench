"""``webench router curve``: does the router learn what a request needs, or which source it came from? No keys, no
paid call, no candidate: routers are trained by the build's own code on parts of the training rows."""

from pathlib import Path
from typing import Literal

from webench.models import Record
from webench.router.eval import RouterName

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
    macro_f1: float
    macro_f1_ci95: tuple[float, float]
    """Over redraws of whole families, not of rows."""
    recall: dict[str, float]
    """Per tool the scored rows hold: the share of its rows routed to it."""


class UnavailablePoint(Record):
    test: CurveTest
    setting: float | None = None
    router: RouterName
    reason: str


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
    """Each scored family's sources."""
    scored_rows: int
    points: tuple[CurvePoint, ...]
    unavailable: tuple[UnavailablePoint, ...] = ()


class RouterCurveOutcome(Record):
    file: Path
    sha256: str
    curve: RouterCurve


def measure_router_curve(request: RouterCurveRequest) -> RouterCurveOutcome:
    """Train and score the routers on every split the release names, and write the report to ``request.out``."""
    raise NotImplementedError
