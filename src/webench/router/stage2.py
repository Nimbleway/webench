"""The model file read by WebRouter and the training/runtime equivalence check."""

import json
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version

from web_router.routing.data_driven.stage2 import checked_stage2

from webench.errors import Stage2SelfCheckFailed, TrainExtraMissing
from webench.models import Record
from webench.release import Stage2Release
from webench.router.stage2_rows import WeightedRow

STAGE2_FILE = "stage2.json"
SELF_CHECK_BOUND = 1e-9
TRAIN_MODULES = ("numpy", "scipy", "sklearn")
"""The train extra's modules: fitting needs them, nothing else imports them."""


class Stage2File(Record):
    features: list[str]
    intercept: float
    onehot: dict[str, float]
    terms: dict[str, list[float]]
    threshold: float

    def to_bytes(self) -> bytes:
        return (json.dumps(self.model_dump(), allow_nan=False) + "\n").encode()

    def check(self, rows: tuple[WeightedRow, ...], probabilities: Sequence[float]) -> None:
        model = checked_stage2(self.model_dump())
        for number, (row, probability) in enumerate(zip(rows, probabilities, strict=True), start=1):
            gap = abs(model.p_research(row.query) - probability)
            if not gap <= SELF_CHECK_BOUND:
                raise Stage2SelfCheckFailed(row=number, gap=gap, bound=SELF_CHECK_BOUND)


def fit_library_versions() -> dict[str, str]:
    try:
        return {name: version(name) for name in ("scikit-learn", "numpy", "scipy")}
    except PackageNotFoundError as error:
        raise TrainExtraMissing(str(error.name)) from error


def fit_depth(rows: tuple[WeightedRow, ...], config: Stage2Release) -> Stage2File:
    """``stage2_fit.fit_stage2``, imported only now; TrainExtraMissing when the train extra isn't installed."""
    try:
        from webench.router.stage2_fit import fit_stage2
    except ModuleNotFoundError as error:
        if not error.name or error.name.split(".")[0] not in TRAIN_MODULES:
            raise
        raise TrainExtraMissing(error.name) from error
    return fit_stage2(rows, config)
