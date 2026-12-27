"""What each test of ``webench router curve`` trains on and scores.

Only benchmark rows are scored: the training rows whose source isn't one of the release's extra sources. A fold's
training rows never hold a question the fold scores, compared as the depth model's build compares questions.
"""

import random
from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from itertools import product

from webench.errors import CurveFamilyIsASource, NoRowsToScore
from webench.models import Record
from webench.release import Stage2Release, ToolTableRelease
from webench.router.eval import DEPTH_TOOLS
from webench.router.rows import TrainingRow, training_inputs, training_rows
from webench.router.stage2_rows import Stage2Row, question_rows, same_question, stage2_inputs, v1_rows
from webench.storage import Dataset


class Training(Record):
    """The rows one fold's routers train on."""

    table: tuple[TrainingRow, ...]
    depth: tuple[TrainingRow, ...]
    """The depth model's, less the question runs'."""
    questions: tuple[Stage2Row, ...] = ()


class Fold(Record):
    scored: tuple[TrainingRow, ...]
    training: Training
    no_depth: str | None = None
    """Why a depth model may not be fitted on these rows; none when one may."""


Draws = tuple[tuple[Fold, ...], ...]
"""Per draw, its folds: together they score every benchmark row once."""


class CurveRows(Record):
    """Every row the release's routers train on, and how its sources group into families."""

    table: tuple[TrainingRow, ...]
    depth: tuple[TrainingRow, ...] | None
    """None when the release has no depth model."""
    questions: tuple[Stage2Row, ...]
    extra_sources: frozenset[str]
    family_names: dict[str, str]
    """The family of each source the release lists in one."""

    def family(self, row: TrainingRow) -> str:
        return self.family_names.get(row.source, row.source)

    @property
    def some_only_train(self) -> bool:
        """Whether an extra source's or a question run's row trains any router."""
        return bool(self.questions) or any(row.source in self.extra_sources for row in self.all_rows)

    @cached_property
    def benchmark(self) -> tuple[TrainingRow, ...]:
        return tuple(row for row in self.table if row.source not in self.extra_sources)

    @cached_property
    def families(self) -> dict[str, tuple[TrainingRow, ...]]:
        """The benchmark rows by family, in name order."""
        names = sorted({self.family(row) for row in self.benchmark})
        return {name: tuple(row for row in self.benchmark if self.family(row) == name) for name in names}

    @cached_property
    def depth_rows(self) -> frozenset[TrainingRow]:
        return frozenset(self.depth or ())

    @cached_property
    def all_rows(self) -> frozenset[TrainingRow]:
        """Every row that trains either router, less the question runs'."""
        return self.depth_rows.union(self.table)

    def training(self, table: tuple[TrainingRow, ...]) -> Training:
        """``table``'s rows, and those of them the depth model trains on too."""
        return Training(table=table, depth=tuple(row for row in table if row in self.depth_rows))


def curve_rows(
    dataset: Dataset, table: ToolTableRelease, stage2: Stage2Release | None, families: Mapping[str, tuple[str, ...]]
) -> CurveRows:
    """The rows the build trains each router on. NoRowsToScore when none is a benchmark row; CurveFamilyIsASource when
    one's source has the name of a family that doesn't list it."""
    depth: tuple[TrainingRow, ...] | None = None
    questions: tuple[Stage2Row, ...] = ()
    extra_sources = frozenset(table.extra_sources)
    if stage2 is not None:
        inputs = stage2_inputs(dataset, stage2)
        depth, questions = v1_rows(inputs, stage2), tuple(question_rows(inputs, stage2))
        extra_sources |= frozenset(stage2.extra_sources)
    rows = CurveRows(
        table=training_rows(training_inputs(dataset, table), table),
        depth=depth,
        questions=questions,
        extra_sources=extra_sources,
        family_names={source: name for name, sources in families.items() for source in sources},
    )
    if not rows.benchmark:
        raise NoRowsToScore("benchmark")
    sources = {row.source for row in rows.all_rows}
    for name, members in families.items():
        if name in sources and name not in members:
            raise CurveFamilyIsASource(name)
    return rows


def _held_out(
    rows: CurveRows, scored: Sequence[TrainingRow], *, family: str | None = None, benchmark_only: bool = False
) -> Fold:
    """``scored`` by routers trained on every other row, less ``family``'s and every repeat of a scored question."""
    asked = {same_question(row.query) for row in scored}

    def trains(row: TrainingRow) -> bool:
        if benchmark_only and row.source in rows.extra_sources:
            return False
        return rows.family(row) != family and same_question(row.query) not in asked

    questions = () if benchmark_only else rows.questions
    return Fold(
        scored=tuple(scored),
        training=Training(
            table=tuple(filter(trains, rows.table)),
            depth=tuple(filter(trains, rows.depth or ())),
            questions=tuple(row for row in questions if same_question(row.query) not in asked),
        ),
    )


def random_folds(rows: CurveRows, folds: int, seed: int) -> tuple[Fold, ...]:
    """The shuffled benchmark rows in ``folds`` folds, or one per row when there are fewer rows than that."""
    shuffled = random.Random(seed).sample(rows.benchmark, len(rows.benchmark))
    return tuple(_held_out(rows, shuffled[start::folds]) for start in range(min(folds, len(shuffled))))


def family_folds(rows: CurveRows, *, benchmark_only: bool = False) -> tuple[Fold, ...]:
    """One fold per family, in the order of ``rows.families``."""
    return tuple(
        _held_out(rows, scored, family=name, benchmark_only=benchmark_only) for name, scored in rows.families.items()
    )


def _hold_both(rows: Sequence[TrainingRow]) -> bool:
    return {row.vertical for row in rows}.issuperset(DEPTH_TOOLS)


def _drawn(rows: CurveRows, fold: Fold, draw: Callable[[], tuple[TrainingRow, ...]], *, can_hold_both: bool) -> Fold:
    """``fold`` trained on a draw of its rows. The draw is repeated until the depth model's rows in it hold both tools
    the model decides between, unless no draw can (``can_hold_both``, judged on those same rows)."""
    training = rows.training(draw())
    while can_hold_both and not _hold_both(training.depth):
        training = rows.training(draw())
    return Fold(
        scored=fold.scored,
        training=training,
        no_depth=None if can_hold_both else f"in some fold no draw can hold both {' and '.join(DEPTH_TOOLS)} rows",
    )


def _fewer_families(rows: CurveRows, fold: Fold, count: int, rng: random.Random) -> Fold:
    pool = rows.training(fold.training.table)
    others = [name for name in rows.families if name != rows.family(fold.scored[0])]

    def draw() -> tuple[TrainingRow, ...]:
        names = set(rng.sample(others, count))
        return tuple(row for row in pool.table if rows.family(row) in names)

    holders = [{rows.family(row) for row in pool.depth if row.vertical == tool} for tool in DEPTH_TOOLS]
    return _drawn(rows, fold, draw, can_hold_both=any(len(set(names)) <= count for names in product(*holders)))


def _same_rows(rows: CurveRows, fold: Fold, size: int, rng: random.Random) -> Fold:
    pool = rows.training(fold.training.table)

    def draw() -> tuple[TrainingRow, ...]:
        return tuple(pool.table[i] for i in sorted(rng.sample(range(len(pool.table)), size)))

    return _drawn(rows, fold, draw, can_hold_both=size >= len(DEPTH_TOOLS) and _hold_both(pool.depth))


def fewer_families(rows: CurveRows, folds: Sequence[Fold], count: int, draws: int, rng: random.Random) -> Draws:
    """Each of ``folds``, one per family, trained on its rows of ``count`` whole families, drawn anew for each fold."""
    return tuple(tuple(_fewer_families(rows, fold, count, rng) for fold in folds) for _ in range(draws))


def same_rows(rows: CurveRows, folds: Sequence[Fold], fewer: Draws, rng: random.Random) -> Draws:
    """Beside each draw of ``fewer``, each of ``folds`` trained on as many of its rows, whatever their family."""
    return tuple(
        tuple(_same_rows(rows, fold, len(drawn.training.table), rng) for fold, drawn in zip(folds, draw, strict=True))
        for draw in fewer
    )
