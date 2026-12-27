"""What a router release run uses, read from ``release.toml`` at the repo root.

The file specifies provider tiers, training inputs, fitting settings, source licences
and validation spending caps and gate thresholds. Unknown keys are refused.
"""

from collections import Counter
from functools import partial
from itertools import chain
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from web_router.routing.contract import ToolName
from web_router.routing.data_driven.features import FEATURES
from web_router.routing.data_driven.stage2_features import STAGE2_FEATURES

from webench.check.thresholds import CheckRelease
from webench.cli.paths import NotInRepoError, repo_root
from webench.errors import UnreadableRelease
from webench.hashing import canonical_json, sha256_hex
from webench.models import Record
from webench.toml_files import load_toml_model
from webench.validation.thresholds import Thresholds

RELEASE_FILE = "release.toml"


class SourceInfo(Record):
    """One training source, as the tool table records it. ``license`` overrides the rows' own when set."""

    version: str
    license: str | None = None


BENCHMARK_SETS = ("benchmark_test", "benchmark_held_out_sources")
"""The names ``webench router eval`` gives the benchmark's own sets."""


def _each_once[T: (str, int, float)](names: tuple[T, ...]) -> tuple[T, ...]:
    if twice := sorted(name for name, count in Counter(names).items() if count > 1):
        raise ValueError(f"{twice} listed twice; list each once")
    return names


def _tools_web_router_routes_to(labels: tuple[str, ...]) -> tuple[str, ...]:
    tools = get_args(ToolName)
    if unknown := [label for label in labels if label not in tools]:
        raise ValueError(f"web_router has no tool {unknown}; it has {sorted(tools)}")
    return labels


class TrainingRowsRelease(Record):
    """Which rows of the V1 dataset's input files train a file.

    A row trains when it's a ``benchmark_slice`` row of the ``train`` split, or a row of one of ``extra_sources``
    (generated, label-checked sets) whose label check didn't disagree; then any ``excluded_sources`` row is dropped.
    """

    version: str
    inputs: tuple[str, ...] = Field(min_length=1)
    """The input files, read in this order from the dataset."""
    labels: tuple[str, ...] = Field(min_length=1)
    benchmark_slice: str
    extra_sources: tuple[str, ...] = ()
    excluded_sources: tuple[str, ...] = ()

    def training_settings_sha256(self) -> str:
        """Pin the parsed target section, including fitting defaults and ordered input lists."""
        settings = self.model_dump(mode="json")
        if settings.get("regularization_c") == float("inf"):
            settings["regularization_c"] = "inf"
        return sha256_hex(canonical_json(settings))

    @field_validator("inputs", "labels")
    @classmethod
    def _listed_once(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        return _each_once(names)

    @field_validator("labels")
    @classmethod
    def _labels_web_router_routes_to(cls, labels: tuple[str, ...]) -> tuple[str, ...]:
        return _tools_web_router_routes_to(labels)


class ToolTableRelease(TrainingRowsRelease):
    """How the tool table is trained: counts of the training rows by web_router's feature values."""

    features: tuple[str, ...] = Field(min_length=1)
    """web_router's feature names, most important first: a rare key backs off by dropping the last one."""
    min_count: int = Field(ge=1)
    sources: dict[str, SourceInfo]

    @field_validator("features")
    @classmethod
    def _features_web_router_has(cls, features: tuple[str, ...]) -> tuple[str, ...]:
        _each_once(features)
        if unknown := [name for name in features if name not in FEATURES]:
            raise ValueError(f"web_router has no feature {unknown}; it has {sorted(FEATURES)}")
        return features


class Stage2Release(TrainingRowsRelease):
    """How the search-or-research model is fitted: a logistic regression over the training rows' words, word pairs
    and one-hot feature values, the rows weighted to balance the labels.

    It trains on the V1 rows (``inputs``, as the tool table picks them) and on the question runs' rows
    (``v2/<run>/kept.jsonl``), if any, whose label is the tool they were written for. A question-run row that repeats
    a ``test_question_runs`` question, or an earlier question-run row, is left out.
    """

    question_runs: tuple[str, ...] = ()
    """The question runs whose rows train, read in this order."""
    test_question_runs: tuple[str, ...] = ()
    """Held-out question runs: read only to drop the training rows that repeat one of their questions."""
    features: tuple[str, ...] = Field(min_length=1)
    """web_router's stage-2 feature names, one-hot encoded in this order."""
    research_label: str
    """The label that means "needs research"; every other label means "no"."""
    question_weight: float = Field(gt=0, allow_inf_nan=False)
    """A question-run row's weight, relative to a V1 row's."""
    min_term_rows: int = Field(ge=1)
    """A word or pair is weighed only when at least this many training rows hold it."""
    regularization_c: float = Field(gt=0)
    """The inverse of the L2 penalty's strength."""
    max_iterations: int = Field(ge=1)
    tolerance: float = Field(gt=0, allow_inf_nan=False)
    threshold: float = Field(gt=0, lt=1)
    """Above it the router runs research, at or below it search; fixed, not tuned."""

    @field_validator("question_runs", "test_question_runs")
    @classmethod
    def _runs_once(cls, runs: tuple[str, ...]) -> tuple[str, ...]:
        return _each_once(runs)

    @field_validator("features")
    @classmethod
    def _stage2_features_web_router_has(cls, features: tuple[str, ...]) -> tuple[str, ...]:
        _each_once(features)
        if unknown := [name for name in features if name not in STAGE2_FEATURES]:
            raise ValueError(f"web_router has no stage-2 feature {unknown}; it has {sorted(STAGE2_FEATURES)}")
        return features

    @model_validator(mode="after")
    def _research_is_a_label_and_test_runs_never_train(self) -> "Stage2Release":
        if self.research_label not in self.labels:
            raise ValueError(f"research_label {self.research_label!r} isn't one of labels {list(self.labels)}")
        if both := sorted(set(self.question_runs) & set(self.test_question_runs)):
            raise ValueError(f"{both} in both question_runs and test_question_runs; a test run never trains")
        return self


class RouterEvalRelease(Record):
    """What ``webench router eval`` scores a candidate on, each file pinned by the dataset's manifest.

    ``benchmark_test`` is the V1 file whose ``tool_table.benchmark_slice`` rows of the ``test`` split are scored as
    they are, and again with each source held out of training. Each named set in ``sets`` is scored too: its files'
    rows pooled, each labelled by ``vertical`` or ``tool``, a repeated question scored once.
    """

    benchmark_test: str
    sets: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    seed: int = 0
    """The bootstrap's seed: the same seed gives the same intervals."""
    resamples: int = Field(default=1000, ge=1)

    @field_validator("sets")
    @classmethod
    def _sets_have_files_and_their_own_names(cls, sets: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        if reserved := sorted(set(sets) & set(BENCHMARK_SETS)):
            raise ValueError(f"{reserved} name a benchmark set; pick another name")
        if empty := sorted(name for name, files in sets.items() if not files):
            raise ValueError(f"{empty} name no file")
        for files in sets.values():
            _each_once(files)
        return sets


class RouterCurveRelease(Record):
    """How ``webench router curve`` measures whether the router learns the need or the source: folds, draws, and the
    numbers of sources and model sizes it tries."""

    families: dict[str, tuple[str, ...]] = Field(default_factory=dict)
    """Sources that count as one, by the family's name: one maker, one page set or one generator. A source in none is
    a family of its own."""
    folds: int = Field(default=10, ge=2)
    """Random folds of the benchmark rows."""
    family_counts: tuple[Annotated[int, Field(ge=1)], ...] = ()
    """How many families train in the test of more sources against more rows."""
    draws: int = Field(default=5, ge=1)
    """Seeded draws per number of families."""
    regularization_c: tuple[Annotated[float, Field(gt=0, allow_inf_nan=False)], ...] = ()
    """The depth model's sizes to try, as the inverse of the L2 penalty's strength."""
    feature_counts: tuple[Annotated[int, Field(ge=1)], ...] = ()
    """The tool table's sizes to try: its first N features."""
    seed: int = 0
    resamples: int = Field(default=1000, ge=1)

    @field_validator("families")
    @classmethod
    def _source_in_one_family(cls, families: dict[str, tuple[str, ...]]) -> dict[str, tuple[str, ...]]:
        _each_once(tuple(chain.from_iterable(families.values())))
        return families

    @field_validator("family_counts", "regularization_c", "feature_counts")
    @classmethod
    def _tried_once(cls, numbers: tuple[float, ...]) -> tuple[float, ...]:
        return _each_once(numbers)


class RouterE2ERelease(Record):
    """How ``webench router e2e`` draws its intervals: the paired bootstrap against always-search and the random
    split at a router's own research share both use ``seed`` and ``resamples``."""

    seed: int = 0
    resamples: int = Field(default=2000, ge=1)


class StageCaps(Record):
    """What a validation stage may spend by default, in USD: answers and judging of the questions it adds to the stage
    before, over every attempt. ``--max-usd`` overrides it."""

    pilot: float = Field(gt=0, allow_inf_nan=False)
    half: float = Field(gt=0, allow_inf_nan=False)
    full: float = Field(gt=0, allow_inf_nan=False)


class ValidationRelease(Record):
    max_usd: StageCaps | None = None
    gate: Thresholds = Field(default_factory=Thresholds)
    # What judging one answer costs, in USD: the plan's estimate adds it per answer, and answering holds it back from
    # the cap for each answer made, so the cap leaves room to judge every answer it paid for.
    judge_usd_per_answer: float = Field(default=0.04, ge=0, allow_inf_nan=False)


class BenchmarkRelease(Record):
    """What `webench benchmark` asks: each tool's suite, on every vendor config the run picks by default, and what it
    reserves for judging each answer before any is asked."""

    suites: dict[Literal["search", "research"], str] = Field(min_length=1)
    judge_estimate_usd: float = Field(gt=0, allow_inf_nan=False)


ARM_PATTERN = r"^[a-z0-9][a-z0-9_-]*\.[a-z]+@[a-z]+$"
"""A vendor config's name without a variant: ``vendor.tool@tier``."""


def arm_tool(arm: str) -> str:
    """The tool of an arm's name: ``search`` for ``exa.search@low``."""
    return arm.split("@", 1)[0].split(".", 1)[1]


class MethodTableRelease(Record):
    """Which benchmarked vendor configs become method-table rows, in output order.

    Each listed arm's quality, cost and latency come from the boards; its WebRouter mode or effort is derived from the
    config's params in vendor_configs.toml. Rows of ``carried_tools`` are copied from the previous release's table.
    """

    version: str
    measured: str
    """The label WebRouter shows in its routing reasons."""
    carried_tools: tuple[ToolName, ...] = ()
    min_attempted_share: float = Field(ge=0.9, le=1)
    """An arm needs this share of its tool's questions asked (answered, or failed by the vendor)."""
    min_judged_share: float = Field(ge=0.9, le=1)
    """An arm needs this share of its answers judged: its quality is the mean over the judged ones only."""
    arms: tuple[Annotated[str, Field(pattern=ARM_PATTERN)], ...] = Field(min_length=1)

    @field_validator("arms", "carried_tools")
    @classmethod
    def _each_once(cls, names: tuple[str, ...]) -> tuple[str, ...]:
        if twice := sorted(name for name, count in Counter(names).items() if count > 1):
            raise ValueError(f"{twice} listed twice; list each once")
        return names

    @model_validator(mode="after")
    def _no_arm_of_a_carried_tool(self) -> "MethodTableRelease":
        if carried := [arm for arm in self.arms if arm_tool(arm) in self.carried_tools]:
            raise ValueError(f"{carried} are of a carried tool; drop them, or stop carrying the tool")
        return self


class Release(Record):
    """Each target's settings; a target whose table is missing can't be built from this release."""

    tool_table: ToolTableRelease | None = None
    stage2: Stage2Release | None = None
    router_eval: RouterEvalRelease | None = None
    router_curve: RouterCurveRelease | None = None
    router_e2e: RouterE2ERelease = Field(default_factory=RouterE2ERelease)
    validation: ValidationRelease | None = None
    method_table: MethodTableRelease | None = None
    check: CheckRelease | None = None
    benchmark: BenchmarkRelease | None = None

    @model_validator(mode="after")
    def _curve_tries_no_more_features_than_the_table_has(self) -> "Release":
        if self.router_curve is None or self.tool_table is None:
            return self
        features = len(self.tool_table.features)
        if over := [count for count in self.router_curve.feature_counts if count > features]:
            raise ValueError(f"router_curve.feature_counts {over} are more than tool_table's {features} features")
        return self


CHECK_RELEASE_PATH = f"check the path given as --release ({RELEASE_FILE} when none is)"


def read_release_bytes(path: Path) -> bytes:
    """The release file's bytes, read once so the bytes parsed are the bytes hashed; UnreadableRelease when there's
    no file there to read."""
    try:
        return path.read_bytes()
    except FileNotFoundError as e:
        raise UnreadableRelease(str(path), "no release file there", next_step=CHECK_RELEASE_PATH) from e
    except IsADirectoryError as e:
        raise UnreadableRelease(str(path), "a directory, not a release file", next_step=CHECK_RELEASE_PATH) from e
    except OSError as e:
        raise UnreadableRelease(str(path), f"can't be read ({e.strerror})") from e


def parse_release(data: bytes, path: Path) -> Release:
    """The release in ``data``, read from ``path``; UnreadableRelease naming the file and the bad key when it can't
    be used."""
    return load_toml_model(path, Release, partial(UnreadableRelease, str(path)), data=data)


def read_release(path: Path) -> Release:
    """The release at ``path`` (``read_release_bytes``, then ``parse_release``)."""
    return parse_release(read_release_bytes(path), path)


class _ValidationTable(BaseModel):
    """A release file read for ``[validation]`` alone: the other tables are ignored, not checked."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    validation: ValidationRelease | None = None


class _CheckTable(BaseModel):
    """A release file read for ``[check]`` alone: the other tables are ignored, not checked."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    check: CheckRelease = Field(default_factory=CheckRelease)


def _absent(path: Path) -> bool:
    """Whether nothing is at ``path``. A dangling link or a folder is something, so reading it is refused rather
    than taken as no release file."""
    try:
        path.lstat()
    except FileNotFoundError:
        return True
    except OSError as e:
        raise UnreadableRelease(str(path), f"can't be read ({e.strerror})") from e
    return False


def read_validation_release(path: Path, *, required: bool = False, data: bytes | None = None) -> ValidationRelease:
    """The ``[validation]`` table of the release file at ``path``, read alone (a validation needs nothing else of
    it): no spend caps and default gate thresholds when the table isn't there, or the file isn't and isn't
    ``required``. UnreadableRelease for a required file that can't be read, an unknown key or a value out of range.
    ``data`` is the file's bytes when the caller has read them already."""
    if data is None and not required and _absent(path):
        return ValidationRelease()
    data = read_release_bytes(path) if data is None else data
    table = load_toml_model(path, _ValidationTable, partial(UnreadableRelease, str(path)), data=data)
    return table.validation or ValidationRelease()


def read_check_release(path: Path | None = None, *, root: Path | None = None) -> CheckRelease:
    """Read only [check]. With no explicit file, use root/release.toml if present."""
    if path is None:
        if root is None:
            try:
                root = repo_root()
            except NotInRepoError:
                return CheckRelease()
        path = root / RELEASE_FILE
        if _absent(path):
            return CheckRelease()
    return load_toml_model(
        path, _CheckTable, partial(UnreadableRelease, str(path)), data=read_release_bytes(path)
    ).check
