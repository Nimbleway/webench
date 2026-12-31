"""One release run is about one release of the tables: the ``webrouter-data-driven`` version its WebRouter takes when
the run starts. A newer one published while it runs is for the next run."""

import json
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import pytest

from tests.release_run_fakes import NEXT_DAY, PAIRS, attempt, golden_baseline, make_root, written
from tests.release_run_targets_fakes import RESULTS, StoredOutside, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import damage_file
from tests.test_release_run_own_candidate import COUNTS, OTHER_COUNTS, RESULT_FILES, table_of
from tests.test_release_run_tables_release import ALONE_PAIRS
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from tests.test_validation_baseline_layouts import new_webrouter
from tests.validation_fakes import FakePyPI, sdist_tar, shipped_tables
from webench.hashing import sha256_hex
from webench.validation.candidate_build import (
    TABLES_DATA_DIR,
    TABLES_PACKAGE,
    WEBROUTER_PACKAGE,
    BuildPorts,
    id_in_release,
)
from webench.validation.commands import ValidationRuntime
from webench.validation.pypi import PyPI

WEBROUTER = "0.20.0"
FIRST, NEWER = "0.2.0", "0.3.0"
FIRST_TABLE = golden_baseline(COUNTS, OTHER_COUNTS).served["tool_table.json"]
NEWER_TABLE = golden_baseline(COUNTS, b'{"": [1, 1, 4, 1, 7]}').served["tool_table.json"]
"""Neither says what the candidate's own table does, so it is piloted over both."""


def tables_sdist(version: str, table: bytes) -> bytes:
    """The ``webrouter-data-driven`` sdist of release ``version``, which ships ``table``."""
    files = shipped_tables(TABLES_DATA_DIR)
    data = TABLES_DATA_DIR.as_posix()
    manifest = json.loads(files[f"{data}/manifest.json"])
    manifest |= {"version": version, "tool_table": {**manifest["tool_table"], "sha256": sha256_hex(table)}}
    files |= {f"{data}/manifest.json": json.dumps(manifest).encode(), f"{data}/tool_table.json": table}
    return sdist_tar(f"webrouter_data_driven-{version}", files)


class TablesIndex(FakePyPI):
    """PyPI with a WebRouter that takes its tables from any ``webrouter-data-driven`` below 1.0, of which it has one
    release until ``publish``."""

    def __init__(self) -> None:
        webrouter = new_webrouter("webrouter-data-driven>=0.2,<1")
        first = tables_sdist(FIRST, FIRST_TABLE)
        super().__init__({(WEBROUTER_PACKAGE, WEBROUTER): webrouter, (TABLES_PACKAGE, FIRST): first}, latest=WEBROUTER)
        self.answers_left: int | None = None

    def publish(self) -> None:
        """A newer release of the tables, from the next question on."""
        self.sdists[(TABLES_PACKAGE, NEWER)] = tables_sdist(NEWER, NEWER_TABLE)

    def publish_after(self, questions: int) -> None:
        """``publish`` once it has answered which releases there are this many more times."""
        self.answers_left = questions

    def __call__(self, url: str) -> bytes:
        answer = super().__call__(url)
        if self.answers_left is not None and url.endswith(f"/{TABLES_PACKAGE}/json"):
            self.answers_left -= 1
            if not self.answers_left:
                self.publish()
        return answer


@dataclass
class IndexedOutside(StoredOutside):
    """A StoredOutside whose baselines come from ``index`` through webench's own PyPI client."""

    index: TablesIndex = field(default_factory=TablesIndex)

    def runtime(self) -> ValidationRuntime:
        builds = BuildPorts(baseline=PyPI(get=self.index), wheels=self.wheels, store=self.store)
        return replace(super().runtime(), builds=builds)


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def assert_everything_is_about(root: Path, tables: str, table: bytes) -> None:
    """The result, every stage it covers, both sides of the pilot and the files the candidate was compared with are
    about the release ``tables``, which ships ``table``."""
    result = written(root, "release_result.json")
    release = str(result["candidate_release"])
    assert result["tables_release"] == tables and release.startswith(f"{tables}+")
    for name in result["stages"]:
        assert written(root, f"validation/stages/{name}/outcome.json")["candidate_release"] == release
    build = written(root, f"validation/candidate/{id_in_release(release)}/build.json")
    assert (build["base_release"], build["sdist_version"], build["candidate_release"]) == (tables, tables, release)
    assert build["replaced"]["tool_table.json"]["old_sha256"] == sha256_hex(table)
    [model, *_] = written(root, "validation/stages/pilot/report.json")["models"]
    assert (model["base_config"]["release"], model["candidate_config"]["release"]) == (tables, release)


def routers_asked(root: Path) -> set[str]:
    """The router release of every agent config with a web tool that the validation folder was asked with."""
    configs = written(root, "validation/validation.json")["agent_configs"].values()
    return {config["release"] for config in configs if config["arm"] != "alone"}


newer_tables_after = pytest.mark.parametrize("questions", [1, 2, 3])


@newer_tables_after
def test_newer_tables_published_during_a_first_run_change_nothing_in_it(root: Path, questions: int) -> None:
    outside = IndexedOutside()
    outside.index.publish_after(questions)
    outcome = attempt(root, outside, results=RESULTS)

    assert (outcome.result.result, len(outside.asked())) == ("passed", PAIRS)
    assert_everything_is_about(root, FIRST, FIRST_TABLE)
    assert routers_asked(root) == {FIRST, outcome.result.candidate_release}
    built = [json.loads(tree["manifest.json"])["version"] for tree in outside.wheels.trees.values()]
    assert built == [outcome.result.candidate_release]
    assert_finished_upload(root, outside.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


@newer_tables_after
@pytest.mark.parametrize(
    ("stages", "verdict"), [((), "passed"), (("half",), "incomplete")], ids=["a passed pilot", "a passed half"]
)
def test_newer_tables_published_while_a_run_makes_a_damaged_file_again_change_nothing_in_it(
    root: Path, stages: tuple[str, ...], verdict: str, questions: int
) -> None:
    store, index = MemoryStore(), TablesIndex()
    first = attempt(root, IndexedOutside(store=store, index=index), results=RESULTS).result
    for name in stages:
        assert stage(root, name, IndexedOutside(index=index), baseline=WEBROUTER).passed
    damage_file(table_of(root), "deleted")

    index.publish_after(questions)
    again = IndexedOutside(day=NEXT_DAY, store=store, index=index)
    result = attempt(root, again, results=RESULTS).result

    assert (result.result, result.stages) == (verdict, ["pilot", *stages])
    assert result.candidate_release == first.candidate_release
    assert (again.asked(), again.judge.scored) == ([], [])
    assert_everything_is_about(root, FIRST, FIRST_TABLE)
    assert routers_asked(root) == {FIRST, first.candidate_release}
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))


@newer_tables_after
def test_newer_tables_published_during_a_dry_run_change_nothing_in_it(root: Path, questions: int) -> None:
    outside = IndexedOutside()
    outside.index.publish_after(questions)
    plan = planned(root, outside)

    assert plan.pilot is not None and plan.pilot.candidate_release.startswith(f"{FIRST}+")
    plans = [plan.pilot, *plan.later]
    assert [(each.base_release, each.candidate_release) for each in plans] == [
        (FIRST, plan.pilot.candidate_release)
    ] * 3
    built = [json.loads(tree["manifest.json"])["version"] for tree in outside.wheels.trees.values()]
    assert built == [plan.pilot.candidate_release]


def dry_run_then_run(root: Path, outside: IndexedOutside) -> None:
    plan = planned(root, outside)
    assert plan.pilot is not None and plan.pilot.answers_to_make == PAIRS - ALONE_PAIRS
    attempt(root, outside, results=RESULTS)


def run(root: Path, outside: IndexedOutside) -> None:
    attempt(root, outside, results=RESULTS)


@pytest.mark.parametrize("next_command", [run, dry_run_then_run], ids=["run", "dry run, then run"])
def test_the_next_run_checks_the_candidate_over_the_tables_published_while_the_last_one_asked(
    root: Path, next_command: Callable[[Path, IndexedOutside], None]
) -> None:
    store, index = MemoryStore(), TablesIndex()
    first = IndexedOutside(store=store, index=index, on_start=index.publish)
    assert attempt(root, first, results=RESULTS).result.result == "passed"
    assert_everything_is_about(root, FIRST, FIRST_TABLE)

    again = IndexedOutside(day=NEXT_DAY, store=store, index=index)
    next_command(root, again)
    assert len(again.asked()) == PAIRS - ALONE_PAIRS
    assert_everything_is_about(root, NEWER, NEWER_TABLE)
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | PILOTED | set(RESULT_FILES))
