"""A recorded release result is about the released tables its candidate was compared with: one WebRouter version can
resolve to a newer ``webrouter-data-driven`` later, and the candidate is then checked again."""

import contextlib
import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    Outside,
    ServedBaseline,
    attempt,
    golden_baseline,
    make_root,
    written,
)
from tests.release_run_targets_fakes import RESULTS, StoredOutside
from tests.storage_fakes import MemoryStore
from tests.test_release_report import stage
from tests.test_release_report_own_candidate import report_command, reported_candidate
from tests.test_release_run_own_candidate import COUNTS, OTHER_COUNTS, RESULT_FILES, result_files, uploads
from tests.test_release_run_recovery import unconfigured
from tests.test_release_run_upload import BUILT, RECORDS, assert_finished_upload
from tests.test_validation_final_failures import FailsForGood
from tests.validation_fakes import Workers
from webench.errors import ScorerNotConfigured, StageMismatch
from webench.hashing import canonical_json, sha256_hex
from webench.validation.candidate_build import TABLES_PACKAGE, Baseline

FIRST, NEWER = "0.2.0", "0.3.0"
THE_CANDIDATES = golden_baseline().served
"""Tables that say what the candidate's do, so it is unchanged against them."""
OTHERS = golden_baseline(COUNTS, OTHER_COUNTS).served
ALONE_PAIRS = PAIRS // 3
"""The questions asked of the agents without a web tool: no release of the tables changes their answers."""

RECORD_FIELDS = {"schema_version", "trained_at", "baseline", "inputs"}
INPUT_FIELDS = {
    *("targets", "models", "datasets_manifest", "release_file", "suite", "agent_configs", "boards", "vendor_configs"),
    "libraries",
}
RESULT_FIELDS = {
    *("schema_version", "result", "failures", "notes", "stopped", "failed", "lost", "not_asked", "baseline"),
    *("candidate_release", "unchanged_candidate", "replaced", "kept", "spent_usd", "budget_bound_usd", "stages"),
}
OUTCOME_FIELDS = {
    *("schema_version", "stage", "answered", "failed", "lost", "not_asked", "stopped", "scored", "unscored"),
    *("judge_failed", "passed", "unfinished", "max_usd", "estimate_usd", "spend", "spend_by_config", "baseline"),
    "candidate_release",
}


class TablesRelease(ServedBaseline):
    """A baseline whose WebRouter takes its tables from ``webrouter-data-driven``, which it resolves to ``tables``
    today. Each release of them is unpacked apart, as ``PyPI`` does."""

    def __init__(self, tables: str, served: Mapping[str, bytes]) -> None:
        super().__init__(served)
        self.package, self.tables = TABLES_PACKAGE, tables

    def fetch(self, version: str, cache: Path) -> Baseline:
        baseline = super().fetch(version, cache / self.tables)
        manifest = {**baseline.manifest(), "version": self.tables}
        (baseline.data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        sdist = {"sdist_version": self.tables, "sdist_sha256": sha256_hex(self.tables.encode())}
        return baseline.model_copy(update=sdist)


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def first_tables(verdict: str) -> TablesRelease:
    """The first tables release, against which the candidate ends in ``verdict``."""
    return TablesRelease(FIRST, THE_CANDIDATES if verdict == "unchanged" else OTHERS)


def recorded_over(root: Path, verdict: str, store: MemoryStore, *stages: str) -> None:
    """A release run against the first tables release, uploaded, that ends in ``verdict``; then the later stages."""
    workers = FailsForGood(side="candidate") if verdict == "gate_failed" else Workers()
    outside = StoredOutside(store=store, baseline=first_tables(verdict), workers=workers)
    assert attempt(root, outside, results=RESULTS).result.result == verdict
    for name in stages:
        assert stage(root, name, Outside(baseline=first_tables(verdict))).passed


def as_recorded_before(root: Path) -> None:
    """Rewrite the run's records as webench wrote them before a result held its tables release: with the fields of
    then, and the candidate under the id of its files and the WebRouter version alone."""
    out = root / "out"
    files = written(root, "candidate/candidate.json")["files"]
    now, then = reported_candidate(root), sha256_hex(canonical_json({"baseline": "0.18.0", "files": files}))[:12]
    fields = {out / "release_run.json": RECORD_FIELDS, out / "release_result.json": RESULT_FIELDS}
    fields |= dict.fromkeys((out / "validation" / "stages").glob("*/outcome.json"), OUTCOME_FIELDS)
    for path, known in fields.items():
        record = json.loads(path.read_text().replace(now, then))
        if "inputs" in record:
            record["inputs"] = {name: value for name, value in record["inputs"].items() if name in INPUT_FIELDS}
        path.write_text(json.dumps({name: value for name, value in record.items() if name in known}))


def of_the_builds(outside: Outside) -> list[tuple[str, str]]:
    """What was asked of the base and the candidate."""
    return sorted((name, question) for name, question in outside.asked() if not name.endswith("@alone"))


@pytest.mark.parametrize(
    ("before", "newer_ships", "now"),
    [
        pytest.param("unchanged", OTHERS, "passed", id="unchanged, then other tables"),
        pytest.param("passed", OTHERS, "passed", id="passed, then a version with the same tables"),
        pytest.param("passed", THE_CANDIDATES, "unchanged", id="passed, then the candidate's own tables"),
        pytest.param("gate_failed", OTHERS, "passed", id="gate failed, then a version with the same tables"),
        pytest.param("unchanged", THE_CANDIDATES, "unchanged", id="unchanged, then a version with the same tables"),
    ],
)
def test_a_result_about_an_older_tables_release_is_checked_again_as_in_a_fresh_folder(
    root: Path, before: str, newer_ships: Mapping[str, bytes], now: str
) -> None:
    store, newer = MemoryStore(), TablesRelease(NEWER, newer_ships)
    recorded_over(root, before, store)

    again, fresh = StoredOutside(store=store, baseline=newer), StoredOutside(baseline=newer)
    result = attempt(root, again, results=RESULTS, cache=root / "again-cache").result
    expected = attempt(root, fresh, out=root / "fresh", cache=root / "fresh-cache").result

    assert (result.result, expected.result) == (now, now)
    assert of_the_builds(again) == of_the_builds(fresh)
    assert result.candidate_release == expected.candidate_release
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | set(RESULT_FILES))

    held, third = result_files(root), StoredOutside(store=store, baseline=newer)
    assert attempt(root, third, results=RESULTS).result == result
    assert (third.started, third.scorers) == (0, 0) and result_files(root) == held


@pytest.mark.parametrize("before", ["passed", "gate_failed"])
def test_the_candidate_is_built_over_the_newer_tables_though_the_cache_holds_its_build_over_the_older(
    root: Path, before: str
) -> None:
    store = MemoryStore()
    recorded_over(root, before, store)
    again = StoredOutside(store=store, baseline=TablesRelease(NEWER, OTHERS))
    result = attempt(root, again, results=RESULTS).result

    assert len(again.wheels.built) == 1
    assert json.loads(again.wheels.last_tree()["manifest.json"])["version"] == result.candidate_release
    assert (result.candidate_release or "").startswith(f"{NEWER}+")
    assert len(of_the_builds(again)) == PAIRS - ALONE_PAIRS


@pytest.mark.parametrize("verdict", ["passed", "unchanged"])
def test_a_key_missing_when_a_newer_tables_release_needs_a_pilot_leaves_the_result_and_its_upload(
    root: Path, verdict: str
) -> None:
    store = MemoryStore()
    recorded_over(root, verdict, store)
    held, uploaded = result_files(root), uploads(store)

    again = StoredOutside(store=store, baseline=TablesRelease(NEWER, OTHERS), judge=unconfigured())
    with pytest.raises(ScorerNotConfigured, match="VALAR_API_KEY"):
        attempt(root, again, results=RESULTS)

    assert again.asked() == [] and None not in held
    assert result_files(root) == held and uploads(store) == uploaded


def test_a_newer_tables_release_after_half_ran_neither_asks_anything_nor_loses_the_result(root: Path) -> None:
    """Half is about the older tables, so no pilot over the newer ones can share a verdict with it."""
    store = MemoryStore()
    recorded_over(root, "passed", store, "half")
    again = StoredOutside(store=store, baseline=TablesRelease(NEWER, OTHERS))
    with contextlib.suppress(StageMismatch):
        attempt(root, again, results=RESULTS)
    assert (again.asked(), again.judge.scored) == ([], [])
    assert None not in result_files(root)
    assert {"index.json", *RESULT_FILES} <= set(again.uploaded())


results_over_stages = pytest.mark.parametrize(
    ("verdict", "stages", "result"),
    [("passed", (), "passed"), ("unchanged", (), "unchanged"), ("passed", ("half",), "incomplete")],
    ids=["passed", "unchanged", "half ran"],
)


@results_over_stages
def test_a_result_about_the_tables_release_of_today_is_given_back_asks_nothing_and_needs_no_key(
    root: Path, verdict: str, stages: tuple[str, ...], result: str
) -> None:
    store = MemoryStore()
    recorded_over(root, verdict, store, *stages)
    again = StoredOutside(day=NEXT_DAY, store=store, baseline=first_tables(verdict), judge=unconfigured())
    outcome = attempt(root, again, results=RESULTS)
    assert (outcome.result.result, outcome.exit_code) == (result, 1 if stages else 0)
    assert (again.started, again.scorers, again.wheels.built) == (0, 0, [])
    assert_finished_upload(root, again.uploaded(), RECORDS | BUILT | set(RESULT_FILES))


@pytest.mark.parametrize("today", [FIRST, NEWER], ids=["the same tables", "newer tables"])
@results_over_stages
def test_a_result_recorded_without_a_tables_release_is_given_back_whichever_it_is_today(
    root: Path, verdict: str, stages: tuple[str, ...], result: str, today: str
) -> None:
    store = MemoryStore()
    recorded_over(root, verdict, store, *stages)
    as_recorded_before(root)
    candidate = reported_candidate(root)

    again = StoredOutside(store=store, baseline=TablesRelease(today, OTHERS), judge=unconfigured())
    outcome = attempt(root, again, results=RESULTS)

    assert (outcome.result.result, reported_candidate(root)) == (result, candidate)
    assert (again.started, again.scorers) == (0, 0)


@pytest.mark.parametrize("recorded", ["now", "before"], ids=["with its tables release", "without one"])
@pytest.mark.parametrize(
    ("verdict", "half", "result", "code"),
    [
        ("passed", None, "incomplete", 1),
        ("unchanged", None, "unchanged", 0),
        ("passed", "ran before", "incomplete", 1),
        ("passed", "ran since", "incomplete", 1),
    ],
    ids=["passed", "unchanged", "half ran before", "half ran since"],
)
def test_a_report_on_a_result_with_or_without_a_tables_release_keeps_its_result_and_exit_code(
    root: Path, verdict: str, half: str | None, result: str, code: int, recorded: str
) -> None:
    store = MemoryStore()
    recorded_over(root, verdict, store, *(("half",) if half == "ran before" else ()))
    if recorded == "before":
        as_recorded_before(root)
    if half == "ran since":
        stage(root, "half", Outside(baseline=first_tables(verdict)))
    candidate = reported_candidate(root)

    assert report_command(root, store) == code
    reported = written(root, "release_result.json")
    ran = [] if verdict == "unchanged" else ["pilot", *(["half"] if half else [])]
    assert (reported["result"], reported["stages"], reported_candidate(root)) == (result, ran, candidate)
