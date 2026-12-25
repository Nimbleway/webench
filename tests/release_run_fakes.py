"""Shared setup for the release run tests: a repo root whose dataset trains the golden tool table, a baseline that
serves given files, and a runtime that records what it was asked to make."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tests.fixtures import FakeClock
from tests.judge_fakes import FakeJudge, scorer
from tests.router_fakes import (
    GOLDEN_RELEASE_TOML,
    GOLDEN_TOOL_TABLE,
    INPUT_FILES,
    row,
    write_golden_datasets,
    write_jsonl,
    write_manifest,
    write_release,
)
from tests.test_validation_commands import CAPS, FOUR_PER_TOOL, PICKS, SETTINGS
from tests.validation_fakes import RELEASES, FakeBaseline, FakeProbe, FakeWheels, Workers, built_from_nothing, data_sets
from webench.api.release_run import ReleaseRunOutcome, ReleaseRunRequest, release_run
from webench.built_from import BUILT_FROM_FILE
from webench.hashing import sha256_hex
from webench.scoring.web_evals import WebEvalsScorer
from webench.validation.candidate_build import Baseline, BuildPorts
from webench.validation.commands import ValidationRuntime

FIRST_DAY = datetime(2027, 3, 1, 12, 0, tzinfo=UTC)
NEXT_DAY = datetime(2027, 3, 2, 12, 0, tzinfo=UTC)
PAIRS = 48
"""Two test questions for each of four tools, asked by two models on each of three sides: base, candidate, alone."""

ROUTER_EVAL = '\n[router_eval]\nbenchmark_test = "test.jsonl"\nseed = 0\nresamples = 50\n\n'
RELEASE = GOLDEN_RELEASE_TOML + ROUTER_EVAL + CAPS
TEST_ROWS = [
    row("alpha", "search", "Who discovered penicillin?", split="test"),
    row("alpha", "research", "Write a report comparing the top 5 phone makers", split="test"),
    row("zeta", "extract", "Extract the title from https://example.org/page/7", split="test"),
    row("zeta", "browse", "Go to https://example.org and click the signup button", split="test"),
]


class ServedBaseline(FakeBaseline):
    """A FakeBaseline whose releases ship ``served``'s bytes for those files, each pinned by the release's manifest."""

    def __init__(self, served: Mapping[str, bytes] | None = None, *, latest: str = "0.18.0") -> None:
        super().__init__(latest=latest)
        self.served = dict(served or {})

    def fetch(self, version: str, cache: Path) -> Baseline:
        self.release = RELEASES[version]
        baseline = super().fetch(version, cache)
        manifest = json.loads((baseline.data / "manifest.json").read_bytes())
        for name, data in self.served.items():
            (baseline.data / name).write_bytes(data)
            manifest[name.removesuffix(".json")]["sha256"] = sha256_hex(data)
        (baseline.data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return baseline


def golden_baseline(old: bytes = b"", new: bytes = b"", *, latest: str = "0.18.0") -> ServedBaseline:
    """A baseline shipping the table the dataset trains, dated 2026-11-24, with ``old`` replaced by ``new`` once."""
    table = GOLDEN_TOOL_TABLE.read_bytes()
    assert old in table
    return ServedBaseline({"tool_table.json": table.replace(old, new, 1)}, latest=latest)


class HookedWheels(FakeWheels):
    """A FakeWheels that calls ``on_build`` before each build."""

    def __init__(self, on_build: Callable[[], None]) -> None:
        super().__init__()
        self.on_build = on_build

    def build(self, tree: Path, out: Path) -> Path:
        self.on_build()
        return super().build(tree, out)


@dataclass
class Outside:
    """The outside world of one attempt. ``started`` and ``scorers`` count the worker pools and scorers made;
    ``on_start`` is called before each pool is."""

    day: datetime = FIRST_DAY
    workers: Workers = field(default_factory=Workers)
    judge: FakeJudge = field(default_factory=FakeJudge)
    baseline: ServedBaseline = field(default_factory=ServedBaseline)
    wheels: FakeWheels = field(default_factory=FakeWheels)
    on_start: Callable[[], None] = lambda: None
    started: int = 0
    scorers: int = 0

    def start(self, *_: Any) -> Workers:
        self.on_start()
        self.started += 1
        return self.workers

    def scorer(self, env: Any, policy: Any) -> WebEvalsScorer:
        self.scorers += 1
        return scorer(self.judge, policy=policy)

    def runtime(self) -> ValidationRuntime:
        return ValidationRuntime(
            start=self.start,
            scorer=self.scorer,
            clock=FakeClock(self.day),
            versions=lambda: {"webench": "0.1.0"},
            builds=BuildPorts(baseline=self.baseline, wheels=self.wheels),
            probe=lambda root: FakeProbe(),
        )

    def asked(self) -> list[tuple[str, str]]:
        """Every (agent config, question) asked."""
        return [(name, job.prompt_id) for name, worker in self.workers.sessions.items() for job in worker.jobs]


def make_root(root: Path) -> Path:
    """A repo root with the agent settings, the suite, release.toml, and the golden dataset with test rows in data/."""
    data_sets(root, [*PICKS, *FOUR_PER_TOOL])
    (root / "agent_configs.toml").write_text(SETTINGS)
    write_release(root / "release.toml", RELEASE)
    write_golden_datasets(root / "data")
    write_test_rows(root, TEST_ROWS)
    built_from_nothing(root)
    return root


def write_test_rows(root: Path, rows: list[dict[str, Any]]) -> None:
    write_jsonl(root / "data" / "test.jsonl", rows)
    write_manifest(root / "data", [*INPUT_FILES, "test.jsonl"])


def release_request(root: Path, **over: Any) -> ReleaseRunRequest:
    fields: dict[str, Any] = {"datasets": str(root / "data"), "suite": "fresh", "out": root / "out"}
    return ReleaseRunRequest.model_validate(
        {**fields, "cache": root / ".cache", "built_from": root / BUILT_FROM_FILE, **over}
    )


def attempt(root: Path, outside: Outside, **over: Any) -> ReleaseRunOutcome:
    return release_run(root, release_request(root, **over), {}, outside.runtime())


def stop_at_the_cap(root: Path) -> list[tuple[str, str]]:
    """A first attempt on FIRST_DAY that its spend cap stops; the (agent config, question) pairs it asked."""
    outside = Outside()
    outcome = attempt(root, outside, max_usd=0.10)
    assert outcome.result.result == "incomplete" and 0 < len(outside.asked()) < PAIRS
    return outside.asked()


def written(root: Path, name: str) -> dict[str, Any]:
    """A JSON file of the run's folder."""
    data: dict[str, Any] = json.loads((root / "out" / name).read_bytes())
    return data


def snapshot(out: Path) -> dict[str, tuple[bytes | None, int]]:
    """Every file under ``out`` with its bytes and write time, and every folder; lock files and their folders aside."""
    found: dict[str, tuple[bytes | None, int]] = {}
    for path in sorted(out.rglob("*")):
        name = path.relative_to(out)
        if any("lock" in part for part in name.parts):
            continue
        found[str(name)] = (path.read_bytes(), path.stat().st_mtime_ns) if path.is_file() else (None, 0)
    return found
