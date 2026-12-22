"""Shared setup for the release run's optional files, uploads and plan: a repo root that can build all three router
files, a baseline that ships them, and an outside world with an object store."""

import json
import shutil
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from tests.method_table_fakes import CARRIED, RESEARCH, ROOT, SEARCH, board_file, metric
from tests.release_run_fakes import RELEASES, ROUTER_EVAL, Outside, ServedBaseline, make_root, release_request
from tests.router_fakes import (
    GOLDEN_RELEASE_TOML,
    GOLDEN_TOOL_TABLE,
    GOLDEN_TRAIN_ROWS,
    INPUT_FILES,
    row,
    write_jsonl,
    write_manifest,
)
from tests.storage_fakes import MemoryStore
from tests.test_router_eval import QUESTION_ROWS
from tests.test_router_eval import STAGE2 as STAGE2_SECTION
from tests.test_validation_commands import CAPS
from tests.validation_fakes import Workers
from webench.api.release_run import ReleaseRunPlan, plan_release_run
from webench.validation.candidate_build import Baseline, BuildPorts
from webench.validation.commands import ValidationRuntime

TOOL_TABLE, STAGE2, METHOD_TABLE = "tool_table.json", "stage2.json", "method_table.json"
SHIPPED = ("tool_table.json", "provider_table.json", "stage2.json", "method_table.json")
SECTIONS = {
    "tool_table": GOLDEN_RELEASE_TOML,
    "router_eval": ROUTER_EVAL,
    "stage2": STAGE2_SECTION,
    "method_table": f'\n[method_table]\nversion = "0.2.0"\nmeasured = "WebBench"\ncarried_tools = ["extract"]\n'
    f'min_attempted_share = 0.9\nmin_judged_share = 0.9\narms = ["{RESEARCH}", "{SEARCH}"]\n',
    "caps": "\n" + CAPS,
}
BUCKET, PREFIX = "bucket", "runs/r1"
RESULTS = f"s3://{BUCKET}/{PREFIX}"


class FullBaseline(ServedBaseline):
    """A baseline that ships ``ships``: the tool table the dataset trains, dated 2026-11-24, and a method table whose
    one carried row is named for the WebRouter version it came in."""

    def __init__(self, *, latest: str = "0.18.0", ships: tuple[str, ...] = SHIPPED) -> None:
        super().__init__({TOOL_TABLE: GOLDEN_TOOL_TABLE.read_bytes()}, latest=latest)
        self.names = ships

    def fetch(self, version: str, cache: Path) -> Baseline:
        assert version in RELEASES
        if METHOD_TABLE in self.names:
            carried = CARRIED | {"arm": f"example.extract@{version}"}
            self.served[METHOD_TABLE] = json.dumps({"rows": [carried]}).encode()
        return super().fetch(version, cache)


@dataclass
class StoredOutside(Outside):
    """An Outside with an object store, whose workers leave a log in the folder's ``logs/`` as real ones do."""

    store: MemoryStore = field(default_factory=MemoryStore)

    def start(self, *args: Any) -> Workers:
        logs: Path = args[4]
        logs.mkdir(parents=True, exist_ok=True)
        (logs / "worker.log").write_text("raw stderr")
        return super().start(*args)

    def runtime(self) -> ValidationRuntime:
        return replace(
            super().runtime(), builds=BuildPorts(baseline=self.baseline, wheels=self.wheels, store=self.store)
        )

    def uploaded(self) -> dict[str, bytes]:
        """Every object under RESULTS by its name there."""
        return {key.removeprefix(PREFIX + "/"): data for (_, key), data in self.store.objects.items()}


def release_without(*sections: str) -> str:
    """A release file with every section but these."""
    assert set(sections) <= set(SECTIONS)
    return "".join(text for name, text in SECTIONS.items() if name not in sections)


def make_full_root(root: Path) -> Path:
    """``make_root``, with what the depth model and the provider table are built from too."""
    make_root(root)
    (root / "release.toml").write_text(release_without())
    shutil.copyfile(ROOT / "vendor_configs.toml", root / "vendor_configs.toml")
    names = [*INPUT_FILES, "test.jsonl"]
    for run, rows in QUESTION_ROWS.items():
        name = f"v2/{run}/kept.jsonl"
        (root / "data" / name).parent.mkdir(parents=True)
        write_jsonl(root / "data" / name, rows)
        names.append(name)
    write_manifest(root / "data", names)
    board_file(root / "boards" / "search.json", "search", [metric(SEARCH)])
    board_file(root / "boards" / "research.json", "research", [metric(RESEARCH)])
    return root


def add_an_untrainable_row(root: Path) -> None:
    """A training row of source ``gamma``, which the release doesn't name: the dataset is as its manifest pins it, so
    the run is accepted, and the build refuses the row."""
    write_jsonl(root / "data" / "train.jsonl", [*GOLDEN_TRAIN_ROWS, row("gamma", "search", "Who is gamma?")])
    write_manifest(root / "data", [*INPUT_FILES, "test.jsonl"])


def boards_of(root: Path) -> tuple[str, str]:
    return str(root / "boards" / "search.json"), str(root / "boards" / "research.json")


def planned(root: Path, outside: Outside, **over: Any) -> ReleaseRunPlan:
    return plan_release_run(root, release_request(root, **over), outside.runtime())
