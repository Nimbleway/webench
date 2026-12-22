"""Guards of a release run that no other test holds: pins, damaged files, folders it can't continue, and its output."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tests.release_run_fakes import (
    NEXT_DAY,
    PAIRS,
    Outside,
    ServedBaseline,
    attempt,
    make_root,
    snapshot,
    stop_at_the_cap,
    written,
)
from tests.release_run_targets_fakes import RESULTS, FullBaseline, StoredOutside, boards_of, make_full_root, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_run_cli import ReleaseApi, release_run
from webench.api import ReleaseResult
from webench.errors import NotARunFolder, PinnedFileChanged, ReleaseInputsChanged, RunHashChanged, WebenchError
from webench.validation.candidate_build import Baseline


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


def test_a_manifest_sha256_that_isnt_the_datasets_is_refused_and_creates_no_folder(root: Path) -> None:
    outside = Outside()
    with pytest.raises(PinnedFileChanged, match=r"manifest\.toml"):
        attempt(root, outside, datasets_manifest_sha256="ab" * 32)
    assert not (root / "out").exists() and outside.started == 0


def test_a_manifest_sha256_that_isnt_the_datasets_leaves_a_started_folder_as_it_was(root: Path) -> None:
    stop_at_the_cap(root)
    before, outside = snapshot(root / "out"), Outside()
    with pytest.raises(PinnedFileChanged, match=r"manifest\.toml"):
        attempt(root, outside, datasets_manifest_sha256="ab" * 32)
    assert snapshot(root / "out") == before and outside.started == 0


@pytest.mark.parametrize(
    "damaged",
    [
        ("tool_table.json",),
        ("stage2.json",),
        ("method_table.json",),
        ("router_eval.json",),
        ("tool_table.json", "stage2.json", "method_table.json"),
    ],
    ids=["tool-table", "depth-model", "provider-table", "score", "every-router-file"],
)
def test_a_file_that_isnt_the_recorded_one_is_made_again_on_a_resume(tmp_path: Path, damaged: tuple[str, ...]) -> None:
    root = make_full_root(tmp_path)
    over: dict[str, Any] = {"depth": True, "boards": boards_of(root)}
    first = StoredOutside(baseline=FullBaseline())
    stopped = attempt(root, first, max_usd=0.10, **over)
    assert stopped.result.result == "incomplete"
    candidate = root / "out" / "candidate"
    made = {name: (candidate / name).read_bytes() for name in damaged}
    for name, data in made.items():
        (candidate / name).write_bytes(data + b"\n")

    second = StoredOutside(day=NEXT_DAY, baseline=FullBaseline())
    outcome = attempt(root, second, **over)

    assert {name: (candidate / name).read_bytes() for name in damaged} == made
    assert outcome.result.result == "passed"
    assert outcome.result.candidate_release == stopped.result.candidate_release
    assert len(first.asked()) + len(second.asked()) == PAIRS


def test_a_suite_whose_ids_file_changed_is_refused_and_the_folder_left_as_it_was(root: Path) -> None:
    ids = root / "data_sets" / "fresh" / "ids.csv"
    questions = (root / "data_sets" / "fresh" / "questions.jsonl").read_text().splitlines()
    ids.write_text("\n".join(["id", *(json.loads(question)["id"] for question in questions)]) + "\n")
    with (root / "data_sets" / "suites" / "fresh.toml").open("a") as suite:
        suite.write('ids = "fresh/ids.csv"\n')
    stop_at_the_cap(root)
    before, outside = snapshot(root / "out"), Outside()

    ids.write_text("\n".join(ids.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ReleaseInputsChanged, match="suite"):
        attempt(root, outside)
    assert snapshot(root / "out") == before
    assert (outside.started, outside.wheels.built) == (0, [])


def started_for_another_suite(validation: Path) -> None:
    manifest = json.loads((validation / "validation.json").read_bytes())
    (validation / "validation.json").write_text(json.dumps({**manifest, "run_hash": "0" * 16}))


def without_its_manifest(validation: Path) -> None:
    (validation / "validation.json").unlink()


@pytest.mark.parametrize("act", [attempt, planned], ids=["run", "plan"])
@pytest.mark.parametrize(
    ("spoil", "error"),
    [(started_for_another_suite, RunHashChanged), (without_its_manifest, NotARunFolder)],
    ids=["another-suite", "no-manifest"],
)
def test_a_validation_folder_that_cant_be_continued_is_refused_before_any_step(
    root: Path, spoil: Callable[[Path], None], error: type[WebenchError], act: Callable[..., Any]
) -> None:
    store = MemoryStore()
    attempt(root, StoredOutside(store=store), results=RESULTS, max_usd=0.10)
    spoil(root / "out" / "validation")
    (root / "out" / "candidate" / "router_eval.json").unlink()
    before, uploaded = snapshot(root / "out"), dict(store.objects)
    puts, deletes = len(store.written), len(store.deleted)

    outside = StoredOutside(store=store)
    with pytest.raises(error):
        act(root, outside, results=RESULTS)

    assert snapshot(root / "out") == before
    assert written(root, "release_result.json")["result"] == "incomplete"
    assert (store.objects, len(store.written), len(store.deleted)) == (uploaded, puts, deletes)
    assert (outside.started, outside.wheels.built) == (0, [])


class OvertakenBaseline(ServedBaseline):
    """A ServedBaseline that lets another run go ahead while this one, already checked against an empty folder,
    fetches its baseline."""

    def __init__(self, overtake: Callable[[], None]) -> None:
        super().__init__(latest="0.18.0")
        self.overtake = overtake

    def fetch(self, version: str, cache: Path) -> Baseline:
        self.overtake()
        return super().fetch(version, cache)


@pytest.mark.parametrize("act", [attempt, planned], ids=["run", "plan"])
@pytest.mark.parametrize("asked_for", ["0.18.0", None], ids=["baseline-given", "newest"])
def test_a_run_overtaken_by_one_with_another_baseline_is_refused(
    root: Path, asked_for: str | None, act: Callable[..., Any]
) -> None:
    left: list[dict[str, tuple[bytes | None, int]]] = []

    def overtake() -> None:
        assert attempt(root, Outside(), baseline="0.17.0", max_usd=0.10).result.result == "incomplete"
        left.append(snapshot(root / "out"))

    second = StoredOutside(baseline=OvertakenBaseline(overtake))
    with pytest.raises(ReleaseInputsChanged, match="baseline"):
        act(root, second, baseline=asked_for)

    assert [snapshot(root / "out")] == left
    assert written(root, "release_run.json")["baseline"] == "0.17.0"
    assert (second.started, second.wheels.built) == (0, [])


@pytest.mark.parametrize("leftover", [".release_run.json.k3x9_ab.tmp", ".DS_Store"])
def test_what_a_crash_before_the_record_leaves_doesnt_stop_the_next_attempt(root: Path, leftover: str) -> None:
    (root / "out" / "locks").mkdir(parents=True)
    (root / "out" / leftover).write_bytes(b'{"schema')
    assert attempt(root, Outside()).result.result == "passed"
    assert written(root, "release_run.json")["baseline"] == "0.18.0"


@pytest.mark.parametrize(
    "said", ["0.17.3", "$12.34", "spend cap reached after 5 answers"], ids=["baseline", "spent", "why-it-stopped"]
)
def test_the_output_says_the_baseline_the_spend_and_why_it_stopped(
    root: Path, capsys: pytest.CaptureFixture[str], said: str
) -> None:
    fake = ReleaseApi()
    fake.result = ReleaseResult(
        result="incomplete",
        baseline="0.17.3",
        spent_usd=12.34,
        budget_bound_usd=20.0,
        stopped="spend cap reached after 5 answers",
        not_asked=7,
    )
    assert release_run(fake, root) == 1
    assert said in capsys.readouterr().out
