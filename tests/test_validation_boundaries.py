"""A value that meets its gate limit but for float noise passes, a single-config run's folder is not ``--out``'s, the
leftovers a folder may hold are never uploaded, and an ``--out`` behind a closed folder is refused."""

import json
from pathlib import Path

import pytest

from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.test_validation_report import BASE, CANDIDATE, answers, report
from tests.validation_fakes import Workers
from webench.cli.commands import resolve
from webench.errors import NotARunFolder
from webench.validation.commands import validate
from webench.validation.gate import gate
from webench.validation.thresholds import Thresholds


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.mark.parametrize(("limit", "diff"), [(-0.05, 0.75 - 0.80), (0.0, -1e-17)])
def test_a_pilot_at_its_limit_but_for_float_noise_passes(tmp_path: Path, limit: float, diff: float) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE), stage="pilot")
    assert made.pooled is not None and diff < limit
    at_limit = made.model_copy(update={"pooled": made.pooled.model_copy(update={"mean_diff": diff})})
    assert gate(at_limit, Thresholds(pilot_min_diff=limit)).passed


def test_a_miss_smaller_than_six_digits_still_prints_unlike_the_limit(tmp_path: Path) -> None:
    made = report(tmp_path, answers(BASE), answers(CANDIDATE), stage="pilot")
    assert made.pooled is not None
    near = made.model_copy(update={"pooled": made.pooled.model_copy(update={"mean_diff": -0.05000001})})
    (failure,) = gate(near, Thresholds()).failures
    printed = failure.removeprefix("pilot: candidate minus base is ").split()[0]
    assert -5.00001 < float(printed) < -5


def test_out_naming_a_single_config_runs_folder_is_refused_and_left_unchanged(root: Path) -> None:
    out = root / "runs" / "agent" / "ref"
    validate(root, request(root, out=out), {}, runtime_of(Workers()))
    manifest = json.loads((out / "validation.json").read_text())
    for config in manifest["agent_configs"].values():
        config["side"] = None
    (out / "validation.json").write_text(json.dumps(manifest) + "\n")
    before = (out / "validation.json").read_bytes()
    with pytest.raises(NotARunFolder, match="webench agent"):
        validate(root, request(root, out=out), {}, runtime_of(Workers()))
    assert (out / "validation.json").read_bytes() == before


def test_leftovers_out_may_hold_are_not_uploaded(root: Path, tmp_path: Path) -> None:
    out, uploaded = root / "runs" / "r1", tmp_path / "uploaded"
    out.mkdir(parents=True)
    for leftover in (".DS_Store", ".prompts.jsonl.ab12.tmp"):
        (out / leftover).write_text("")
    validate(root, request(root, out=out, results=str(uploaded)), {}, runtime_of(Workers()))
    names = {entry["name"] for entry in json.loads((uploaded / "index.json").read_text())["files"]}
    assert "stages/pilot/report.json" in names and not [name for name in names if name.startswith(".")]


def test_out_holding_a_users_own_temp_file_is_refused(root: Path) -> None:
    out = root / "mine"
    out.mkdir()
    (out / ".notes.tmp").write_text("mine\n")
    with pytest.raises(NotARunFolder):
        plan_of(root, request(root, out=out))


def test_out_behind_a_folder_that_cannot_be_entered_is_refused(root: Path) -> None:
    closed = root / "closed"
    (closed / "inner").mkdir(parents=True)
    closed.chmod(0o000)
    try:
        assert resolve(root, closed / "inner" / "v") == (closed / "inner" / "v").resolve()
        with pytest.raises(NotARunFolder, match="writable"):
            plan_of(root, request(root, out=closed / "inner" / "v"))
    finally:
        closed.chmod(0o700)
