"""The dry run refuses the validation folder the paid run would refuse, an interrupted first run still resumes, an
``--out`` that names a file is refused, and a missing ``--release`` file is reported without repeating the flag."""

import json
from pathlib import Path

import pytest

from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.validation_fakes import Workers
from webench.errors import NotARunFolder, RunHashChanged, UnreadableRelease
from webench.validation.commands import validate


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_dry_run_refuses_an_out_folder_set_up_for_other_inputs(root: Path) -> None:
    out = root / "runs" / "release" / "r1" / "validation"
    validate(root, request(root, out=out), {}, runtime_of(Workers()))
    manifest = json.loads((out / "validation.json").read_text())
    (out / "validation.json").write_text(json.dumps({**manifest, "run_hash": "0" * 64}) + "\n")
    with pytest.raises(RunHashChanged):
        plan_of(root, request(root, out=out))


def test_a_default_folder_left_with_only_prompts_by_an_interrupted_first_run_resumes(root: Path) -> None:
    default = plan_of(root, request(root)).run_dir
    default.mkdir(parents=True)
    (default / "prompts.jsonl").write_text("")
    outcome = validate(root, request(root), {}, runtime_of(Workers()))
    assert outcome.run_dir == default and (default / "validation.json").is_file()


def test_out_naming_a_file_is_refused_by_the_dry_run_and_the_run(root: Path) -> None:
    out = root / "runs" / "a-file"
    out.parent.mkdir(parents=True)
    out.write_text("not a folder\n")
    workers = Workers()
    with pytest.raises(NotARunFolder):
        plan_of(root, request(root, out=out))
    with pytest.raises(NotARunFolder):
        validate(root, request(root, out=out), {}, runtime_of(workers))
    assert workers.sessions == {} and out.read_text() == "not a folder\n"


def test_a_missing_release_file_is_reported_without_telling_the_user_to_pass_release(root: Path) -> None:
    with pytest.raises(UnreadableRelease) as refused:
        plan_of(root, request(root, release=Path("missing.toml"), max_usd=5.0))
    assert "missing.toml" in str(refused.value) and "pass --release" not in str(refused.value)
