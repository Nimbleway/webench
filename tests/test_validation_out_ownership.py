"""``--out`` takes only a folder that is ``validate``'s own, and nothing unredacted under it is uploaded."""

import json
from pathlib import Path

import pytest

from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_commands import plan_of, request, runtime_of
from tests.test_validation_release import make_root
from tests.validation_fakes import Workers
from webench.cli import commands, env
from webench.errors import NotARunFolder
from webench.validation.commands import validate


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_out_recording_only_some_of_the_suites_questions_is_refused(root: Path) -> None:
    out = root / "runs" / "agent" / "limited"
    validate(root, request(root, out=out), {}, runtime_of(Workers()))
    prompts = (out / "prompts.jsonl").read_text().splitlines(keepends=True)
    (out / "prompts.jsonl").write_text("".join(prompts[:2]))
    with pytest.raises(NotARunFolder, match="questions"):
        plan_of(root, request(root, out=out))


def test_out_holding_only_a_users_prompts_file_is_refused_and_left_unchanged(root: Path) -> None:
    out = root / "mine"
    out.mkdir()
    (out / "prompts.jsonl").write_text("my prompts\n")
    with pytest.raises(NotARunFolder):
        validate(root, request(root, out=out), {}, runtime_of(Workers()))
    assert (out / "prompts.jsonl").read_text() == "my prompts\n"


def test_worker_logs_of_a_folder_nested_in_out_are_not_uploaded(root: Path, tmp_path: Path) -> None:
    out, uploaded = root / "runs" / "r1", tmp_path / "uploaded"
    validate(root, request(root, out=out), {}, runtime_of(Workers()))
    (out / "half" / "logs").mkdir(parents=True)
    (out / "half" / "logs" / "worker.log").write_text("raw stderr\n")
    validate(root, request(root, out=out, results=str(uploaded)), {}, runtime_of(Workers()))
    index = json.loads((uploaded / "index.json").read_text())
    assert (uploaded / "stages" / "pilot" / "report.json").is_file()
    assert not [entry["name"] for entry in index["files"] if "logs" in entry["name"]]


def test_an_s3_out_is_refused_and_names_results(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    api = ValidateApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    assert v3(*VALIDATE, "--out", "s3://example-bucket/run", "--dry-run") == 2
    assert api.calls == [] and "--results" in capsys.readouterr().err
