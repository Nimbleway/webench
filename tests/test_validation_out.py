"""``validate --out``: the validation folder is the one given, resumed on a rerun and refused when set up for other
inputs; ``--name`` is the run command's and replay's, not the paid stages'."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from tests.test_cli import ROOT as CLI_ROOT
from tests.test_cli import VALIDATE, ValidateApi, v3
from tests.test_validation_commands import CAPS, FOUR_PER_TOOL, PICKS, SETTINGS, plan_of, request, runtime_of
from tests.validation_fakes import ROWS, Workers, built_from_nothing, checkout, data_sets
from webench.cli import commands, env
from webench.errors import RunHashChanged
from webench.hashing import sha256_hex
from webench.store import RunFolder
from webench.validation.commands import validate
from webench.validation.setup import ValidateRequest


@pytest.fixture
def root(tmp_path: Path) -> Path:
    """A repo root with the agent settings, suites ``fresh`` and ``other`` with different questions, and a WebRouter
    checkout for the candidate."""
    data_sets(tmp_path, [*PICKS, *FOUR_PER_TOOL])
    folder = tmp_path / "data_sets"
    (folder / "other").mkdir()
    rows = [{**row, "id": f"o{n}{row['id']}"} for n in range(1, 5) for row in ROWS]
    body = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (folder / "other" / "questions.jsonl").write_bytes(body)
    tools = json.dumps(sorted({row["tool"] for row in rows}))
    manifest = f'name = "other"\nsource = "questions.jsonl"\nsha256 = "{sha256_hex(body)}"\ntools = {tools}\n'
    (folder / "other" / "questions.toml").write_text(manifest)
    (folder / "suites" / "other.toml").write_text('name = "other"\nmanifests = ["other/questions.toml"]\n')
    (tmp_path / "agent_configs.toml").write_text(SETTINGS)
    (tmp_path / "release.toml").write_text(CAPS)
    checkout(tmp_path / "webrouter")
    built_from_nothing(tmp_path)
    return tmp_path


@pytest.fixture
def cli_api(monkeypatch: pytest.MonkeyPatch) -> ValidateApi:
    api = ValidateApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {"EXA_API_KEY": "exa-secret-value-123456"})
    return api


def test_out_is_the_validation_folder_and_a_rerun_there_resumes_and_without_out_the_default_stays(
    root: Path, cli_api: ValidateApi, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    default = plan_of(root, request(root)).run_dir
    assert default.parent == root / "runs" / "validation" and default.name.startswith("fresh-")

    out = root / "runs" / "release" / "r1" / "validation"
    assert plan_of(root, request(root, out=out)).run_dir == out
    first = Workers()
    outcome = validate(root, request(root, out=out), {}, runtime_of(first))
    assert outcome.run_dir == out and len(first.asked()) == 8
    assert (out / "validation.json").is_file() and (out / "stages" / "pilot" / "gate.json").is_file()
    assert RunFolder(out).responses.is_file()
    assert not (root / "runs" / "validation").exists()

    again = Workers()
    rerun = validate(root, request(root, out=out), {}, runtime_of(again))
    assert rerun.run_dir == out and again.asked() == set() and rerun.scored == 48
    assert not (root / "runs" / "validation").exists()

    monkeypatch.chdir(tmp_path_factory.mktemp("elsewhere"))
    assert v3(*VALIDATE, "--out", "runs/release/r1/validation") == 0
    (req,) = cli_api.validate_requests
    assert req.out == CLI_ROOT / "runs" / "release" / "r1" / "validation"
    assert v3(*VALIDATE) == 0
    assert cli_api.validate_requests[-1].out is None


def test_name_on_a_paid_stage_out_on_replay_both_on_a_request_and_out_from_other_inputs_are_refused(
    root: Path, cli_api: ValidateApi, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ValidationError):
        ValidateRequest(stage="pilot", suite="fresh", out=root / "x", name="again")

    assert v3(*VALIDATE, "--name", "again") == 2
    assert cli_api.calls == [] and "--out" in capsys.readouterr().err
    replay = ["validate", "replay", "--calls", "runs/validation/x", "--candidate-checkout", "../webrouter"]
    assert v3(*replay, "--out", "y") == 2
    assert cli_api.calls == []

    out = root / "runs" / "release" / "r1" / "validation"
    validate(root, request(root, out=out), {}, runtime_of())
    assert (out / "validation.json").is_file()
    before = (out / "validation.json").read_bytes()
    workers = Workers()
    with pytest.raises(RunHashChanged):
        validate(root, request(root, suite="other", out=out), {}, runtime_of(workers))
    assert workers.sessions == {} and (out / "validation.json").read_bytes() == before
    assert validate(root, request(root, suite="other"), {}, runtime_of()).run_dir.name.startswith("other-")
