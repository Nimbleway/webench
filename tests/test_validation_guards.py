"""``validate`` refuses an ``--out`` folder holding something else, replay refuses ``--release``, and the gate records
the thresholds it used."""

from pathlib import Path

import pytest

from tests.test_cli import ValidateApi, v3
from tests.test_validation_commands import FOUR_PER_TOOL, plan_of, request, runtime_of
from tests.test_validation_release import gate_file, make_root, with_gate
from tests.validation_fakes import Workers, built_from
from webench.built_from import BUILT_FROM_FILE, CHECKOUT
from webench.cli import commands, env
from webench.errors import NotARunFolder, SuiteBuiltTheCandidate
from webench.validation.commands import validate


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


@pytest.fixture
def cli_api(monkeypatch: pytest.MonkeyPatch) -> ValidateApi:
    api = ValidateApi()
    monkeypatch.setattr(commands, "real_api", api)
    monkeypatch.setattr(env, "run_env", lambda root: {})
    return api


def test_out_naming_a_benchmark_run_folder_is_refused_and_left_unchanged(root: Path) -> None:
    out = root / "runs" / "v3" / "fresh-0123abcd"
    out.mkdir(parents=True)
    (out / "run.json").write_text("{}\n")
    (out / "prompts.jsonl").write_text('{"id": "q1"}\n')
    workers = Workers()
    with pytest.raises(NotARunFolder):
        validate(root, request(root, out=out), {}, runtime_of(workers))
    assert workers.sessions == {}
    assert (out / "prompts.jsonl").read_text() == '{"id": "q1"}\n'
    assert sorted(path.name for path in out.iterdir()) == ["prompts.jsonl", "run.json"]


def test_out_naming_an_empty_folder_is_used(root: Path) -> None:
    out = root / "runs" / "release" / "r2" / "validation"
    out.mkdir(parents=True)
    outcome = validate(root, request(root, out=out), {}, runtime_of(Workers()))
    assert outcome.run_dir == out and (out / "validation.json").is_file()


def test_replay_refuses_release_and_calls_nothing(cli_api: ValidateApi, capsys: pytest.CaptureFixture[str]) -> None:
    argv = [
        "validate",
        "replay",
        "--calls",
        "runs/validation/x",
        "--candidate-checkout",
        "../webrouter",
        "--candidate-release",
        "0.2.0",
    ]
    assert v3(*argv, "--release", "other.toml") == 2
    assert cli_api.calls == [] and "--release" in capsys.readouterr().err


def test_gate_json_and_the_dry_run_plan_record_the_thresholds_used(root: Path) -> None:
    (root / "release.toml").write_text(with_gate("min_answered = 0.9\n"))
    outcome = validate(root, request(root), {}, runtime_of(Workers()))
    used = gate_file(outcome)["thresholds"]
    assert used == {
        "min_answered": 0.9,
        "min_judged": 0.95,
        "max_web_spend_of_budget": 1.10,
        "pilot_min_diff": -0.05,
        "min_lift": None,
    }
    assert plan_of(root, request(root)).thresholds.min_answered == 0.9


def test_the_run_and_its_dry_run_refuse_a_question_that_built_the_candidate_before_asking(root: Path) -> None:
    built_from(root / BUILT_FROM_FILE, [CHECKOUT], [{"id": "renamed", "query": FOUR_PER_TOOL[0]["query"]}])
    workers = Workers()
    with pytest.raises(SuiteBuiltTheCandidate):
        validate(root, request(root), {}, runtime_of(workers))
    with pytest.raises(SuiteBuiltTheCandidate):
        plan_of(root, request(root))
    assert workers.sessions == {}
