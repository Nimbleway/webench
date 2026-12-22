"""``--like``: a recorded run's configuration read back from its run directory or scores file, and replayed."""

import json
from pathlib import Path
from typing import Any

import pytest

from fakes import JUDGE_MODEL, MODEL_ARGS, V1, JudgeFakes, ShipVersion, answers_file, read_rows, stage_of
from web_evals import Judge, __version__, cli
from web_evals.clients.models.base import CallSettings
from web_evals.clients.models.shapes import thinking_budget_of
from web_evals.harness.loop import Run
from web_evals.harness.records import Manifest
from web_evals.harness.replay import ReplayError, ToolsOfItsOwn, configuration, replay
from web_evals.harness.store import RunDir

VERIFIER = "litellm:openrouter/z-ai/glm-5"
# Every call setting a run can be asked with, as the environment sets it: Valar's window for the judge, LiteLLM's host,
# thinking and routing for the verifier.
RECORDED_ENV = {
    "WEB_EVALS_VALAR_WINDOW": "flex",
    "JUDGE_API_BASE": "https://judge.example/v1",
    "WEB_EVALS_REASONING_EFFORT": "high",
    "WEB_EVALS_OPENROUTER_PROVIDERS": "deepinfra,together",
}
# This machine's environment, other in every one.
OTHER_ENV = {
    "WEB_EVALS_VALAR_WINDOW": "asap",
    "JUDGE_API_BASE": "https://other.example/v1",
    "WEB_EVALS_REASONING_EFFORT": "low",
    "WEB_EVALS_OPENROUTER_PROVIDERS": "fireworks",
}


@pytest.fixture
def recorded(
    tmp_path: Path, fake_judge: JudgeFakes, ship_version: ShipVersion, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """A run directory of ``web-evals-v1.1`` (judge on Valar, verifier on LiteLLM), its evidence pinned to Parallel and
    every call setting set; then this machine's environment changed in every one. ``--model`` names one model for both
    roles, so the run is scored as the CLI would, with a judge given a model per role (``Judge(model={...})``)."""
    ship_version("web-evals-v1.1")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    for name, value in RECORDED_ENV.items():
        monkeypatch.setenv(name, value)
    run, answers = tmp_path / "first", _answers(tmp_path)
    judge = Judge(version="web-evals-v1.1", model={"judge": JUDGE_MODEL, "verifier": VERIFIER})
    command = ["web-evals", "score", str(answers), "--evidence", "parallel", "--run-dir", str(run)]
    scored = cli._score(  # noqa: SLF001 — the CLI's own run, with a model per role
        judge,
        answers,
        Run(pinned="parallel"),
        output=None,
        run_dir=RunDir(run),
        resume=False,
        dry_run=False,
        command=command,
        like=None,
    )
    assert scored == 0
    for name, value in OTHER_ENV.items():
        monkeypatch.setenv(name, value)
    fake_judge.model.clients.clear()
    fake_judge.model.calls.clear()
    fake_judge.web_calls.clear()
    return run


def _answers(tmp_path: Path) -> Path:
    return answers_file(tmp_path, {"question": "q1", "answer": "x"}, {"question": "q2", "answer": "y"})


def _manifest(run: Path) -> dict[str, Any]:
    return dict(json.loads((run / "manifest.json").read_text(encoding="utf-8")))


def _edit_manifest(run: Path, **changes: Any) -> None:
    (run / "manifest.json").write_text(json.dumps({**_manifest(run), **changes}), encoding="utf-8")


@pytest.mark.parametrize("source", ["run_dir", "scores_file"])
def test_like_replays_every_setting_and_ignores_the_environment(
    source: str, recorded: Path, tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    like = recorded if source == "run_dir" else recorded / "scores.jsonl"
    capsys.readouterr()
    again = tmp_path / "again"
    assert cli.main(["score", str(_answers(tmp_path)), "--run-dir", str(again), "--like", str(like)]) == 0  # no --model
    first, second = Manifest.model_validate(_manifest(recorded)), Manifest.model_validate(_manifest(again))
    assert second.fingerprint() == first.fingerprint()
    assert second.like is not None and second.like.source == str(like) and second.like.changed == []
    assert second.models == {"judge": "valar:zai-org/GLM-5.3", "verifier": VERIFIER}  # the roles differ
    assert set(fake_judge.providers()) == {"parallel"}
    # What the clients sent, not only what was recorded.
    sent = {type(client).__name__: client.call_settings for _, client in fake_judge.model.clients}
    assert sent["ValarClient"].window == "flex"
    assert sent["LiteLLMClient"].api_base == "https://judge.example/v1"
    assert sent["LiteLLMClient"].thinking == {"reasoning_effort": "high"}
    assert sent["LiteLLMClient"].routing["order"] == ["deepinfra", "together"]
    rows, earlier = read_rows(again / "scores.jsonl"), read_rows(recorded / "scores.jsonl")
    for row, old in zip(rows, earlier, strict=True):
        for part in ("evidence", "judgement"):
            mine, theirs = row[part]["settings"], old[part]["settings"]
            assert {k: v for k, v in mine.items() if k != "hosts"} == {k: v for k, v in theirs.items() if k != "hosts"}
    err = capsys.readouterr().err
    for line in (
        "judge_version web-evals-v1.1",
        "judge valar:zai-org/GLM-5.3",
        f"verifier {VERIFIER}",
        "evidence parallel",
        "window 'flex' (the environment's 'asap' is not used)",
        "api_base 'https://judge.example/v1' (the environment's 'https://other.example/v1' is not used)",
        "thinking {'reasoning_effort': 'high'} (the environment's {'reasoning_effort': 'low'} is not used)",
    ):
        assert f"web-evals: like {like}: {line}\n" in err
    routing = next(line for line in err.splitlines() if ": routing " in line)
    assert "'order': ['deepinfra', 'together']" in routing and "the environment's {'order': ['fireworks']" in routing


def test_a_scores_file_mixing_runs_is_refused(
    recorded: Path, tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    other = tmp_path / "other.jsonl"
    assert (
        cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path)), "-o", str(other), "--judge-version", "web-evals-v1.1"])
        == 0
    )
    mixed = tmp_path / "mixed.jsonl"
    mixed.write_text(
        (recorded / "scores.jsonl").read_text(encoding="utf-8") + other.read_text(encoding="utf-8"), encoding="utf-8"
    )
    with pytest.raises(
        ReplayError,
        match=r"2 configurations \(line 1 and line 1 differ in models, thinking_control, evidence, call_settings\)",
    ):
        configuration(mixed)
    capsys.readouterr()
    assert cli.main(["score", str(_answers(tmp_path)), "-o", str(tmp_path / "s.jsonl"), "--like", str(mixed)]) == 2
    assert "Repeat one run's lines" in capsys.readouterr().err
    assert not (tmp_path / "s.jsonl").exists()


@pytest.mark.parametrize(
    ("change", "shown"),
    [
        ({"web_evals": "0.0.1"}, f"web_evals: 0.0.1 -> {__version__}"),
        ({"version_sha256": "0" * 64}, "version_sha256: " + "0" * 64),
        (
            {"thinking_budget": {**V1.params.thinking_budget.model_dump(), "judge": {"default": 0, "dimensions": {}}}},
            'thinking_budget: {"judge":{"default":0,"dimensions":{}}',
        ),
        (
            {"effort": {**V1.params.effort.model_dump(), "judge": {"default": "max", "dimensions": {}}}},
            'effort: {"judge":{"default":"max","dimensions":{}}',
        ),
        (
            {"thinking_control": {"judge": "effort", "verifier": "budget"}},
            'thinking_control: {"judge":"effort","verifier":"budget"} -> ',
        ),
    ],
)
def test_another_release_or_version_file_is_refused_unless_allowed(
    change: dict[str, Any],
    shown: str,
    recorded: Path,
    tmp_path: Path,
    fake_judge: JudgeFakes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _edit_manifest(recorded, **change)
    capsys.readouterr()
    args = [
        "score",
        str(_answers(tmp_path)),
        "--run-dir",
        str(tmp_path / "again"),
        "--like",
        str(recorded),
    ]
    assert cli.main(args) == 2
    assert shown in capsys.readouterr().err and not (tmp_path / "again").exists()
    assert fake_judge.model.calls == []
    assert cli.main([*args, "--allow-release-change"]) == 0
    assert f"web-evals: warning: --allow-release-change: {shown}" in capsys.readouterr().err
    like = Manifest.model_validate(_manifest(tmp_path / "again")).like
    assert like is not None and len(like.changed) == 1 and like.changed[0].startswith(shown)


@pytest.mark.parametrize(
    ("flags", "ok"),
    [
        (["--evidence", "exa"], False),
        (["--evidence", "parallel"], True),  # the same as recorded: no conflict
        (["--judge-version", "web-evals-v1.0"], False),
        (["--judge-version", "web-evals-v1.1"], True),
        (["--model", "valar:zai-org/GLM-5.3"], False),  # the recorded verifier is another model
    ],
)
def test_a_flag_that_conflicts_with_the_recording_is_an_error(
    flags: list[str],
    ok: bool,
    recorded: Path,
    tmp_path: Path,
    fake_judge: JudgeFakes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    capsys.readouterr()
    args = [
        "score",
        str(_answers(tmp_path)),
        "-o",
        str(tmp_path / "s.jsonl"),
        "--like",
        str(recorded),
        *flags,
    ]
    assert cli.main(args) == (0 if ok else 2)
    if not ok:
        assert f"sets these already, and differently: {flags[0]} {flags[1]}" in capsys.readouterr().err
        assert fake_judge.model.calls == []


def test_a_model_flag_agreeing_with_both_roles_is_no_conflict(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    assert (
        cli.main(["score", str(_answers(tmp_path)), "--run-dir", str(tmp_path / "r"), "--model", "openrouter/x"]) == 0
    )
    replayed = replay(tmp_path / "r", model="openrouter/x")
    assert dict(replayed.judge.models) == {"judge": "litellm:openrouter/x", "verifier": "litellm:openrouter/x"}


def test_dry_run_works_with_like(
    recorded: Path, tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    capsys.readouterr()
    args = [
        "score",
        str(_answers(tmp_path)),
        "--run-dir",
        str(tmp_path / "again"),
        "--like",
        str(recorded),
    ]
    assert cli.main([*args, "--dry-run"]) == 0
    printed = capsys.readouterr()
    assert "version   web-evals-v1.1" in printed.out and "evidence  parallel" in printed.out
    assert "web-evals: like" in printed.err and fake_judge.model.calls == []
    assert not (tmp_path / "again").exists()  # a dry run writes nothing
    assert cli.main(args) == 0
    assert (
        Manifest.model_validate(_manifest(tmp_path / "again")).fingerprint()
        == Manifest.model_validate(_manifest(recorded)).fingerprint()
    )


def test_evidence_from_tools_of_ones_own_cant_be_replayed(recorded: Path) -> None:
    _edit_manifest(recorded, evidence="custom")
    with pytest.raises(ToolsOfItsOwn, match="tools of its own"):
        replay(recorded)


@pytest.mark.parametrize("make", ["empty_dir", "no_results"])
def test_a_source_with_no_run_is_refused(make: str, tmp_path: Path) -> None:
    if make == "empty_dir":
        source = tmp_path / "empty"
        source.mkdir()
        (source / "answers").mkdir()
    else:
        source = tmp_path / "s.jsonl"
        source.write_text(
            json.dumps({"id": None, "line": 1, "judge_version": "web-evals-v1.0", "error": "bad"}) + "\n",
            encoding="utf-8",
        )
    with pytest.raises(ReplayError, match="no manifest|no result"):
        configuration(source)


def test_given_call_settings_replace_only_the_fields_a_client_sends(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "asap")
    given = CallSettings(window="flex", thinking={"reasoning_effort": "high"})
    settings = Judge(
        model=JUDGE_MODEL, call_settings=given
    ).call_settings  # Valar for both roles: it sends a window, no thinking
    assert settings.window == "flex" and settings.thinking == {}
    assert Judge(model=JUDGE_MODEL).call_settings.window == "asap"


def test_a_model_mapping_names_each_roles_model() -> None:
    judge = Judge(model={"judge": JUDGE_MODEL, "verifier": "openrouter/x"})
    assert dict(judge.models) == {"judge": "valar:zai-org/GLM-5.3", "verifier": "litellm:openrouter/x"}
    with pytest.raises(ValueError, match="unknown role 'critic'"):
        Judge(model={"judge": JUDGE_MODEL, "verifier": JUDGE_MODEL, "critic": "openrouter/x"})
    # A role left without a model fails as no model at all does, naming the role.
    with pytest.raises(
        ValueError, match=r"(?s)model=\.\.\.\) is required: no model for judge\. .*valar:zai-org/GLM-5\.3"
    ):
        Judge(model={"verifier": "openrouter/x"})


def _thinking_sent(fake_judge: JudgeFakes) -> list[tuple[str, Any]]:
    """Each call's stage and the thinking it was sent, in a stable order."""
    sent = [(stage_of(r), r.get("additionalModelRequestFields")) for _, r in fake_judge.model.calls]
    return sorted(sent, key=json.dumps)


def test_like_records_and_replays_the_thinking_budget(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = _answers(tmp_path)
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(tmp_path / "first")]) == 0
    first = _thinking_sent(fake_judge)
    assert {thinking_budget_of(r) for _, r in fake_judge.model.calls} == {1024, 2048, 4096, 8192}
    fake_judge.model.calls.clear()
    again = ["--run-dir", str(tmp_path / "again"), "--like", str(tmp_path / "first")]
    assert cli.main(["score", str(answers), *again]) == 0
    assert _thinking_sent(fake_judge) == first
    for run in ("first", "again"):
        manifest = Manifest.model_validate(_manifest(tmp_path / run))
        assert manifest.thinking_budget == V1.params.thinking_budget and manifest.effort == V1.params.effort
        assert manifest.thinking_control == {"judge": "budget", "verifier": "budget"}  # GLM on Valar
        for row in read_rows(tmp_path / run / "scores.jsonl"):
            for part in ("evidence", "judgement"):
                assert row[part]["settings"]["thinking_budget"] == V1.params.thinking_budget.model_dump()
                assert row[part]["settings"]["effort"] == V1.params.effort.model_dump()
            assert row["evidence"]["settings"]["thinking_control"] == {"judge": "budget", "verifier": "budget"}


def test_a_recorded_call_setting_this_release_doesnt_know_is_refused() -> None:
    from pydantic import ValidationError

    from web_evals.clients.models.base import CallSettings

    with pytest.raises(ValidationError):
        CallSettings(**{"window": "standard", "windw": "flex"})
