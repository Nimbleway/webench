import io
import json
import re
import sys
from importlib import metadata
from pathlib import Path

import pytest

from fakes import JUDGE_MODEL, MODEL_ARGS, JudgeFakes, answers_file, read_rows
from web_evals import Judge, LiteLLMNotInstalled, cli
from web_evals.clients.models.base import ProviderCallError


def _answers(tmp_path: Path, *lines: str) -> Path:
    return answers_file(tmp_path, *lines)


def test_score_writes_one_line_per_answer_in_input_order(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = _answers(
        tmp_path,
        *(json.dumps({"id": f"a{i}", "question": f"q{i}", "answer": "x"}) for i in range(6)),
    )
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out), "--concurrency", "3"]) == 0
    rows = read_rows(out)
    assert [r["id"] for r in rows] == [f"a{i}" for i in range(6)]
    assert all(d["score"] == 7.0 for r in rows for d in r["judgement"]["dimensions"].values() if d["score"])
    assert all(r["judgement"]["overall"] == rows[0]["judgement"]["overall"] is not None for r in rows)
    # The version picks each answer's provider, and its calls went there.
    assert all(r["judgement"]["settings"]["evidence"] == "version" for r in rows)
    assert {r["evidence"]["evidence_provider"] for r in rows} == set(fake_judge.providers())


def test_a_bad_line_is_reported_and_fails_the_run(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}), "{not json", "", '{"answer": "x"}')
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 1
    rows = read_rows(out)
    assert [r["line"] for r in rows] == [1, 2, 4]
    assert rows[0]["error"] is None
    assert rows[1]["error"].startswith("invalid line") and rows[2]["error"].startswith("invalid line")


def test_a_pinned_evidence_provider_is_recorded(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out), "--evidence", "parallel"]) == 0
    assert read_rows(out)[0]["judgement"]["settings"]["evidence"] == "parallel"
    assert set(fake_judge.providers()) == {"parallel"}


def test_a_pinned_provider_gets_its_own_tools_per_answer(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    answers = _answers(tmp_path, *(json.dumps({"question": f"q{i}", "answer": "x"}) for i in range(3)))
    assert (
        cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(tmp_path / "s.jsonl"), "--evidence", "parallel"]) == 0
    )
    assert len({tools for _, tools in fake_judge.web_calls}) == 3  # no HTTP session shared across threads


def test_an_answer_whose_dimensions_all_failed_fails_the_run(
    tmp_path: Path,
    fake_judge: JudgeFakes,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_judge.model.replies["grade"] = ProviderCallError("blip", error_type="provider_transient")
    out = tmp_path / "scores.jsonl"
    assert (
        cli.main(
            [
                "score",
                *MODEL_ARGS,
                str(_answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))),
                "-o",
                str(out),
            ]
        )
        == 1
    )
    row = read_rows(out)[0]
    assert row["error"] is None and row["judgement"]["overall"] is None
    assert "1 answer(s) without an overall score" in capsys.readouterr().err


@pytest.mark.parametrize("model", ["web-evals-v1.1", "no-such-version"])
def test_an_unknown_judge_version_is_a_usage_error(
    model: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    with pytest.raises(SystemExit) as stopped:
        cli.main(["score", *MODEL_ARGS, str(answers), "--judge-version", model, "--model", "openrouter/x/y"])
    assert stopped.value.code == 2
    assert "unknown judge version" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("model", "label"),
    [
        ("bedrock:anthropic.claude-3-5-sonnet-20240620-v1:0", "AWS credentials"),
        ("openrouter/z-ai/glm-5", "OPENROUTER_API_KEY"),
    ],
)
def test_check_names_the_right_key_for_each_kind_of_model(
    model: str, label: str, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    cli.main(["check", *MODEL_ARGS, "--model", model, "--evidence", "nimble"])
    roles = [line for line in capsys.readouterr().out.splitlines() if line.startswith(("judge", "verifier"))]
    assert len(roles) == 2 and all(label in line for line in roles)


@pytest.mark.parametrize("model", ["gpt-4.1", "bedrock:zai.glm-5"])
@pytest.mark.parametrize(
    "command",
    ["check", "score {answers}", "score {answers} --dry-run", "score {answers} --max-cost-usd 5"],
)
def test_without_litellm_a_model_that_needs_it_stops_with_the_install_command(
    model: str, command: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)  # as on an install without the extra
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    with pytest.raises(SystemExit) as stopped:
        cli.main([str(answers) if part == "{answers}" else part for part in command.split()] + ["--model", model])
    assert stopped.value.code == 2
    assert 'pip install "web-evals[litellm]"' in capsys.readouterr().err


@pytest.mark.parametrize(("installed", "works"), [("1.107.9", False), ("1.108.0", True), ("1.111.0", False)])
def test_a_litellm_outside_the_extras_range_stops_with_the_install_command(
    installed: str, works: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = metadata.version
    monkeypatch.setattr(metadata, "version", lambda name: installed if name == "litellm" else real(name))
    if works:
        assert Judge(model="gpt-4.1").models["judge"] == "litellm:gpt-4.1"
        return
    with pytest.raises(LiteLLMNotInstalled, match=re.escape(f'not {installed}: pip install "web-evals[litellm]"')):
        Judge(model="gpt-4.1")


def test_a_valar_judge_needs_no_litellm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "litellm", None)
    monkeypatch.setenv("VALAR_API_KEY", "k")
    Judge(model=JUDGE_MODEL).check()


def test_a_missing_key_stops_the_run_before_any_answer(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(tmp_path / "s.jsonl")]) == 2
    assert "VALAR_API_KEY" in capsys.readouterr().err


def test_check_names_each_key_and_never_prints_a_value(
    fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "fake-key-that-must-never-print"
    monkeypatch.setenv("VALAR_API_KEY", secret)
    monkeypatch.setenv("NIMBLE_API_KEY", secret)
    monkeypatch.delenv("EXA_API_KEY", raising=False)
    monkeypatch.setenv("PARALLEL_API_KEY", secret)
    assert cli.main(["check", *MODEL_ARGS]) == 1
    out = capsys.readouterr().out
    assert secret not in out
    lines = out.splitlines()
    assert any("judge" in line and "VALAR_API_KEY" in line and line.endswith("ok") for line in lines)
    assert any("NIMBLE_API_KEY" in line and line.endswith("ok") for line in lines)
    assert any("EXA_API_KEY" in line and "missing or rejected" in line for line in lines)


def test_schema_describes_the_input_and_output_lines_and_the_summary(capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["schema"]) == 0
    schema = json.loads(capsys.readouterr().out)
    assert {"question", "answer", "citations", "id"} <= set(schema["input"]["properties"])
    assert {"evidence", "judgement", "error"} <= set(schema["output"]["properties"])
    assert "comparable" not in schema["output"]["properties"]
    assert "web_calls" in schema["output"]["$defs"]["Evidence"]["properties"]
    assert {"overall_mean", "overall_mean_failed_as_zero", "cost"} <= set(schema["summary"]["properties"])


@pytest.mark.parametrize("bad", ["input", "output"])
def test_a_bad_path_is_a_message_not_a_traceback(
    bad: str, tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = tmp_path / "answers.jsonl"
    answers.write_text("", encoding="utf-8")
    args = (
        ["score", *MODEL_ARGS, str(tmp_path / "missing.jsonl")]
        if bad == "input"
        else ["score", *MODEL_ARGS, str(answers), "-o", str(tmp_path / "no" / "x.jsonl")]
    )
    assert cli.main(args) == 2
    assert "No such file or directory" in capsys.readouterr().err


def test_a_mistyped_input_path_leaves_the_output_file_alone(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    out = tmp_path / "scores.jsonl"
    out.write_text("earlier scores\n", encoding="utf-8")
    assert cli.main(["score", *MODEL_ARGS, str(tmp_path / "missing.jsonl"), "-o", str(out)]) == 2
    assert out.read_text(encoding="utf-8") == "earlier scores\n"


def test_check_reports_each_roles_own_model(fake_judge: JudgeFakes) -> None:
    # A judge whose verifier runs on LiteLLM; its judge stays on Valar (``--model`` sets both, the API one per role).
    judge = Judge(model={"judge": JUDGE_MODEL, "verifier": "litellm:gpt-4.1"})
    out = io.StringIO()
    assert cli._check(judge, "nimble", out) == 1  # noqa: SLF001 — the command's output, for a model per role
    lines = out.getvalue().splitlines()
    assert any(line.startswith("judge") and line.endswith("ok") for line in lines)
    assert any(line.startswith("verifier") and "failed" in line and "OPENAI_API_KEY" in line for line in lines)


def test_a_missing_evidence_key_stops_the_run_before_any_answer(
    tmp_path: Path,
    fake_judge: JudgeFakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("EXA_API_KEY")
    out = tmp_path / "scores.jsonl"
    assert (
        cli.main(
            [
                "score",
                *MODEL_ARGS,
                str(_answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))),
                "-o",
                str(out),
            ]
        )
        == 2
    )
    assert "EXA_API_KEY" in capsys.readouterr().err
    assert fake_judge.model.calls == [] and not out.exists()


@pytest.mark.parametrize(("dry_run", "code"), [(True, 1), (False, 2)])
def test_a_pinned_provider_without_its_key_is_a_message_not_a_traceback(
    dry_run: bool,
    code: int,
    tmp_path: Path,
    fake_judge: JudgeFakes,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run directory records the pinned provider by name; it never needs the provider's key to do so."""
    monkeypatch.delenv("EXA_API_KEY")
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    args = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(tmp_path / "run"), "--evidence", "exa"]
    assert cli.main(args + (["--dry-run"] if dry_run else [])) == code
    printed = capsys.readouterr()
    assert "EXA_API_KEY" in printed.out + printed.err and "Traceback" not in printed.err
    assert fake_judge.model.calls == []


def test_an_unknown_key_is_an_invalid_line(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    misnamed = {"question": "q", "answer": "x", "sources": [{"url": "https://a.example"}]}
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(_answers(tmp_path, json.dumps(misnamed))), "-o", str(out)]) == 1
    assert read_rows(out)[0]["error"].startswith("invalid line") and "sources" in read_rows(out)[0]["error"]


def test_a_run_dir_records_the_command_line_but_no_environment_value(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("WEB_EVALS_VALAR_WINDOW", "flex")
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    args = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(tmp_path / "run"), "--concurrency", "2"]
    assert cli.main(args) == 0
    manifest = json.loads((tmp_path / "run" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["command"] == ["web-evals", *args]
    assert "test-key" not in json.dumps(manifest)  # the keys fake_judge set
    assert manifest["call_settings"]["window"] == "flex"  # what the environment set is there as the setting it is


@pytest.mark.parametrize("command", [["check"], ["score", "answers.jsonl"], ["score", "answers.jsonl", "--dry-run"]])
def test_a_command_that_calls_models_needs_a_model(
    command: list[str], fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exited:
        cli.main(command)
    assert exited.value.code == 2  # a usage error, before any call
    err = capsys.readouterr().err
    assert "--model is required" in err and "no default model" in err
    for form in ("valar:zai-org/GLM-5.3", "bedrock:global.anthropic.claude-sonnet-4-6", "openrouter/z-ai/glm-5"):
        assert form in err
    assert "web-evals-v1.0's published scores were measured with valar:zai-org/GLM-5.3" in err
    assert fake_judge.model.calls == []


def test_like_takes_the_model_from_the_recorded_run(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    first, again = tmp_path / "first", tmp_path / "again"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(first)]) == 0
    assert cli.main(["score", str(answers), "--run-dir", str(again), "--like", str(first)]) == 0  # no --model
    manifest = json.loads((again / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["models"] == {"judge": JUDGE_MODEL, "verifier": JUDGE_MODEL}


def test_a_dry_run_on_a_new_run_dir_writes_nothing(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    run = tmp_path / "run"
    cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--dry-run"])
    assert not run.exists()
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]) == 0  # the real run is not refused


def test_a_damaged_manifest_is_a_message_not_a_traceback(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text('{"input": "answers.jsonl"}', encoding="utf-8")
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]) == 2
    err = capsys.readouterr().err
    assert "manifest.json can't be read" in err and "new directory" in err and "Traceback" not in err


def test_a_line_that_is_not_utf8_is_an_invalid_line(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = tmp_path / "answers.jsonl"
    good = json.dumps({"question": "q", "answer": "x"}).encode()
    answers.write_bytes(good + b"\n" + b'{"question": "q\xff", "answer": "x"}\n' + good + b"\n")
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 1
    rows = read_rows(out)
    assert [r["line"] for r in rows] == [1, 2, 3]
    assert rows[1]["error"] == "invalid line: not UTF-8"
    assert rows[0]["error"] is None and rows[2]["error"] is None


@pytest.mark.parametrize(
    ("args", "message"),
    [(["--max-cost-usd", "nan"], "--max-cost-usd must be above 0"), (["--concurrency", "0"], "--concurrency must be")],
)
def test_a_cap_or_concurrency_that_cant_work_is_a_usage_error(
    args: list[str], message: str, tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    with pytest.raises(SystemExit) as exited:
        cli.main(["score", *MODEL_ARGS, str(answers), *args])
    assert exited.value.code == 2 and message in capsys.readouterr().err


def test_report_on_a_scores_file_cut_off_mid_write_says_so_and_reads_the_rest(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, *(json.dumps({"question": f"q{i}", "answer": "x"}) for i in range(2)))
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 0
    out.write_text(out.read_text(encoding="utf-8") + '{"id": "q2", "line": 3, "judge', encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["report", str(out)]) == 0
    printed = capsys.readouterr()
    assert json.loads(printed.out)["answers"] == 2
    assert "line 3" in printed.err and "cut off" in printed.err


def test_reuse_evidence_from_a_cut_off_scores_file_uses_the_whole_lines(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, *(json.dumps({"question": f"q{i}", "answer": "x"}) for i in range(2)))
    first = tmp_path / "first.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(first)]) == 0
    first.write_text(first.read_text(encoding="utf-8") + '{"id": "q2", "li', encoding="utf-8")
    capsys.readouterr()
    again = tmp_path / "again.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(again), "--reuse-evidence", str(first)]) == 0
    err = capsys.readouterr().err
    assert "line 3 was cut off" in err and "2 saved fact-check(s)" in err


def test_a_missing_key_leaves_the_run_dir_unstarted(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    run = tmp_path / "run"
    args = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(run)]
    monkeypatch.delenv("EXA_API_KEY")
    assert cli.main(args) == 2
    assert not run.exists()
    monkeypatch.setenv("EXA_API_KEY", "test-key")
    assert cli.main(args) == 0  # the key given, the same run starts: no --resume asked for


def test_a_byte_order_mark_does_not_make_the_first_line_invalid(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers = tmp_path / "answers.jsonl"
    answers.write_bytes(b"\xef\xbb\xbf" + json.dumps({"question": "q", "answer": "x"}).encode() + b"\n")
    out = tmp_path / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(out)]) == 0
    assert read_rows(out)[0]["error"] is None


def test_report_on_a_directory_that_is_not_a_run_leaves_its_scores_alone(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _answers(tmp_path, json.dumps({"question": "q", "answer": "x"}))
    copied = tmp_path / "copied"
    copied.mkdir()
    scores = copied / "scores.jsonl"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "-o", str(scores)]) == 0
    before = scores.read_bytes()
    assert cli.main(["report", str(copied)]) == 2
    assert scores.read_bytes() == before
    assert "manifest.json" in capsys.readouterr().err


def _manifest(run_dir: Path) -> dict[str, object]:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))


def _questions(tmp_path: Path) -> Path:
    return _answers(tmp_path, *(json.dumps({"question": f"Question {i}?", "answer": "x"}) for i in range(12)))


def test_an_excluded_provider_is_never_called_needs_no_key_and_is_recorded(
    tmp_path: Path, fake_judge: JudgeFakes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("NIMBLE_API_KEY")
    run = tmp_path / "run"
    args = ["score", *MODEL_ARGS, str(_questions(tmp_path)), "--run-dir", str(run), "--exclude-evidence", "nimble"]
    assert cli.main(args) == 0
    assert fake_judge.providers() and "nimble" not in fake_judge.providers()
    assert _manifest(run)["excluded_evidence"] == ["nimble"]
    assert all(
        row["judgement"]["settings"]["excluded_evidence"] == ["nimble"] for row in read_rows(run / "scores.jsonl")
    )


def test_exclude_evidence_may_be_repeated(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    out = tmp_path / "s.jsonl"
    args = ["score", *MODEL_ARGS, str(_questions(tmp_path)), "-o", str(out)]
    assert cli.main([*args, "--exclude-evidence", "parallel", "--exclude-evidence", "nimble"]) == 0
    assert set(fake_judge.providers()) == {"exa"}
    assert read_rows(out)[0]["judgement"]["settings"]["excluded_evidence"] == ["nimble", "parallel"]


def test_pinning_an_excluded_provider_is_a_usage_error(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    args = ["score", *MODEL_ARGS, str(_questions(tmp_path)), "--evidence", "exa", "--exclude-evidence", "exa"]
    with pytest.raises(SystemExit) as exited:
        cli.main(args)
    assert exited.value.code == 2 and "--evidence exa is also excluded" in capsys.readouterr().err
    assert fake_judge.model.calls == []


def test_excluding_every_provider_is_a_usage_error(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    excluded = [arg for p in ("nimble", "exa", "parallel") for arg in ("--exclude-evidence", p)]
    with pytest.raises(SystemExit) as exited:
        cli.main(["check", *MODEL_ARGS, *excluded])
    assert exited.value.code == 2 and "every evidence provider" in capsys.readouterr().err


def test_like_replays_the_exclusion_and_refuses_another(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers = _questions(tmp_path)
    first, again, other = tmp_path / "first", tmp_path / "again", tmp_path / "other"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(first), "--exclude-evidence", "nimble"]) == 0
    fake_judge.web_calls.clear()
    assert cli.main(["score", str(answers), "--run-dir", str(again), "--like", str(first)]) == 0
    assert _manifest(again)["excluded_evidence"] == ["nimble"]
    assert "nimble" not in fake_judge.providers()
    assert "excluded_evidence nimble" in capsys.readouterr().err
    like_other = ["score", str(answers), "--run-dir", str(other), "--like", str(first), "--exclude-evidence", "exa"]
    assert cli.main(like_other) == 2
    assert "--exclude-evidence exa (recorded: nimble)" in capsys.readouterr().err


def test_a_resume_with_another_exclusion_is_refused(
    tmp_path: Path, fake_judge: JudgeFakes, capsys: pytest.CaptureFixture[str]
) -> None:
    answers, run = _questions(tmp_path), tmp_path / "run"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--exclude-evidence", "nimble"]) == 0
    resumed = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(run), "--resume"]
    assert cli.main(resumed) != 0
    assert "excluded_evidence" in capsys.readouterr().err


def test_reused_evidence_from_an_excluded_provider_is_gathered_again(tmp_path: Path, fake_judge: JudgeFakes) -> None:
    answers, first, again = _questions(tmp_path), tmp_path / "first", tmp_path / "again"
    assert cli.main(["score", *MODEL_ARGS, str(answers), "--run-dir", str(first)]) == 0
    assert "nimble" in {row["evidence"]["evidence_provider"] for row in read_rows(first / "scores.jsonl")}
    args = ["score", *MODEL_ARGS, str(answers), "--run-dir", str(again), "--reuse-evidence", str(first)]
    assert cli.main([*args, "--exclude-evidence", "nimble"]) == 0
    assert "nimble" not in {row["evidence"]["evidence_provider"] for row in read_rows(again / "scores.jsonl")}
