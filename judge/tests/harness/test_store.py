"""A run directory on its own: its manifest, the resume check, its lock and the saved records."""

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from fakes import GOLDEN_DIR, V1, score_record
from web_evals.clients.models.base import CallSettings
from web_evals.harness.records import Manifest, ScoreRecord
from web_evals.harness.report_html import render_html
from web_evals.harness.store import (
    ManifestUnreadable,
    NotARunDir,
    RunDir,
    RunDirHoldsARun,
    RunDirLocked,
    RunSettingsChanged,
    is_done,
    read_run,
    write_atomic,
)
from web_evals.harness.summary import summarize

MANIFEST = Manifest(
    input="answers.jsonl",
    input_sha256="a" * 64,
    judge_version="web-evals-v1.0",
    version_sha256="b" * 64,
    models={"judge": "valar:m", "verifier": "valar:m"},
    evidence="version",
    call_settings=CallSettings(window="standard"),
    web_evals="1.0.0",
    started_at=datetime(2026, 1, 2, tzinfo=UTC),
)
# Another value of each setting a resume must match.
CHANGED: dict[str, Any] = {
    "input_sha256": "c" * 64,
    "judge_version": "web-evals-v1.1",
    "version_sha256": "d" * 64,
    "models": {"judge": "valar:other", "verifier": "valar:m"},
    "thinking_budget": V1.params.thinking_budget.model_copy(
        update={"verifier": V1.params.thinking_budget.verifier.model_copy(update={"verify": 0})}
    ),
    "effort": V1.params.effort.model_copy(
        update={"verifier": V1.params.effort.verifier.model_copy(update={"verify": "max"})}
    ),
    "thinking_control": {"judge": "effort", "verifier": "budget"},
    "evidence": "exa",
    "excluded_evidence": ["nimble"],
    "call_settings": CallSettings(window="flex"),
    "web_evals": "1.0.1",
    "repeats": 3,
}


def test_a_new_run_dir_gets_its_manifest_and_an_answers_folder(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    assert run.manifest() is None
    run.start(MANIFEST, resume=False)
    assert run.manifest() == MANIFEST
    assert run.answers.is_dir()


def test_a_folder_that_holds_something_else_is_refused(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("mine", encoding="utf-8")
    with pytest.raises(NotARunDir, match="is not a run directory"):
        RunDir(tmp_path).start(MANIFEST, resume=False)


def test_a_started_run_needs_resume(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    run.start(MANIFEST, resume=False)
    with pytest.raises(RunDirHoldsARun, match="--resume"):
        run.start(MANIFEST, resume=False)
    # Neither the start time, the input's name nor the command line is a setting.
    later = {"started_at": datetime.now(UTC), "input": "copy.jsonl", "command": ["web-evals", "score", "copy.jsonl"]}
    run.start(MANIFEST.model_copy(update=later), resume=True)


def test_the_fingerprint_is_every_setting_that_can_move_a_score() -> None:
    assert set(MANIFEST.fingerprint()) == set(CHANGED)


@pytest.mark.parametrize("key", list(CHANGED))
def test_a_resume_is_refused_when_a_setting_that_moves_a_score_changed(key: str, tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    run.start(MANIFEST, resume=False)
    with pytest.raises(RunSettingsChanged, match=rf"other settings \({key}\)"):
        run.start(MANIFEST.model_copy(update={key: CHANGED[key]}), resume=True)


def test_the_lock_is_held_by_one_writer_and_released_after(tmp_path: Path) -> None:
    run = RunDir(tmp_path)
    with run.lock():
        assert (tmp_path / ".lock").read_text(encoding="utf-8").startswith("pid ")
        with pytest.raises(RunDirLocked, match="locked by another run"), run.lock():
            pass
    assert not (tmp_path / ".lock").exists()
    with run.lock():  # free again
        pass


def test_records_come_back_in_input_order_and_a_broken_file_is_none(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    run.start(MANIFEST, resume=False)
    for line in (12, 3, 7):
        run.save(score_record(line))
    (run.answers / "000005.json").write_text("{not json", encoding="utf-8")
    (run.answers / "000006.json").write_text('{"line": 6}', encoding="utf-8")  # JSON, but not a score record
    assert [r.line for r in run.records()] == [3, 7, 12]
    assert run.saved(3) == score_record(3)
    assert run.saved(5) is None and run.saved(6) is None and run.saved(4) is None


def test_an_answer_file_that_is_not_utf8_is_none(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    run.start(MANIFEST, resume=False)
    run.save(score_record(3))
    (run.answers / "000005.json").write_bytes(b'{"id": "q\xff"}')
    assert run.saved(5) is None
    assert [r.line for r in run.records()] == [3]


@pytest.mark.parametrize(
    ("record", "done"),
    [
        (None, False),
        (score_record(error="failed: blip"), False),
        (score_record(overall=None), False),  # every dimension failed
        (score_record(), True),
    ],
)
def test_only_a_record_with_an_overall_is_done(record: ScoreRecord | None, done: bool) -> None:
    assert is_done(record) is done


def test_an_atomic_write_leaves_no_temporary_file(tmp_path: Path) -> None:
    write_atomic(tmp_path / "a.json", "one")
    write_atomic(tmp_path / "a.json", "two")
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]
    assert (tmp_path / "a.json").read_text(encoding="utf-8") == "two"


def _within(saved: Any, now: Any) -> bool:
    """Whether every key ``saved`` holds is in ``now`` with the same value, nested."""
    if isinstance(saved, dict):
        return isinstance(now, dict) and all(k in now and _within(v, now[k]) for k, v in saved.items())
    return bool(saved == now)


def test_a_run_dir_this_release_saved_still_loads(tmp_path: Path) -> None:
    # ``golden/saved_run``: a run directory as web-evals 1.0 writes it (a scored answer, one whose fact-check failed,
    # an invalid line and one with a schema), less its report.html, its evidence keys made plain (gitleaks reads a
    # random hex key as a secret). It is frozen on purpose: never rewrite it to make this test pass. A change that
    # fails here can't read a run people already saved; make it read the old form too, or say in CHANGELOG.md that
    # such runs no longer load.
    run = RunDir(shutil.copytree(GOLDEN_DIR / "saved_run", tmp_path / "run"))
    manifest = run.manifest()
    assert manifest is not None and manifest.fingerprint()["call_settings"] == {
        "api_base": None, "thinking": {}, "window": "standard", "routing": {}
    }  # fmt: skip
    # Every answer file reads (``records`` skips one that doesn't), and as its line in scores.jsonl.
    records = run.records()
    assert [r.line for r in records] == [1, 2, 3, 4] and [is_done(r) for r in records] == [True, False, False, True]
    assert [r.failure for r in records] == [None, None, "invalid_line", None]  # 2 scored; its fact-check failed
    lines = (run.path / "scores.jsonl").read_text(encoding="utf-8").splitlines()
    assert records == [ScoreRecord.model_validate_json(line) for line in lines]
    # Every figure the saved summary holds comes out the same; a field added since may be new.
    summary = summarize(records)
    saved = json.loads((run.path / "summary.json").read_text(encoding="utf-8"))
    assert _within(saved, summary.model_dump(mode="json"))
    assert summary.cost.total_usd == 0.0444  # the three answers that ran; the invalid line made no call
    assert "<html" in render_html(records, summary, manifest)


def test_check_writes_nothing(tmp_path: Path) -> None:
    run = RunDir(tmp_path / "run")
    assert run.check(MANIFEST, resume=True) is None
    assert not run.path.exists()


@pytest.mark.parametrize("text", ['{"input": "answers.jsonl"}', "not json", "\udcff"])
def test_an_unreadable_manifest_is_named(tmp_path: Path, text: str) -> None:
    (tmp_path / "manifest.json").write_bytes(text.encode("utf-8", "surrogateescape"))
    with pytest.raises(ManifestUnreadable, match="Pick a new directory"):
        RunDir(tmp_path).start(MANIFEST, resume=True)


# --------------------------------------------------------------------------- a scores file cut off mid-write


def _scores_file(tmp_path: Path, tail: str) -> Path:
    path = tmp_path / "scores.jsonl"
    full = "".join(score_record(n).model_dump_json() + "\n" for n in (1, 2))
    path.write_text(full + tail, encoding="utf-8")
    return path


def test_a_cut_off_last_line_is_left_out_and_reported(tmp_path: Path) -> None:
    cut = score_record(3).model_dump_json()[:40]  # a run killed mid-append: no newline at the end
    notes: list[str] = []
    records, manifest = read_run(_scores_file(tmp_path, cut), on_cut_off=notes.append)
    assert [r.line for r in records] == [1, 2] and manifest is None
    assert len(notes) == 1 and "line 3" in notes[0] and "cut off" in notes[0]


def test_a_complete_file_reports_nothing(tmp_path: Path) -> None:
    notes: list[str] = []
    records, _ = read_run(_scores_file(tmp_path, ""), on_cut_off=notes.append)
    assert [r.line for r in records] == [1, 2] and notes == []


@pytest.mark.parametrize("tail", ['{"not": "a record"}\n', "garbage\n"])
def test_a_bad_line_that_was_written_whole_is_still_an_error(tmp_path: Path, tail: str) -> None:
    with pytest.raises(ValueError):
        read_run(_scores_file(tmp_path, tail))


def test_a_bad_line_before_the_end_is_still_an_error(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    path.write_text("garbage\n" + score_record(2).model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_run(path)


# --------------------------------------------------------------------------- stored models are strict


def test_a_record_with_a_field_it_doesnt_know_is_not_a_record() -> None:
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        ScoreRecord.model_validate({"id": None, "line": 1, "judge_version": "x", "anything": 1})


@pytest.mark.parametrize(
    ("score", "status"), [(None, "scored"), (42.0, "scored"), (0.5, "scored"), (7.0, "error"), (7.0, "not_applicable")]
)
def test_a_dimension_score_must_match_its_status(score: float | None, status: str) -> None:
    from pydantic import ValidationError

    from web_evals.types import Dimension

    with pytest.raises(ValidationError):
        Dimension(score=score, text="", status=status)  # type: ignore[arg-type]


def test_a_saved_record_reads_back_whole_and_frozen(tmp_path: Path) -> None:
    from pydantic import ValidationError

    record = ScoreRecord.model_validate_json(score_record().model_dump_json())
    assert record == score_record()
    with pytest.raises(ValidationError):
        record.line = 2  # type: ignore[misc]


def _two_records(tmp_path: Path, tail: bytes = b"", *, id_text: str | None = None) -> Path:
    path = tmp_path / "scores.jsonl"
    full = "".join(score_record(n, id=id_text).model_dump_json() + "\n" for n in (1, 2))
    path.write_bytes(full.encode("utf-8") + tail)
    return path


@pytest.mark.parametrize("separator", [" ", " ", "\u0085", "\r"])
def test_only_a_newline_ends_a_record(tmp_path: Path, separator: str) -> None:
    # Text quoted from a page can hold a Unicode line separator, which JSON writes as it is.
    records, _ = read_run(_two_records(tmp_path, id_text=f"a{separator}b"))
    assert [r.id for r in records] == [f"a{separator}b"] * 2


def test_a_last_line_cut_inside_a_character_is_left_out(tmp_path: Path) -> None:
    cut = score_record(3, id="—").model_dump_json().encode("utf-8")
    cut = cut[: cut.index("—".encode()) + 1]  # one byte of the dash's three
    notes: list[str] = []
    records, _ = read_run(_two_records(tmp_path, cut), on_cut_off=notes.append)
    assert [r.line for r in records] == [1, 2] and len(notes) == 1


def test_a_bad_line_before_a_cut_off_last_line_is_still_an_error(tmp_path: Path) -> None:
    path = tmp_path / "scores.jsonl"
    path.write_text("garbage\n" + score_record(2).model_dump_json() + "\n" + '{"id": "q3", "li', encoding="utf-8")
    with pytest.raises(ValueError):
        read_run(path)
