"""A run directory: what a run was asked with and one result file per answer, so a stopped run resumes.

    <run>/manifest.json        what the run was asked with (``Manifest``); a resume must match its fingerprint
    <run>/answers/000001.json  one score record per input line, written whole or not at all
    <run>/scores.jsonl         every record in input order, rewritten at the end of each run
    <run>/summary.json         the aggregates (``summary.Summary``)
    <run>/report.html          the same, readable (``summary.render_html``)
    <run>/events.jsonl         what happened, a line per event as it happened (answers started and ended, retries);
                               appended across resumes
    <run>/traces/000001.jsonl  with --trace: every model call and tool call of the answer, in full
    <run>/.lock                held while a run writes; one writer at a time

``write_report`` writes the summary and page beside any scores JSONL too.

A resume skips the answers that scored (an overall) and runs the rest again. It is refused if anything that can move
a score differs from the manifest: the input file, the judge version or its digest, the models, the evidence pin, the
call settings (but ``records._NOT_FINGERPRINTED``), or the web-evals release. Records are read back as ``ScoreRecord``:
a saved file that isn't one counts as not scored.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from web_evals._version import __version__
from web_evals.harness.records import Like, Manifest, ScoreRecord
from web_evals.harness.report_html import render_html
from web_evals.harness.summary import Summary, summarize
from web_evals.judge import Judge


class RunDirError(RuntimeError):
    """A run directory that can't be used as asked: say why, and how to go on."""


class NotARunDir(RunDirError):
    """The directory holds something other than a run."""


class RunDirHoldsARun(RunDirError):
    """The directory holds a run already, and the run wasn't asked to resume it."""


class RunSettingsChanged(RunDirError):
    """A resume asked with settings that can move a score, other than the run's."""


class RunDirLocked(RunDirError):
    """Another process is writing the run."""


class ManifestUnreadable(RunDirError, ValueError):
    """A run directory's ``manifest.json`` is damaged, or from a release that wrote another shape."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, text: str) -> None:
    """``text`` at ``path``, whole or not at all: a crash mid-write leaves the old file (or none)."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


class RunDir:
    """A run directory; also the ``loop.Sink`` a run with ``--run-dir`` saves to."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.answers = path / "answers"
        self.traces = path / "traces"
        self._events = threading.Lock()

    def event(self, event: dict[str, Any]) -> None:
        """One line of ``events.jsonl``, stamped with the time (UTC)."""
        line = json.dumps({"ts": datetime.now(UTC).isoformat(timespec="milliseconds"), **event}, default=str)
        with self._events, (self.path / "events.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(line + "\n")

    def save_trace(self, line: int, entries: list[dict[str, Any]]) -> None:
        """Input ``line``'s trace, a JSON line per call, replacing any an earlier attempt left."""
        self.traces.mkdir(exist_ok=True)
        write_atomic(self.traces / f"{line:06d}.jsonl", "".join(json.dumps(e, default=str) + "\n" for e in entries))

    @property
    def manifest_path(self) -> Path:
        return self.path / "manifest.json"

    def manifest(self) -> Manifest | None:
        """The run's manifest; None before the run started.

        Raises:
            ManifestUnreadable: the file isn't a manifest this release can read.
        """
        try:
            text = self.manifest_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except UnicodeDecodeError as exc:
            raise self._unreadable(exc) from exc
        try:
            return Manifest.model_validate_json(text)
        except ValidationError as exc:
            raise self._unreadable(exc) from exc

    def _unreadable(self, exc: Exception) -> ManifestUnreadable:
        return ManifestUnreadable(
            f"{self.manifest_path} can't be read ({type(exc).__name__}): it is damaged or from another web-evals "
            "release. Pick a new directory."
        )

    def check(self, manifest: Manifest, *, resume: bool) -> Manifest | None:
        """Whether a run of ``manifest`` can use this directory, writing nothing; its existing manifest, if any.

        Raises:
            RunDirError: the directory holds something else, another run, or a run without ``resume``.
        """
        existing = self.manifest()
        if existing is None:
            if self.path.exists() and any(self.path.iterdir()):
                raise NotARunDir(f"{self.path} exists and is not a run directory: pick an empty or new one")
            return None
        if not resume:
            raise RunDirHoldsARun(
                f"{self.path} holds a run already: pass --resume to finish it, or pick a new directory"
            )
        old, new = existing.fingerprint(), manifest.fingerprint()
        changed = [key for key in new if old[key] != new[key]]
        if changed:
            raise RunSettingsChanged(
                f"{self.path} was run with other settings ({', '.join(changed)}): its scores would not be comparable. "
                "Pick a new directory."
            )
        return existing

    def start(self, manifest: Manifest, *, resume: bool) -> None:
        """Make the run directory for ``manifest``, or check a resumed one matches it (``check``).

        Raises:
            RunDirError: as ``check``.
        """
        existing = self.check(manifest, resume=resume)
        self.answers.mkdir(parents=True, exist_ok=True)
        if existing is None:
            write_atomic(
                self.manifest_path, json.dumps(manifest.model_dump(mode="json"), indent=2, sort_keys=True) + "\n"
            )

    @contextmanager
    def lock(self) -> Iterator[None]:
        """Hold the run's lock: a second writer on the same directory is refused, not interleaved.

        Raises:
            RunDirError: another process holds it.
        """
        path = self.path / ".lock"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder = path.read_text(encoding="utf-8", errors="replace").strip() or "unknown"
            raise RunDirLocked(
                f"{self.path} is locked by another run ({holder}). If no run is writing it, delete {path}."
            ) from None
        try:
            os.write(fd, f"pid {os.getpid()} on {socket.gethostname()}".encode())
        finally:
            os.close(fd)
        try:
            yield
        finally:
            path.unlink(missing_ok=True)

    def _answer_path(self, line: int) -> Path:
        return self.answers / f"{line:06d}.json"

    def saved(self, line: int) -> ScoreRecord | None:
        """The record saved for input ``line``, if any (a file that isn't a score record counts as none)."""
        try:
            return ScoreRecord.model_validate_json(self._answer_path(line).read_text(encoding="utf-8"))
        except (FileNotFoundError, UnicodeDecodeError, ValidationError):
            return None

    def save(self, record: ScoreRecord) -> None:
        write_atomic(self._answer_path(record.line), record.model_dump_json() + "\n")

    def scored(self, line: int) -> bool:
        return is_done(self.saved(line))

    def finish(self) -> tuple[list[ScoreRecord], Summary]:
        """Every saved record and their summary, with ``scores.jsonl``, ``summary.json`` and ``report.html`` rewritten
        from them."""
        records = self.records()
        return records, write_outputs(self.path, records, self.manifest())

    def records(self) -> list[ScoreRecord]:
        """Every saved record, in input order (a file that isn't one is skipped)."""
        rows = []
        for path in sorted(self.answers.glob("*.json")):
            try:
                rows.append(ScoreRecord.model_validate_json(path.read_text(encoding="utf-8")))
            except (UnicodeDecodeError, ValidationError):
                continue
        return rows


def is_done(record: ScoreRecord | None) -> bool:
    """Whether a saved record needs no re-run: it scored, with an overall."""
    return (
        record is not None
        and not record.error
        and record.judgement is not None
        and record.judgement.overall is not None
    )


def read_run(
    path: Path, *, on_cut_off: Callable[[str], None] | None = None
) -> tuple[list[ScoreRecord], Manifest | None]:
    """The records of a run directory and its manifest, or of a scores JSONL file (which has none). A file's last line
    that isn't a record and has no newline after it was cut off mid-write (a run killed while appending): it is left
    out, and ``on_cut_off`` is told which line.

    Raises:
        OSError: ``path`` can't be read.
        ValueError: a line isn't a record (``pydantic.ValidationError``), or the manifest is unreadable
            (``ManifestUnreadable``).
    """
    if path.is_dir():
        run_dir = RunDir(path)
        return run_dir.records(), run_dir.manifest()
    return read_scores(path.read_bytes(), where=str(path), on_cut_off=on_cut_off), None


def read_scores(data: bytes, *, where: str, on_cut_off: Callable[[str], None] | None = None) -> list[ScoreRecord]:
    """The score records of a JSONL file's bytes, every line a record but a last one cut off mid-write (no newline
    after it, even inside a character), which is left out and reported to ``on_cut_off``. Only a newline ends a line:
    a record's text can hold a Unicode line separator, which JSON writes as it is.

    Raises:
        ValueError: a line written whole isn't a record (``pydantic.ValidationError``, ``UnicodeDecodeError``).
    """
    lines = data.split(b"\n")
    cut_off = lines.pop()  # what follows the last newline: empty unless the last line was cut off
    records = []
    for line in lines:
        if line.strip():
            records.append(ScoreRecord.model_validate_json(line.decode("utf-8")))
    if cut_off.strip():
        try:
            records.append(ScoreRecord.model_validate_json(cut_off.decode("utf-8")))
        except (ValidationError, UnicodeDecodeError):
            if on_cut_off:
                on_cut_off(f"{where}: line {len(lines) + 1} was cut off mid-write and is left out")
    return records


def run_manifest(
    judge: Judge,
    answers: Path,
    pinned: str | None,
    *,
    command: list[str] | None = None,
    like: Like | None = None,
    reuse_evidence: str | None = None,
    repeats: int = 1,
) -> Manifest:
    """What a run directory records, and a resume must match (``Manifest.fingerprint``); ``command`` is the command
    line that started it, ``like`` the run it repeats, ``reuse_evidence`` where it reuses saved evidence from."""
    return Manifest(
        input=answers.name,
        input_sha256=file_sha256(answers),
        judge_version=judge.version,
        version_sha256=judge.version_sha256,
        models=dict(judge.models),
        thinking_budget=judge.thinking_budget,
        effort=judge.effort,
        thinking_control=judge.thinking_control,
        evidence=pinned or "version",
        excluded_evidence=list(judge.excluded_evidence_providers),
        call_settings=judge.call_settings,
        web_evals=__version__,
        started_at=datetime.now(UTC).replace(microsecond=0),
        command=command,
        like=like,
        reuse_evidence=reuse_evidence,
        repeats=repeats,
    )


def write_outputs(path: Path, records: list[ScoreRecord], manifest: Manifest | None) -> Summary:
    """``scores.jsonl``, ``summary.json`` and ``report.html`` in ``path``; returns the summary."""
    write_atomic(path / "scores.jsonl", "".join(r.model_dump_json() + "\n" for r in records))
    return write_report(path, records, manifest)


def write_report(
    directory: Path, records: Sequence[ScoreRecord], manifest: Manifest | None = None, *, prefix: str = ""
) -> Summary:
    """``summary.json`` and ``report.html`` in ``directory``, each name after ``prefix``; returns the summary."""
    summary = summarize(records)
    write_atomic(directory / f"{prefix}summary.json", summary.to_json() + "\n")
    write_atomic(directory / f"{prefix}report.html", render_html(records, summary, manifest))
    return summary
