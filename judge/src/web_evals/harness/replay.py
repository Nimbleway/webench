"""A recorded run repeated: its configuration given to a new judge (``--like``), and its evidence reused
(``--reuse-evidence``).

A run directory's configuration is its manifest's; a scores file's is its records' (``Configuration.of_record``), and
every record must agree. The replay sets the judge version (and with it the version's thinking budget and effort per
stage and dimension, which must match the recorded ones, as must which of them each role's model takes), each role's
model, the evidence pin, the evidence providers excluded and every call setting a resume
compares, explicitly, so neither the environment nor a default changes them. Hosts and keys stay this
machine's: where calls go and what pays for them are not part of what is asked.

The web is live, so evidence gathered again differs; scoring saved evidence again is what repeats a score most nearly.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel

from web_evals._version import __version__
from web_evals.clients.evidence.web_tools import WebRouterEvidence
from web_evals.clients.models.refs import model_ref
from web_evals.harness.records import Configuration
from web_evals.harness.store import read_run
from web_evals.judge import Judge
from web_evals.types import Evidence


class ReplayError(ValueError):
    """A recorded run that can't be repeated as asked: say why."""


class NoManifest(ReplayError):
    """A directory to repeat with no manifest: not a run directory."""


class NothingToRepeat(ReplayError):
    """A scores file with no line that has evidence or a judgement."""


class SeveralRuns(ReplayError):
    """A scores file whose lines were produced by more than one configuration."""


class LikeConflicts(ReplayError):
    """A flag given with --like that the recorded run sets differently."""


class ToolsOfItsOwn(ReplayError):
    """A run whose evidence came from the caller's own tools, which a run can't call again."""


class ReleaseChanged(ReplayError):
    """A run recorded on another release or version file, without --allow-release-change."""


@dataclass(frozen=True)
class Replay:
    judge: Judge
    pinned: str | None  # the evidence provider for every answer; None: the version's pick
    applied: list[str]  # one line per setting replayed
    changed: list[str]  # what differs from the recording and ``allow_release_change`` let through


def configuration(path: Path, *, on_cut_off: Callable[[str], None] | None = None) -> Configuration:
    """The configuration of the run in ``path``: a run directory's manifest, or what every record of a scores file
    was produced with.

    Raises:
        OSError: ``path`` can't be read.
        ValueError: a line or the manifest isn't one; ``ReplayError``: no run, or records of several runs.
    """
    records, manifest = read_run(path, on_cut_off=on_cut_off)
    if manifest is not None:
        return manifest
    if path.is_dir():
        raise NoManifest(f"{path} is not a run directory: it has no manifest.json")
    found: dict[str, tuple[Configuration, int]] = {}
    for record in records:
        recorded = Configuration.of_record(record)
        if recorded is not None:
            found.setdefault(recorded.model_dump_json(), (recorded, record.line))
    if not found:
        raise NothingToRepeat(f"{path} has no result to repeat: no line has evidence or a judgement")
    if len(found) > 1:
        (first, line), (other, other_line) = list(found.values())[:2]
        a, b = first.model_dump(mode="json"), other.model_dump(mode="json")
        differ = ", ".join(name for name in a if a[name] != b[name])
        raise SeveralRuns(
            f"{path} holds results of {len(found)} configurations (line {line} and line {other_line} differ in "
            f"{differ}): their scores aren't one run's. Repeat one run's lines."
        )
    return next(iter(found.values()))[0]


def replay(
    path: Path,
    *,
    judge_version: str | None = None,
    model: str | None = None,
    evidence: str | None = None,
    exclude_evidence: list[str] | None = None,
    allow_release_change: bool = False,
    on_cut_off: Callable[[str], None] | None = None,
) -> Replay:
    """The judge and evidence pin the run in ``path`` was asked with. ``judge_version``, ``model``, ``evidence`` and
    ``exclude_evidence`` are what the user also gave: each must agree with the recording.

    Raises:
        OSError: ``path`` can't be read.
        ValueError: it holds no run; ``ReplayError``: a flag conflicts with it, its evidence can't be replayed, or this
            release or the version file's digest differs from the recording without ``allow_release_change``.
    """
    recorded = configuration(path, on_cut_off=on_cut_off)
    judge = Judge(
        version=recorded.judge_version,
        model=recorded.models,
        call_settings=recorded.call_settings,
        exclude_evidence_providers=recorded.excluded_evidence,
    )
    pinned = None if recorded.evidence == "version" else recorded.evidence
    conflicts = [
        f"{flag} {given} (recorded: {wanted})"
        for flag, given, wanted, same in (
            ("--judge-version", judge_version, recorded.judge_version, judge_version == recorded.judge_version),
            ("--model", model, _models(recorded), all(m == model_ref(model or "") for m in recorded.models.values())),
            ("--evidence", evidence, recorded.evidence, evidence == pinned),
            (
                "--exclude-evidence",
                exclude_evidence and " ".join(sorted(exclude_evidence)),
                _excluded_text(recorded),
                set(exclude_evidence or ()) == set(recorded.excluded_evidence),
            ),
        )
        if given is not None and not same
    ]
    if conflicts:
        raise LikeConflicts(f"--like {path} sets these already, and differently: {'; '.join(conflicts)}")
    if pinned is not None and pinned not in WebRouterEvidence.KNOWN_PROVIDERS:
        raise ToolsOfItsOwn(f"{path} gathered its evidence with tools of its own ({pinned}): a run can't replay them")
    # The thinking budget and effort come from the version file, so the digest's check covers them too; they are named
    # apart so a changed one shows. So is which of them each role's model takes, which the release decides. A run
    # recorded before one of them was has none to compare.
    changed = [
        f"{name}: {was} -> {now}"
        for name, was, now in (
            ("web_evals", recorded.web_evals, __version__),
            ("version_sha256", recorded.version_sha256, judge.version_sha256),
            ("thinking_budget", _json(recorded.thinking_budget), _json(judge.thinking_budget)),
            ("effort", _json(recorded.effort), _json(judge.effort)),
            ("thinking_control", _json(recorded.thinking_control), _json(judge.thinking_control)),
        )
        if was is not None and was != now
    ]
    if changed and not allow_release_change:
        raise ReleaseChanged(
            f"{path} ran on another release or version file ({'; '.join(changed)}): its scores may move. Install "
            f"web-evals {recorded.web_evals}, or pass --allow-release-change to run on this one anyway."
        )
    return Replay(judge, pinned, _applied(recorded, judge), changed)


def _json(value: BaseModel | dict[str, str] | None) -> str | None:
    """``value`` as compact JSON, as ``--like`` shows a change; None stays None (not recorded)."""
    if value is None:
        return None
    return value.model_dump_json() if isinstance(value, BaseModel) else json.dumps(value, separators=(",", ":"))


def _models(recorded: Configuration) -> str:
    return ", ".join(f"{role} {model}" for role, model in sorted(recorded.models.items()))


def _excluded_text(recorded: Configuration) -> str:
    return " ".join(sorted(recorded.excluded_evidence)) or "none"


def _applied(recorded: Configuration, judge: Judge) -> list[str]:
    """A line per setting replayed; a call setting this machine's environment sets otherwise says so."""
    lines = [f"judge_version {recorded.judge_version}"]
    lines += [f"{role} {model}" for role, model in sorted(judge.models.items())]
    lines.append(f"evidence {recorded.evidence}")
    if recorded.excluded_evidence:
        lines.append(f"excluded_evidence {_excluded_text(recorded)}")
    lines.append(f"thinking_budget {judge.thinking_budget.model_dump_json()}")
    lines.append(f"effort {judge.effort.model_dump_json()}")
    sent, environment = judge.call_settings, Judge(version=judge.version, model=dict(judge.models)).call_settings
    for name in sorted(recorded.call_settings.model_fields_set & sent.model_fields_set):
        value, own = getattr(sent, name), getattr(environment, name)
        lines.append(f"{name} {value!r}" + ("" if own == value else f" (the environment's {own!r} is not used)"))
    return lines


def saved_evidence(path: Path, *, on_cut_off: Callable[[str], None] | None = None) -> dict[str, Evidence]:
    """The fact-checks saved in a run directory or scores file that succeeded, by evidence key; a failed one is not
    kept, so its answer is checked again. The key holds the judge version, question, answer and schema, so saved
    evidence only ever scores the answer it was gathered for.

    Raises:
        OSError: ``path`` can't be read.
        ValueError: a line isn't a score record.
    """
    records, _ = read_run(path, on_cut_off=on_cut_off)
    return {r.evidence.key: r.evidence for r in records if r.evidence is not None and r.evidence.report is not None}
