"""Where a judge pass writes: its verdict file and its stored evidence, each atomically.

The first pass is the run's own: ``<run>/verdicts/<scorer-version>.jsonl`` and
``<run>/evidence/<scorer-version>/<key>-<vendor>.json``. The repeat pass, a second independent judging of a sample,
sits apart under ``<run>/repeat/`` with the same layout and its fixed sample beside it, so no board ever reads it.

``scorer_version`` is made path-safe as in ``RunFolder.verdicts``: a pass's evidence folder for a scorer version has
the same stem as that version's verdict file.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from webench.errors import JudgeVersionChanged
from webench.models import Record
from webench.scoring.protocol import EvidenceRecord, Scorer
from webench.store import RunFolder, atomic_write, read_json_record

REPEAT_DIR = "repeat"


class ScoredWith(Record):
    """``verdicts/<scorer version>.version.json``: the judge version's file behind every verdict and all evidence that
    scorer version has in the run, in both passes."""

    schema_version: Literal[1] = 1
    version_sha256: str


@dataclass(frozen=True)
class JudgePass:
    """One judge pass's verdict file and evidence folder."""

    verdict_file: Path
    evidence_dir: Path


def first_pass(folder: RunFolder, scorer_version: str) -> JudgePass:
    """The run's own verdicts, the ones every board counts."""
    verdict_file = folder.verdicts(scorer_version)
    return JudgePass(verdict_file, folder.root / "evidence" / verdict_file.stem)


def repeat_pass(folder: RunFolder, scorer_version: str) -> JudgePass:
    """The repeat pass's verdicts and its own evidence: gathered again, so the pass is independent of the first."""
    first = first_pass(folder, scorer_version)
    root = folder.root / REPEAT_DIR
    return JudgePass(root / "verdicts" / first.verdict_file.name, root / "evidence" / first.verdict_file.stem)


def repeat_sample_path(folder: RunFolder, scorer_version: str) -> Path:
    """``repeat/sample-<scorer version>.json``: the answers the repeat pass judges, fixed before its first verdict."""
    return folder.root / REPEAT_DIR / f"sample-{first_pass(folder, scorer_version).verdict_file.stem}.json"


def _scored_with_path(folder: RunFolder, scorer_version: str) -> Path:
    verdict_file = folder.verdicts(scorer_version)
    return verdict_file.with_name(f"{verdict_file.stem}.version.json")


def check_version_file(folder: RunFolder, scorer: Scorer) -> None:
    """JudgeVersionChanged when ``fix_version_file`` recorded another file under this scorer version."""
    path = _scored_with_path(folder, scorer.scorer_version)
    saved = read_json_record(path, ScoredWith)
    if saved is not None and saved.version_sha256 != scorer.version_sha256:
        raise JudgeVersionChanged(
            f"the file of judge version {scorer.scorer_version} has changed since it judged answers in {folder.root} "
            f"({path}): put it back, or give the changed one a name of its own, so that its scores don't mix with the "
            "earlier ones"
        )


def fix_version_file(folder: RunFolder, scorer: Scorer) -> None:
    """``check_version_file``, then record the file for the next run. Verdicts from before this record was kept are
    taken for this file's: nothing says which one made them."""
    check_version_file(folder, scorer)
    path = _scored_with_path(folder, scorer.scorer_version)
    if not path.exists():
        saved = ScoredWith(version_sha256=scorer.version_sha256)
        atomic_write(path, (saved.model_dump_json(indent=2) + "\n").encode("utf-8"))


def evidence_path(judge_pass: JudgePass, key: str, vendor: str) -> Path:
    return judge_pass.evidence_dir / f"{key}-{vendor}.json"


def read_evidence(judge_pass: JudgePass, key: str, vendor: str) -> EvidenceRecord | None:
    """None when absent; UnknownSchemaVersion for an unknown schema_version."""
    return read_json_record(evidence_path(judge_pass, key, vendor), EvidenceRecord)


def write_evidence(judge_pass: JudgePass, record: EvidenceRecord) -> None:
    path = evidence_path(judge_pass, record.evidence_key, record.evidence_vendor)
    atomic_write(path, record.model_dump_json().encode("utf-8"))
