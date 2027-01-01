"""Merge finished builds into one question set: a seeded random N per tool, chosen before any answer exists.

Each tool's kept rows (Research rows only if research-fit) are sorted by id, shuffled by one random stream seeded once
and walked in BUILD_TOOLS order, and the first N taken. Nothing about any vendor's or model's results is used. The
set must share nothing with earlier sets (`overlap`): any overlap stops the merge and lists the ids, unless
`drop_overlap` leaves those rows out before the draw.
"""

import hashlib
import json
import random
import sys
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from question_generation import overlap
from question_generation.fit import FIT_FILE
from question_generation.records import Json
from question_generation.selection import read_jsonl

BUILD_TOOLS = ("search", "research", "extract", "browse")
"""The tools a build can be for, in the order the random stream is used."""
FIT_TOOLS = ("research",)
"""Tools whose rows must pass the research-fit filter."""
QUESTIONS_FILE = "questions.jsonl"
REPORT_FILE = "merge_report.json"
MANIFEST_FILE = "manifest.toml"
"""Makes the set a dataset `webench run --suite` reads as it is."""
WEBENCH_SPLITS = ("pick", "test")
"""The split names webench reads."""


def fit_paths(folder: Path) -> tuple[Path, Path]:
    """Where a build's fit file is looked for: beside kept.jsonl, then the source's tier/ folder."""
    return folder / FIT_FILE, folder / "tier" / FIT_FILE


@dataclass(frozen=True)
class Build:
    """One finished build: its name (folder name), kept rows and research-fit verdicts, if any."""

    name: str
    rows: list[Json]
    fit: dict[str, bool] | None


Pool = dict[str, list[tuple[Build, Json]]]
"""Rows with the build each came from, by tool, in BUILD_TOOLS order."""


class FitMissing(ValueError):
    """A Research build has no research_fit.jsonl, or the file has no verdict for one of its rows."""


class OverlapFound(ValueError):
    """The set overlaps an earlier set or repeats itself."""

    def __init__(self, found: list[overlap.Overlap]) -> None:
        self.found = found
        lines = [f"  {o.id}: {o.kind} {o.key}" for o in found]
        super().__init__(f"{len(found)} rows overlap earlier sets or each other:\n" + "\n".join(lines))


def load_build(folder: Path, name: str | None = None) -> Build:
    """A build folder's kept.jsonl and its fit file, when there is one (see `fit_paths`)."""
    fit_path = next((p for p in fit_paths(folder) if p.exists()), None)
    fit = None
    if fit_path:
        fit = {}
        for row in read_jsonl(fit_path):
            verdict = row.get("research_fit")
            if not isinstance(verdict, bool):
                raise ValueError(f"{fit_path}: research_fit for {row['id']} must be a JSON boolean")
            fit[row["id"]] = verdict
    local_name = folder.name if folder.name not in ("", "..") else folder.resolve().name
    return Build(name or local_name, read_jsonl(folder / "kept.jsonl"), fit)


def pool(builds: Sequence[Build]) -> Pool:
    """Every kept row by tool. Refused: an unknown tool, and a Research row its build's fit file has no verdict for."""
    by: Pool = {t: [] for t in BUILD_TOOLS}
    for b, r in ((build, row) for build in builds for row in build.rows):
        tool = r.get("tool")
        if tool not in by:
            raise ValueError(f"build {b.name}: row {r.get('id')} has tool {tool!r}, not one of {BUILD_TOOLS}")
        if tool in FIT_TOOLS and b.fit is None:
            raise FitMissing(f"build {b.name} has {tool} rows but no {FIT_FILE}: run `question-generation fit`")
        # A fit file from before the build was rerun would otherwise read as "not fit" and quietly shrink the draw.
        if tool in FIT_TOOLS and r["id"] not in (b.fit or {}):
            raise FitMissing(f"build {b.name}: {FIT_FILE} has no verdict for {r['id']}: run `question-generation fit`")
        by[tool].append((b, r))
    return by


def fit_only(rows: Pool) -> Pool:
    """The rows the draw may take: every row, Research ones only if research-fit."""
    return {
        tool: [(b, r) for b, r in of_tool if tool not in FIT_TOOLS or (b.fit or {})[r["id"]]]
        for tool, of_tool in rows.items()
    }


def screened(rows: Pool, earlier: overlap.Index) -> tuple[Pool, list[overlap.Overlap]]:
    """The rows without those that overlap an earlier set or repeat a row kept before them, and what was left out.

    Rows are walked by id, so of two that repeat each other the lowest id stays.
    """
    kept: Pool = {tool: [] for tool in rows}
    seen = overlap.Index()
    left_out: list[overlap.Overlap] = []
    by_id = sorted(((tool, b, r) for tool, of_tool in rows.items() for b, r in of_tool), key=lambda tbr: tbr[2]["id"])
    for tool, b, r in by_id:
        if found := earlier.match(r) or seen.match(r, overlap.INTERNAL_KINDS):
            left_out.append(found)
            continue
        seen.add(r)
        kept[tool].append((b, r))
    return kept, left_out


def sample(built: Pool, eligible: Pool, per_tool: int, seed: int, split: str | None = None) -> tuple[list[Json], Json]:
    """The seeded N per tool of the eligible rows, each tagged with its tool, build and split; and the report."""
    if per_tool < 1:
        raise ValueError("per_tool must be at least 1")
    rng = random.Random(seed)
    extra = {"split": split} if split is not None else {}
    out: list[Json] = []
    report: Json = {}
    for tool in (t for t in BUILD_TOOLS if built[t]):
        kept = sorted(eligible[tool], key=lambda br: br[1]["id"])
        rng.shuffle(kept)
        take = kept[:per_tool]
        report[tool] = {
            "built": len(built[tool]),
            "after_filters": len(kept),
            "taken": len(take),
            "categories": dict(Counter(r["category"] for _, r in take)),
        }
        out += [{**r, "tool_built": tool, "build": b.name, **extra} for b, r in take]
    return out, report


def fingerprint(data: object) -> str:
    """SHA-256 of the data as canonical JSON: a build name can be reused, so the report records what each held."""
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def dataset_manifest(rows: list[Json], questions: bytes, source: str, license_name: str) -> str:
    """The `manifest.toml` that pins the questions file for webench. JSON strings and lists of them are valid TOML."""
    fields = {
        "name": QUESTIONS_FILE,
        "sha256": hashlib.sha256(questions).hexdigest(),
        "source": source,
        "license": license_name,
        "split": rows[0]["split"],
        "tools": [t for t in BUILD_TOOLS if any(r["tool"] == t for r in rows)],
    }
    lines = [f"{key} = {json.dumps(value, ensure_ascii=False)}" for key, value in fields.items()]
    return "\n".join(["[[files]]", *lines]) + "\n"


def merge(
    builds: Sequence[Build],
    out: Path,
    *,
    per_tool: int,
    seed: int,
    exclude: list[Json],
    split: str | None = None,
    drop_overlap: bool = False,
    license_name: str = "not stated",
) -> list[Json]:
    """Draw a new set, check it against earlier sets and itself, and write its questions and report into `out`.

    With a split webench reads, `out` also gets the `manifest.toml` that makes it a dataset for `webench run --suite`.

    Returns the written rows in file order, each tagged with `tool_built`, `build` and, when given, `split`.
    Raises FileExistsError if `out` exists (checked before the draw and again when publishing), FitMissing if a
    Research row has no fit verdict, ValueError for a quota below 1 or an unknown tool, and OverlapFound if a drawn
    row matches an earlier set or another drawn row; `cli.run_merge` exits 1 on OverlapFound. Nothing is written
    when it raises.
    """
    if not exclude:
        print("warning: no --exclude, so nothing was checked for overlap with earlier sets", file=sys.stderr)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"output folder already exists: {out}")

    built = pool(builds)
    eligible, dropped = screened(fit_only(built), overlap.index(exclude)) if drop_overlap else (fit_only(built), [])
    rows, report = sample(built, eligible, per_tool, seed, split)
    if found := overlap.find(overlap.index(exclude), rows):
        raise OverlapFound(found)
    by_kind: dict[str, list[str]] = {}
    for item in dropped:
        by_kind.setdefault(item.kind, []).append(item.id)
    report["overlap"] = {"earlier_rows": len(exclude), "dropped": by_kind}
    report["settings"] = {"per_tool": per_tool, "seed": seed, "split": split, "drop_overlap": drop_overlap}
    report["inputs"] = {
        "builds": [{"build": b.name, "sha256": fingerprint([b.rows, b.fit])} for b in builds],
        "exclude_sha256": fingerprint(exclude),
    }

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=overlap.STAGING_PREFIX) as tmp:
        staging = Path(tmp) / "set"
        staging.mkdir()
        questions = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (staging / QUESTIONS_FILE).write_bytes(questions)
        if rows and split in WEBENCH_SPLITS:
            source = f"question-generation merge, seed {seed}: {', '.join(b.name for b in builds)}"
            manifest = dataset_manifest(rows, questions, source, license_name)
            (staging / MANIFEST_FILE).write_text(manifest, encoding="utf-8")
        else:
            print(f"note: no {MANIFEST_FILE}: webench runs a set with --split pick or --split test", file=sys.stderr)
        (staging / REPORT_FILE).write_text(json.dumps(report, indent=1))
        # mkdir claims `out` atomically; the files then move into that empty folder of ours. Moving files, not the
        # folder, works on Windows too, where a rename never replaces an existing folder.
        try:
            out.mkdir()
        except FileExistsError as ex:
            raise FileExistsError(f"output folder already exists: {out}") from ex
        for staged in staging.iterdir():
            staged.replace(out / staged.name)
    return rows
