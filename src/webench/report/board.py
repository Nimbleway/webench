"""``board.json``: every vendor config's metrics and the paired comparisons for one run."""

import contextlib
import itertools
import statistics
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from types import MappingProxyType
from typing import Literal

from pydantic import TypeAdapter

from webench.compare import PAIRINGS, Comparison, Pairing, Scored, compare, default_pairs, per_prompt_quality
from webench.metrics import VendorConfigResult, vendor_config_result
from webench.models import Prompt, Record, Response, RunManifest, Split, Verdict, Vertical
from webench.report.tiers import assign_tiers
from webench.rules import Key, counted_verdicts, final_responses, select_prompts
from webench.store import RunFolder, atomic_write, read_jsonl, read_manifest
from webench.vendors.research_request import sent_as_job

NO_QUALITY: Mapping[str, None] = MappingProxyType({"quality": None, "quality_scored": None, "coverage": None})


class _BoardFields(Record):
    run_hash: str
    scorer_version: str | None
    split: Split
    tools: dict[Vertical, list[VendorConfigResult]]
    comparisons: list[Comparison]
    created_at: datetime
    seed: int


class _CountedBoard(_BoardFields):
    n_prompts: dict[Vertical, int]
    """All questions in the reported split per tool, including those no config answered."""
    job_requests: dict[str, int]
    """Attempted questions sent as a vendor job, keyed by config name or by hash if the name was reused."""


class Board(_CountedBoard):
    schema_version: Literal[4]
    scope: Literal["full_split", "subset"]
    """Whether the metrics cover the whole split or an explicit selection of prompts."""


class SubsetBoard(Board):
    """Metrics and denominators for an explicit selection of prompts."""

    scope: Literal["subset"]
    prompt_ids: list[str]


class LabelBoard(SubsetBoard):
    """Metrics and denominators for the prompts with one label."""

    label: str


class LegacyBoard(_BoardFields):
    """Schema 1 and 2 metrics can still be read, but lack the full-split denominator and how questions were sent."""

    schema_version: Literal[1, 2]


class LegacyLabelBoard(LegacyBoard):
    """Schema 1 or 2 metrics for a labelled subset."""

    label: str
    prompt_ids: list[str]


class LegacyPromptCountBoard(_BoardFields):
    """The provider builder's schema 2 recorded prompt counts but no explicit scope or job counts."""

    schema_version: Literal[2]
    n_prompts: dict[Vertical, int]


class LegacyPromptCountLabelBoard(LegacyPromptCountBoard):
    label: str
    prompt_ids: list[str]


class LegacyCountedBoard(_CountedBoard):
    """Schema 3 could serialize subset metrics without their selected IDs."""

    schema_version: Literal[3]


class LegacyCountedSubsetBoard(LegacyCountedBoard):
    prompt_ids: list[str]


class LegacyCountedLabelBoard(LegacyCountedSubsetBoard):
    label: str


BoardDocument = (
    Board
    | SubsetBoard
    | LabelBoard
    | LegacyBoard
    | LegacyLabelBoard
    | LegacyPromptCountBoard
    | LegacyPromptCountLabelBoard
    | LegacyCountedBoard
    | LegacyCountedSubsetBoard
    | LegacyCountedLabelBoard
)
_BOARD_DOCUMENT: TypeAdapter[BoardDocument] = TypeAdapter(BoardDocument)


def parse_board(data: bytes) -> BoardDocument:
    """Read full or subset boards, preserving the recorded shape."""
    return _BOARD_DOCUMENT.validate_json(data)


def _ranked(results: list[VendorConfigResult]) -> list[VendorConfigResult]:
    """By tier, best quality first inside one; the unscored last, by name."""
    return sorted(
        results,
        key=lambda result: (
            result.tier is None,
            result.tier or 0,
            -(result.quality.mean if result.quality else 0.0),
            result.vendor_config,
        ),
    )


TIER_FIELDS: Mapping[Pairing, str] = MappingProxyType({"all_asked": "tier", "both_scored": "tier_both_scored"})
"""The result field that holds the tier under each pairing."""


def _tiered(results: list[VendorConfigResult], scored: Scored, *, seed: int, split: Split) -> list[VendorConfigResult]:
    """One tool's results with their tiers under each pairing (report.tiers), from the prompts each has. Leaders are
    picked by the unrounded mean of those prompts (then by name): the result's own mean is rounded for display, and
    two that round the same can still be told apart."""
    names = {result.vendor_config_hash: result.vendor_config for result in results}
    updates: dict[str, dict[str, int]] = {config_hash: {} for config_hash in names}
    for pairing, field in TIER_FIELDS.items():
        every = {
            config_hash: per_prompt_quality(
                scored.prompts,
                scored.finals,
                verdicts=scored.verdicts,
                vendor_config_hash=config_hash,
                pairing=pairing,
                split=split,
            )
            for config_hash in names
        }
        per_prompt = {config_hash: quality for config_hash, quality in every.items() if quality}  # the scored only
        means = {config_hash: statistics.fmean(quality.values()) for config_hash, quality in per_prompt.items()}
        ranked = sorted(per_prompt, key=lambda config_hash: (-means[config_hash], names[config_hash]))
        for config_hash, tier in assign_tiers(ranked, per_prompt, seed=seed).items():
            updates[config_hash][field] = tier
    return [result.model_copy(update=updates[result.vendor_config_hash]) for result in results]


def _comparable(
    manifest: RunManifest,
    prompts: list[Prompt],
    finals: Mapping[Key, Response],
    verdicts: Mapping[str, Verdict],
    seed: int,
    split: Split,
) -> list[Comparison]:
    """Every default pair under every pairing that has a prompt both sides have."""
    comparisons: list[Comparison] = []
    for (lower, higher), pairing in itertools.product(default_pairs(manifest), PAIRINGS):
        with contextlib.suppress(ValueError):  # no prompt both sides have under this pairing: nothing to compare
            comparisons.append(
                compare(lower, higher, Scored(prompts, finals, verdicts), pairing=pairing, seed=seed, split=split)
            )
    return comparisons


@dataclass(frozen=True)
class RunData:
    """A run folder's run.json, prompts, final responses and counted verdicts, read once for every board of it."""

    manifest: RunManifest
    prompts: list[Prompt]
    finals: Mapping[Key, Response]
    scorer_version: str | None
    verdicts: Mapping[str, Verdict]


def load_run(folder: RunFolder, scorer_version: str | None = None) -> RunData:
    """The run's data for its boards, with only the counted verdicts retained."""
    run, _ = load_run_with_verdict_lines(folder, scorer_version)
    return run


def load_run_with_verdict_lines(folder: RunFolder, scorer_version: str | None = None) -> tuple[RunData, list[Verdict]]:
    """The run's data for its boards. With no scorer_version: the only verdict file, ScorerVersionRequired when there
    are several, and no verdicts when there are none. NoVerdictsFromScorer for a scorer_version with no verdict file:
    a mistyped one would otherwise read as a scorer that scored nothing."""
    scorer_version = folder.chosen_scorer_version(scorer_version)
    finals = final_responses(read_jsonl(folder.responses, Response))
    lines = read_jsonl(folder.verdicts(scorer_version), Verdict) if scorer_version else []
    verdicts = counted_verdicts(lines, finals, scorer_version) if scorer_version else {}
    run = RunData(read_manifest(folder), read_jsonl(folder.prompts, Prompt), finals, scorer_version, verdicts)
    return run, lines


def board_of(
    run: RunData,
    *,
    split: Split = "test",
    seed: int = 0,
    only: Collection[str] | None = None,
    configs: Collection[str] | None = None,
) -> Board:
    """The board over the run's prompts, or ``only`` these prompt ids of them; with ``configs`` (vendor config
    hashes), over only those configs, so they're tiered among themselves."""
    manifest, finals, verdicts, scorer_version = run.manifest, run.finals, run.verdicts, run.scorer_version
    if configs is not None:
        kept = {key: entry for key, entry in manifest.vendor_configs.items() if key in configs}
        manifest = manifest.model_copy(update={"vendor_configs": kept})
    prompts = select_prompts(run.prompts, ids=only)
    tools: dict[Vertical, list[VendorConfigResult]] = {}
    name_counts = Counter(entry.name for entry in manifest.vendor_configs.values())
    job_requests: dict[str, int] = {}
    for config_hash, entry in manifest.vendor_configs.items():
        key = config_hash if name_counts[entry.name] > 1 else entry.name
        job_requests[key] = sum(
            sent_as_job(entry.vendor, p)
            for p in select_prompts(prompts, vertical=entry.tool, split=split)
            if (attempt := finals.get((p.id, config_hash))) is not None and attempt.status in {"ok", "vendor_error"}
        )
        result = vendor_config_result(prompts, finals, verdicts=verdicts, vendor_config_hash=config_hash, split=split)
        unscored = scorer_version is None
        tools.setdefault(entry.tool, []).append(result.model_copy(update=dict(NO_QUALITY)) if unscored else result)
    if scorer_version is not None:
        scored = Scored(prompts, finals, verdicts)
        tools = {tool: _tiered(results, scored, seed=seed, split=split) for tool, results in tools.items()}
    board = Board(
        schema_version=4,
        scope="full_split" if only is None else "subset",
        run_hash=manifest.run_hash,
        scorer_version=scorer_version,
        split=split,
        n_prompts={tool: len(select_prompts(prompts, vertical=tool, split=split)) for tool in tools},
        job_requests=job_requests,
        tools={tool: _ranked(results) for tool, results in tools.items()},
        comparisons=[] if scorer_version is None else _comparable(manifest, prompts, finals, verdicts, seed, split),
        created_at=datetime.now(UTC),
        seed=seed,
    )
    if only is None:
        return board
    return SubsetBoard(**dict(board), prompt_ids=sorted({p.id for p in prompts}))


def build_board(folder: RunFolder, scorer_version: str | None = None, *, split: Split = "test", seed: int = 0) -> Board:
    """The board for a run (see ``load_run`` for how the scorer version is picked)."""
    return board_of(load_run(folder, scorer_version), split=split, seed=seed)


def write_board(folder: RunFolder, board: Board, *, label: str | None = None) -> None:
    """Write ``board.json``, or a label's ``board-<label>.json``, atomically (a temp file, then a rename)."""
    path = folder.board if label is None else folder.label_board(label)
    atomic_write(path, (board.model_dump_json(indent=2) + "\n").encode("utf-8"))
