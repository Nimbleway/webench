"""The repeat judge pass: a seeded sample of already-scored answers judged again, independently, apart from the first
pass, to measure how much one answer's score moves between judge runs (``stats.judge_noise``).

The sample is drawn once, spread over the vendor configs, and written to ``repeat/sample-<scorer version>.json``
before the first repeat verdict; every later call judges only the sampled answers the repeat pass hasn't scored.
"""

import itertools
import random
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Literal

from pydantic import Field

from webench import rules
from webench.errors import NothingToCheck, RepeatSampleChanged
from webench.models import Record, Response, Verdict, Vertical
from webench.ports import Clock
from webench.scoring.protocol import Scorer
from webench.scoring.run import DEFAULT_WORKERS, ScoreSummary, score_run
from webench.scoring.store import first_pass, repeat_pass, repeat_sample_path
from webench.spend import SpendMeter
from webench.stats import JudgeNoise, judge_noise
from webench.store import RunFolder, atomic_write, read_json_record, read_jsonl, read_manifest


class Repeat(Record):
    """How many scored answers to judge again, and the seed that picks them."""

    size: int = Field(gt=0)
    seed: int = 0


class RepeatSample(Record):
    """The answers a repeat pass judges, fixed before its first verdict."""

    schema_version: Literal[1] = 1
    scorer_version: str
    size: int
    seed: int
    response_ids: list[str]
    created_at: datetime


def _first_scores(
    folder: RunFolder, scorer_version: str, quality_of: Callable[[Verdict], float | None] = rules.response_quality
) -> tuple[dict[str, Response], dict[str, float]]:
    """The final responses by id, and the quality of each one the first pass counted and scored."""
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    verdicts = read_jsonl(first_pass(folder, scorer_version).verdict_file, Verdict)
    counted = rules.counted_verdicts(verdicts, finals, scorer_version)
    by_id = {response.response_id: response for response in finals.values()}
    scores = {
        response_id: quality
        for response_id, verdict in counted.items()
        if by_id[response_id].status == "ok" and (quality := quality_of(verdict)) is not None
    }
    return by_id, scores


Keep = Callable[[Response, float], bool]
"""Which scored answers (with their first-pass quality) a sample may take; every one when unset."""


def pick_sample(folder: RunFolder, scorer_version: str, repeat: Repeat, keep: Keep | None = None) -> list[str]:
    """Up to ``repeat.size`` response ids among the first pass's scored ok answers (those ``keep`` takes), in turn
    from each vendor config (sorted by hash) after a seeded shuffle of each, so every config gets its share. Never an
    unscored, failed or error-verdict answer."""
    by_id, scores = _first_scores(folder, scorer_version)
    by_config: dict[str, list[str]] = defaultdict(list)
    for response_id in sorted(scores):
        if keep is None or keep(by_id[response_id], scores[response_id]):
            by_config[by_id[response_id].vendor_config_hash].append(response_id)
    rng = random.Random(repeat.seed)
    queues = [rng.sample(ids, len(ids)) for _, ids in sorted(by_config.items())]
    turns = itertools.zip_longest(*(reversed(queue) for queue in queues))
    return [response_id for turn in turns for response_id in turn if response_id is not None][: repeat.size]


def planned_sample(
    folder: RunFolder, scorer_version: str, repeat: Repeat, *, path: Path | None = None, keep: Keep | None = None
) -> list[str]:
    """The sample fixed at ``path`` (the repeat pass's when unset) when there is one (RepeatSampleChanged when
    ``repeat`` differs from it), else the one ``pick_sample`` would draw now. Writes nothing."""
    path = path or repeat_sample_path(folder, scorer_version)
    if (fixed := read_json_record(path, RepeatSample)) is None:
        return pick_sample(folder, scorer_version, repeat, keep)
    if (fixed.size, fixed.seed) != (repeat.size, repeat.seed):
        raise RepeatSampleChanged(
            f"{path} was drawn with size {fixed.size} and seed {fixed.seed}: pass that size and seed to resume it, "
            f"or move that folder ({path.parent}) aside to draw another"
        )
    if keep is not None:
        by_id, scores = _first_scores(folder, scorer_version)
        eligible = [i for i in fixed.response_ids if i in scores and keep(by_id[i], scores[i])]
        if not eligible:
            raise NothingToCheck(
                f"No eligible first-pass scored answer remains in {path}. "
                "Restore its verdicts or move that sample file aside to draw another."
            )
        return eligible
    return fixed.response_ids


def fix_sample(
    folder: RunFolder,
    scorer_version: str,
    repeat: Repeat,
    clock: Clock,
    *,
    path: Path | None = None,
    keep: Keep | None = None,
) -> list[str]:
    """``planned_sample``, written to the sample file when it wasn't there yet. An empty sample is never written:
    with nothing scored yet there is nothing to fix, and the same command draws a real one once there is."""
    path = path or repeat_sample_path(folder, scorer_version)
    ids = planned_sample(folder, scorer_version, repeat, path=path, keep=keep)
    if ids and not path.exists():
        sample = RepeatSample(
            scorer_version=scorer_version, size=repeat.size, seed=repeat.seed, response_ids=ids, created_at=clock.now()
        )
        atomic_write(path, (sample.model_dump_json(indent=2) + "\n").encode("utf-8"))
    return ids


def fixed_sample(folder: RunFolder, scorer_version: str) -> list[str]:
    """The sample a repeat pass fixed; empty when none was, so nothing was ever sampled."""
    fixed = read_json_record(repeat_sample_path(folder, scorer_version), RepeatSample)
    return [] if fixed is None else fixed.response_ids


def score_repeat(
    folder: RunFolder,
    scorer: Scorer,
    repeat: Repeat,
    *,
    vendor_of: Callable[[str], str],
    clock: Clock,
    workers: int = DEFAULT_WORKERS,
    max_usd: float | None = None,
) -> ScoreSummary:
    """Fix the sample, then judge each sampled answer the repeat pass hasn't scored, gathering its evidence again.
    Raises as ``score_run``; a ``max_usd`` it refuses (ValueError) is refused before the sample is fixed."""
    SpendMeter(max_usd)
    ids: Collection[str] = fix_sample(folder, scorer.scorer_version, repeat, clock)
    judge_pass = repeat_pass(folder, scorer.scorer_version)
    judge_pass.verdict_file.parent.mkdir(parents=True, exist_ok=True)
    return score_run(
        folder,
        scorer,
        vendor_of=vendor_of,
        workers=workers,
        judge_pass=judge_pass,
        response_ids=frozenset(ids),
        max_usd=max_usd,
    )


# Dimensions from provider_eval/analyze.py used by validation.judge_noise_sd.
NoiseTool = Literal["extract", "search", "research"]
_EXTRACT_DIMS = ("factual_accuracy", "coverage", "hallucination")
_SEARCH_DIMS = (*_EXTRACT_DIMS, "sources_cited")
NOISE_DIMS: Mapping[NoiseTool, tuple[str, ...]] = MappingProxyType(
    {"extract": _EXTRACT_DIMS, "search": _SEARCH_DIMS, "research": (*_SEARCH_DIMS, "result_quality")}
)


def noise_quality(verdict: Verdict, tool: Vertical) -> float | None:
    """The repeat-pass metric for this tool, (mean of its scored dimensions − 1) / 9."""
    names = NOISE_DIMS[tool]
    scores = [score for name, score in rules.scored_dimensions(verdict).items() if name in names]
    return (sum(scores) / len(scores) - 1) / 9 if scores else None


def noise_difference(left: Verdict, right: Verdict, tool: Vertical) -> float | None:
    a, b = noise_quality(left, tool), noise_quality(right, tool)
    return a - b if a is not None and b is not None else None


def judge_noise_by_tool(
    folder: RunFolder, scorer_version: str, *, prompt_ids: Collection[str] | None = None
) -> dict[Vertical, JudgeNoise]:
    """Per tool, noise over answers both passes scored, optionally restricted to prompt IDs."""
    repeat_file = repeat_pass(folder, scorer_version).verdict_file
    if not repeat_file.exists():
        return {}
    tools = {config_hash: entry.tool for config_hash, entry in read_manifest(folder).vendor_configs.items()}

    by_id, first = _first_scores(folder, scorer_version, lambda v: noise_quality(v, tools[v.vendor_config_hash]))
    finals = {(response.prompt_id, response.vendor_config_hash): response for response in by_id.values()}
    counted = rules.counted_verdicts(read_jsonl(repeat_file, Verdict), finals, scorer_version)
    second = {
        response_id: quality
        for response_id, verdict in counted.items()
        if response_id in first
        and (prompt_ids is None or by_id[response_id].prompt_id in prompt_ids)
        and (quality := noise_quality(verdict, tools[verdict.vendor_config_hash])) is not None
    }
    by_tool: dict[Vertical, list[str]] = defaultdict(list)
    for response_id in second:
        by_tool[tools[by_id[response_id].vendor_config_hash]].append(response_id)
    return {
        tool: judge_noise({i: first[i] for i in ids}, {i: second[i] for i in ids})
        for tool, ids in sorted(by_tool.items())
    }
