"""Planted errors: known errors are planted in good answers, and the judge must score the copies lower. A seeded
sample of answers the first pass scored at least ``GOOD`` gets one copy per rule that applies to it:

- ``number``: one number (outside years, links and numeric citations) scaled by a factor drawn from the seed.
- ``date``: one year moved by one to three years.
- ``name``: one occurrence of a name (two or more capitalised words) replaced by another name from the same answer.
- ``no_sources``: every link removed, from the text and the citations.
- ``half``: the second half cut, at a paragraph break when there is one.
- ``control``: nothing changed. The sample is drawn from answers the first pass scored well, so a second judging of
  the very same text scores lower on average (the first score was partly luck); the control's drop is that baseline,
  and a planted kind's drop counts for what it has beyond it.

Each rule is deterministic for a seed and an answer. The copies are a run folder of their own under
``<run>/checks/planted-errors/`` (prompt ids ``<id>~<kind>``, the original's vendor config), judged there, so no board
reads them and each copy's evidence is gathered for its own text.
"""

import json
import random
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Literal

from webench import rules
from webench.hashing import canonical_json, sha256_hex
from webench.models import Prompt, Record, Response, Verdict, Vertical
from webench.scoring.checks.common import NOISE_METRIC_NOTE, check_dir, noise_gap
from webench.scoring.repeat import Keep, noise_difference
from webench.stats import JudgeNoise
from webench.store import RunFolder, read_jsonl

CHECK = "planted-errors"
Kind = Literal["number", "date", "name", "no_sources", "half", "control"]
KINDS: tuple[Kind, ...] = ("number", "date", "name", "no_sources", "half", "control")
CONTROL: Kind = "control"
DEFAULT_KINDS: tuple[Kind, ...] = ("number", "date", "name")
DEFAULT_SIZE = 30
GOOD = 0.8
SEPARATOR = "~"
TARGET_DIM: Mapping[Kind, str] = {
    "number": "factual_accuracy",
    "date": "factual_accuracy",
    "name": "factual_accuracy",
    "no_sources": "sources_cited",
    "half": "coverage",
    "control": "factual_accuracy",
}

_URL = re.compile(r"https?://\S+")
_CITATION = re.compile(r"\[\s*\d+(?:\s*[,;–—-]\s*\d+)*\s*\]")
_LIST_MARKER = re.compile(r"^[ \t]*(?:(?:>|[-+*](?=[ \t]))[ \t]*)*(?:[0-9]{1,9}[.)](?:[ \t]+|(?=\r?$)))+", re.M)
_JSON_ARRAY_OR_STRING = re.compile(r'"(?:[^"\\]|\\.)*"|\[\s*\d+(?:\s*,\s*\d+)*\s*\]')
_INTEGER = re.compile(r"\d+")
_NUMBER = re.compile(r"(?<![\w.,\-/:])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?![\w\-/:]|[.,]\d)")
_YEAR = re.compile(r"(?<![\w.,])(?:19|20)\d{2}(?!\d)")
_NAME = re.compile(r"\b[A-Z][a-z]+(?: [A-Z][a-z]+)+\b")
_FACTORS = (0.5, 0.7, 1.3, 1.5, 2.0, 3.0)
_YEAR_SHIFTS = (-3, -2, -1, 1, 2, 3)


class Planted(Record):
    text: str
    citations: list[str]
    detail: str


def _list_markers(text: str) -> list[tuple[int, int]]:
    spans = []
    previous = ""
    offset = 0
    for line in text.split("\n"):
        marker = _LIST_MARKER.match(line)
        # A non-1 ordinal at the left margin may be a fact wrapped onto a new line of prose.
        if marker and (
            not previous
            or previous.endswith(":")
            or previous.startswith("#")
            or _LIST_MARKER.match(previous)
            or not line[0].isdigit()
            or re.match(r"1[.)]", line)
        ):
            spans.append((offset, offset + marker.end()))
        previous = line.strip()
        offset += len(line) + 1
    return spans


def _json_array_numbers(text: str) -> list[re.Match[str]]:
    """Integer arrays in a JSON answer are values. Quoted strings may still contain citations."""
    if not text.lstrip().startswith(("{", "[")) or not _CITATION.search(text):
        return []
    try:
        json.loads(text)
    except ValueError:
        return []
    return [
        value
        for token in _JSON_ARRAY_OR_STRING.finditer(text)
        if token.group().startswith("[")
        for value in _INTEGER.finditer(text, token.start(), token.end())
    ]


def _outside_links(
    text: str, pattern: re.Pattern[str], excluded: Sequence[tuple[int, int]] = ()
) -> list[re.Match[str]]:
    links = [*excluded, *(match.span() for match in _URL.finditer(text))]
    return [m for m in pattern.finditer(text) if not any(start < m.end() and m.start() < end for start, end in links)]


def _is_year(raw: str) -> bool:
    return bool(re.fullmatch(r"(?:19|20)\d{2}", raw))


def _scaled(raw: str, rng: random.Random) -> str:
    whole, _, fraction = raw.replace(",", "").partition(".")
    factor = rng.choice(_FACTORS)
    with localcontext() as context:
        context.prec = len(whole) + len(fraction) + 10
        context.rounding = ROUND_HALF_EVEN
        exact = Decimal(f"{whole}.{fraction or 0}")
        scaled = exact * Decimal(str(factor))
        if not fraction:
            scaled = scaled.to_integral_value()
            if scaled == exact:
                scaled += 1
        return f"{scaled:,.{len(fraction)}f}" if "," in raw else f"{scaled:.{len(fraction)}f}"


def _swap(text: str, match: re.Match[str], new: str, citations: list[str], detail: str) -> Planted:
    return Planted(text=text[: match.start()] + new + text[match.end() :], citations=citations, detail=detail)


def _numeric_change(text: str, cites: list[str], kind: Kind, rng: random.Random) -> Planted | None:
    excluded = _list_markers(text)
    if kind == "date":
        candidates = _outside_links(text, _YEAR, excluded)
    else:
        excluded.extend(m.span() for m in _CITATION.finditer(text))
        candidates = _outside_links(text, _NUMBER, excluded)
        candidates.extend(_json_array_numbers(text))
        candidates.sort(key=lambda m: m.start())
        candidates = [m for m in candidates if not _is_year(m.group())]
    if not candidates:
        return None
    match = rng.choice(candidates)
    raw = match.group()
    new = str(int(raw) + rng.choice(_YEAR_SHIFTS)) if kind == "date" else _scaled(raw, rng)
    return _swap(text, match, new, cites, f"{raw} -> {new}")


def plant(text: str, citations: Sequence[str], kind: Kind, *, seed: int, key: str) -> Planted | None:
    """``text`` with one ``kind`` error planted, drawn from ``seed`` and ``key`` (the answer's id); None when the rule
    finds nothing to change, or would leave no text (a blank answer is not an answer the judge can score). The
    control is the text as it is."""
    rng = random.Random(f"{seed}:{key}:{kind}")
    cites = list(citations)
    if kind == CONTROL:
        return Planted(text=text, citations=cites, detail="unchanged") if text.strip() else None
    planted: Planted | None = None
    if kind in ("number", "date"):
        planted = _numeric_change(text, cites, kind, rng)
    elif kind == "name":
        names = _outside_links(text, _NAME)
        distinct = sorted({m.group(0) for m in names})
        if len(distinct) >= 2:
            match = rng.choice(names)
            new = rng.choice([name for name in distinct if name != match.group(0)])
            planted = _swap(text, match, new, cites, f"{match.group(0)} -> {new}")
    elif kind == "no_sources":
        if _URL.search(text) or cites:
            planted = Planted(text=_URL.sub("", text), citations=[], detail="links removed")
    else:
        paragraphs = text.split("\n\n")
        half = (
            "\n\n".join(paragraphs[: max(1, len(paragraphs) // 2)]) if len(paragraphs) > 1 else text[: len(text) // 2]
        )
        planted = Planted(text=half, citations=cites, detail="second half cut")
    if planted is None or not planted.text.strip() or (planted.text, planted.citations) == (text, cites):
        return None
    return planted


class PlantedCopy(Record):
    """One copy as written to the check's folder: the original it was made from and what was changed."""

    response_id: str
    original_id: str
    kind: Kind
    detail: str


def _copy_id(original: Response, prompt: Prompt, kind: Kind, planted: Planted) -> str:
    identity = canonical_json(
        {
            "text": planted.text,
            "citations": planted.citations,
            "prompt_id": original.prompt_id,
            "question": prompt.text,
            "output_schema": prompt.output_schema,
            "vendor_config_hash": original.vendor_config_hash,
            "asked_on": original.asked_on().isoformat(),
        }
    )
    return f"{original.response_id}{SEPARATOR}{kind}{SEPARATOR}{sha256_hex(identity)[:16]}"


class Copies(Record):
    """The copies of a sample: their prompts, responses and index, and per kind how many originals it didn't apply
    to."""

    prompts: list[Prompt]
    responses: list[Response]
    index: list[PlantedCopy]
    skipped: dict[str, int]


def copies(prompts: Mapping[str, Prompt], originals: Sequence[Response], kinds: Sequence[Kind], seed: int) -> Copies:
    """Every original's copy per kind that applies. A kind named twice is planted once: a copy's id is its
    original's and its kind."""
    kinds = list(dict.fromkeys(kinds))
    out_prompts: dict[str, Prompt] = {}
    out_responses: list[Response] = []
    index: list[PlantedCopy] = []
    skipped: dict[str, int] = {kind: 0 for kind in kinds}
    for original in originals:
        for kind in kinds:
            planted = plant(original.text or "", original.citations, kind, seed=seed, key=original.response_id)
            if planted is None:
                skipped[kind] += 1
                continue
            prompt_id = f"{original.prompt_id}{SEPARATOR}{kind}"
            out_prompts[prompt_id] = prompts[original.prompt_id].model_copy(update={"id": prompt_id})
            response_id = _copy_id(original, prompts[original.prompt_id], kind, planted)
            out_responses.append(
                original.model_copy(
                    update={
                        "response_id": response_id,
                        "prompt_id": prompt_id,
                        "text": planted.text,
                        "citations": planted.citations,
                    }
                )
            )
            index.append(
                PlantedCopy(response_id=response_id, original_id=original.response_id, kind=kind, detail=planted.detail)
            )
    return Copies(prompts=list(out_prompts.values()), responses=out_responses, index=index, skipped=skipped)


def good_answers(vendor_of: Callable[[str], str]) -> Keep:
    """The answers a sample may take: scored ``GOOD`` or more, by a vendor."""
    return lambda response, quality: quality >= GOOD and bool(vendor_of(response.vendor_config_hash))


def copies_of(folder: RunFolder, response_ids: Sequence[str], kinds: Sequence[Kind], seed: int) -> Copies:
    """``copies`` of those of ``response_ids`` that are final answers of ``folder`` with a saved prompt."""
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    by_id = {response.response_id: response for response in finals.values()}
    prompts = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
    originals = [by_id[i] for i in response_ids if i in by_id and by_id[i].prompt_id in prompts]
    return copies(prompts, originals, kinds, seed)


def planted_folder(folder: RunFolder) -> RunFolder:
    return RunFolder(check_dir(folder, CHECK))


class PlantedScore(Record):
    """One copy's score next to its original's, with their target dimension's (0-1) when both have it."""

    original_id: str
    kind: Kind
    tool: Vertical
    original: float
    planted: float
    noise_drop: float | None = None
    original_dim: float | None = None
    planted_dim: float | None = None


def _tenth(value: float | None) -> float | None:
    return None if value is None else value / 10


def _score(copy: PlantedCopy, original: Verdict, made: Verdict, tool: Vertical) -> PlantedScore | None:
    original_quality, planted_quality = rules.response_quality(original), rules.response_quality(made)
    if original_quality is None or planted_quality is None:
        return None
    dim = TARGET_DIM[copy.kind]
    return PlantedScore(
        original_id=copy.original_id,
        kind=copy.kind,
        tool=tool,
        noise_drop=noise_difference(original, made, tool),
        original=original_quality,
        planted=planted_quality,
        original_dim=_tenth(original.dims.get(dim)),
        planted_dim=_tenth(made.dims.get(dim)),
    )


def planted_scores(
    made: Copies, first: Mapping[str, Verdict], planted: Mapping[str, Verdict], tool_of: Mapping[str, Vertical]
) -> list[PlantedScore]:
    """Each judged copy's score next to its original's first-pass score; a copy either side lacks is left out.
    ``tool_of`` maps a vendor config hash to its tool."""
    tools = {response.response_id: tool_of[response.vendor_config_hash] for response in made.responses}
    scored = (
        _score(copy, first[copy.original_id], planted[copy.response_id], tools[copy.response_id])
        for copy in made.index
        if copy.response_id in planted and copy.original_id in first
    )
    return [score for score in scored if score is not None]


class KindResult(Record):
    """Per kind: the mean drop (original - copy, quality 0-1), the share of copies scored lower, the share lower by
    more than the judge's noise (``common.noise_gap``; None without a repeat pass) and the target dimension's mean
    drop. ``drop_beyond_control`` is the mean extra drop across originals with both scores (None without a match)."""

    n: int
    mean_drop: float
    drop_beyond_control: float | None = None
    share_detected: float
    share_beyond_noise: float | None
    target_dim: str
    target_dim_drop: float | None


class PlantedReport(Record):
    check: Literal["planted-errors"] = "planted-errors"
    seed: int
    by_kind: dict[str, KindResult]
    skipped: dict[str, int]  # per kind, the sampled answers it had nothing to change in
    judge_noise: dict[Vertical, JudgeNoise]


def planted_report(
    rows: Sequence[PlantedScore],
    noise: Mapping[Vertical, JudgeNoise],
    *,
    seed: int = 0,
    skipped: Mapping[str, int] | None = None,
) -> PlantedReport:
    by_kind: dict[Kind, list[PlantedScore]] = defaultdict(list)
    for row in rows:
        by_kind[row.kind].append(row)
    controls = {row.original_id: row.planted for row in by_kind.get(CONTROL, [])}
    results: dict[str, KindResult] = {}
    for kind in [k for k in KINDS if k in by_kind]:
        group = by_kind[kind]
        drops = [row.original - row.planted for row in group]
        gaps = [
            (row.noise_drop, gap)
            for row in group
            if row.noise_drop is not None and (gap := noise_gap(noise.get(row.tool))) is not None
        ]
        dims = [
            row.original_dim - row.planted_dim
            for row in group
            if row.original_dim is not None and row.planted_dim is not None
        ]
        paired_drops = [
            controls[r.original_id] - r.planted for r in group if r.original_id in controls and kind != CONTROL
        ]
        results[kind] = KindResult(
            drop_beyond_control=statistics.fmean(paired_drops) if paired_drops else None,
            n=len(group),
            mean_drop=statistics.fmean(drops),
            share_detected=sum(drop > 0 for drop in drops) / len(drops),
            share_beyond_noise=sum(drop > gap for drop, gap in gaps) / len(gaps) if gaps else None,
            target_dim=TARGET_DIM[kind],
            target_dim_drop=statistics.fmean(dims) if dims else None,
        )
    return PlantedReport(seed=seed, by_kind=results, skipped=dict(skipped or {}), judge_noise=dict(noise))


def render(report: PlantedReport, scorer_version: str) -> str:
    def share(value: float | None) -> str:
        return "-" if value is None else f"{value:.0%}"

    def points(value: float | None) -> str:
        return "-" if value is None else f"{value * 100:+.1f}"

    rows = [
        f"| {kind} | {r.n} | {points(r.mean_drop)} | {points(r.drop_beyond_control)} | {share(r.share_detected)} | "
        f"{share(r.share_beyond_noise)} | {r.target_dim} {points(r.target_dim_drop)} |"
        for kind, r in report.by_kind.items()
    ]
    return "\n".join(
        [
            "# Judge check: planted errors",
            "",
            f"Known errors planted in good answers (seed {report.seed}), judged by {scorer_version} apart from the "
            "run. Each copy must score lower than its original. Drops are in points (quality x 100).",
            "",
            "| Error | Copies | Mean drop (pts) | Beyond control (pts) | Scored lower | Lower past noise | "
            "Target dimension drop (pts) |",
            "|---|---|---|---|---|---|---|",
            *rows,
            "",
            "The answers were picked for a good first score, so an unchanged copy judged again also scores lower on "
            "average. With `--kinds ... control`, the adjusted drop compares each changed copy with its own "
            "rescored unchanged copy. A dash means there were no matched controls.",
            "",
            "Past noise: lower by more than 1.96 x sqrt 2 x the per-answer SD of a repeat pass (`judge "
            "--repeat-sample`); `-` without one.",
            NOISE_METRIC_NOTE,
            "",
        ]
    )
