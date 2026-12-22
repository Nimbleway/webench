"""Side by side: for each prompt where a vendor's low and high tier were both scored, a model of a family that wrote
neither answer sees both, with the judge's notes on each, and picks the better one. Its picks are then set against the
judge's absolute scores of the same pairs, each side with a sign test.

Asks go to ``<run>/checks/pairwise/asks/<model sha256>.jsonl``; a pair's A/B order is drawn from the seed, variant and
prompt, so it doesn't depend on which other pairs there are. Each ask records the sha256 of the prompt it sent, and a
pick counts only for that exact prompt: an answer or the judge's notes changed since is asked again. With
``both_orders`` each pair is also asked the other way round and only a pick both asks agree on counts: disagreement is
the comparer's position bias.
"""

import hashlib
import json
import random
import re
import statistics
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Literal

from webench import llm, rules
from webench.check.stats import sign_test_p
from webench.errors import ComparerWroteAnswer
from webench.models import AnswerWriterConfig, Prompt, Record, Response, Verdict, Vertical, asked
from webench.scoring.checks.common import NOISE_METRIC_NOTE, call_all, check_dir, noise_gap
from webench.scoring.checks.models import ModelClient, model_family
from webench.scoring.repeat import noise_difference
from webench.scoring.store import first_pass
from webench.spend import SpendMeter
from webench.stats import JudgeNoise
from webench.store import RunFolder, append_jsonl, read_jsonl, read_manifest

CHECK = "pairwise"
DEFAULT_MODEL = "openai/gpt-6.1-sol"
ANSWER_CHARS = 7000
MAX_TOKENS = 300
Order = Literal["low_first", "high_first"]
Winner = Literal["low", "high", "tie"]
AskKey = tuple[str, str, Order, str]
"""One ask: (prompt id, variant, order, the sha256 of the prompt sent)."""
LOW: Winner = "low"
HIGH: Winner = "high"
TIE: Winner = "tie"

PROMPT = """Two answers to the same question, asked as of the date in the question. Decide which better serves the
person who asked: correct and current as of that date first, then complete (every part of the question answered), then
specific and well sourced. Length and formatting don't count. Notes from an independent fact-check of each answer
against the live web are included; trust them on facts.

Question: {question}

=== Answer A ===
{a}
--- Fact-check notes on A ---
{na}

=== Answer B ===
{b}
--- Fact-check notes on B ---
{nb}

Reply with JSON only: {{"winner": "A|B|tie", "margin": 1, "why": "one sentence"}}
margin: 1 = slightly better, 2 = clearly better, 3 = one is wrong or misses a main part and the other isn't."""


class TierPair(Record):
    """One prompt's low and high answers from one vendor config (``variant``: its name without the tier), both
    scored by the run's first judge pass."""

    prompt: Prompt
    variant: str
    tool: Vertical
    vendor: str
    low: Response
    high: Response
    low_verdict: Verdict
    high_verdict: Verdict

    @property
    def prompt_id(self) -> str:
        return self.prompt.id

    @property
    def low_quality(self) -> float:
        return _quality(self.low_verdict)

    @property
    def high_quality(self) -> float:
        return _quality(self.high_verdict)


def _quality(verdict: Verdict) -> float:
    quality = rules.response_quality(verdict)
    if quality is None:
        raise ValueError(f"response {verdict.response_id} has no scored dimension")
    return quality


def find_pairs(folder: RunFolder, scorer_version: str) -> list[TierPair]:
    """Every (prompt, variant) whose low and high answers are both ok and both scored, by variant then prompt. Only
    a vendor's default tiers (``vendor.tool@low`` and ``@high``): a named variant of a tier (``@high.<variant>``) is
    another config, never one side of this pair."""
    manifest = read_manifest(folder)
    prompts = {prompt.id: prompt for prompt in read_jsonl(folder.prompts, Prompt)}
    finals = rules.final_responses(read_jsonl(folder.responses, Response))
    counted = rules.counted_verdicts(
        read_jsonl(first_pass(folder, scorer_version).verdict_file, Verdict), finals, scorer_version
    )
    sides: dict[tuple[str, str], dict[str, tuple[Response, Verdict]]] = defaultdict(dict)
    for response in finals.values():
        entry = manifest.vendor_configs.get(response.vendor_config_hash)
        verdict = counted.get(response.response_id)
        if entry is None or entry.tier not in (LOW, HIGH) or response.status != "ok" or verdict is None:
            continue
        if not entry.name.endswith(f"@{entry.tier}"):
            continue
        if rules.response_quality(verdict) is None or response.prompt_id not in prompts:
            continue
        sides[(entry.name.rsplit("@", 1)[0], response.prompt_id)][entry.tier] = (response, verdict)
    pairs = []
    for (variant, prompt_id), tiers in sorted(sides.items()):
        if LOW in tiers and HIGH in tiers:
            (low, low_verdict), (high, high_verdict) = tiers[LOW], tiers[HIGH]
            entry = manifest.vendor_configs[low.vendor_config_hash]
            pairs.append(
                TierPair(
                    prompt=prompts[prompt_id],
                    variant=variant,
                    tool=entry.tool,
                    vendor=entry.vendor,
                    low=low,
                    high=high,
                    low_verdict=low_verdict,
                    high_verdict=high_verdict,
                )
            )
    return pairs


def writer_families(response: Response, tool: Vertical, vendor: str, writer: AnswerWriterConfig) -> set[str]:
    """The families that wrote ``response``: the model of each of its steps that names one, the run's answer writer
    for a search answer (it writes every one), and the answering vendor itself."""
    families = {model_family(step.model) for step in response.steps if step.model}
    if tool == "search" or any(step.kind == "answer_writer" for step in response.steps):
        families.add(model_family(llm.model_name(writer)))
    if vendor:
        families.add(vendor.lower())
    return families


def check_comparer(model: str, pairs: Sequence[TierPair], writer: AnswerWriterConfig) -> None:
    """ComparerWroteAnswer when ``model``'s family wrote either answer of any pair."""
    family = model_family(model)
    sides = ((each, side) for each in pairs for side in (each.low, each.high))
    for pair, side in sides:
        if family in writer_families(side, pair.tool, pair.vendor, writer):
            raise ComparerWroteAnswer(
                f"{model} is a {family} model, and {family} wrote {side.response_id} ({pair.variant}, prompt "
                f"{pair.prompt.id}): pick a comparer of another family with --model"
            )


def ask_order(seed: int, pair: TierPair) -> Order:
    """Which answer is A: drawn from the seed, the variant and the prompt alone."""
    return "low_first" if random.Random(f"{seed}:{pair.variant}:{pair.prompt.id}").random() < 0.5 else "high_first"


def _notes(verdict: Verdict) -> str:
    return verdict.rationale or "(no notes)"


def _question(prompt: Prompt, a: Response, b: Response) -> str:
    """The question as the vendors were asked it (``asked_text``: with its reference date). Two tiers run on
    different days are asked a ``{today}`` question with different dates: then each answer's own question is given,
    so neither is read against the other's date."""
    asked_a, asked_b = (asked(prompt, side.asked_on()).asked_text() for side in (a, b))
    if asked_a == asked_b:
        return asked_a
    return f"(as answer A was asked it) {asked_a}\n\nQuestion: (as answer B was asked it) {asked_b}"


def ask_prompt(pair: TierPair, order: Order) -> str:
    """The comparer's prompt: the question as each answer was asked it, then A and B with the judge's notes."""
    a, b = (pair.low, pair.high) if order == "low_first" else (pair.high, pair.low)
    na, nb = (pair.low_verdict, pair.high_verdict) if order == "low_first" else (pair.high_verdict, pair.low_verdict)
    return PROMPT.format(
        question=_question(pair.prompt, a, b),
        a=(a.text or "")[:ANSWER_CHARS],
        na=_notes(na),
        b=(b.text or "")[:ANSWER_CHARS],
        nb=_notes(nb),
    )


def ask_key(pair: TierPair, order: Order) -> AskKey:
    return (pair.prompt.id, pair.variant, order, hashlib.sha256(ask_prompt(pair, order).encode()).hexdigest())


class Ask(Record):
    """One side-by-side ask and the comparer's pick, as the tier it chose (A/B mapped back)."""

    schema_version: Literal[1] = 1
    prompt_id: str
    variant: str
    order: Order
    prompt_sha256: str
    model: str
    winner: Winner | None = None
    margin: int | None = None
    why: str | None = None
    error: str | None = None
    cost_usd: float | None = None

    @property
    def key(self) -> AskKey:
        return (self.prompt_id, self.variant, self.order, self.prompt_sha256)


def parse_reply(text: str, order: Order) -> tuple[Winner, int | None, str | None]:
    """The comparer's JSON reply as (winner tier, margin, why). ValueError when it isn't one. A margin that isn't a
    margin of 1, 2 or 3 is dropped and a ``why`` that isn't text is kept as text: the pick is what counts."""
    found = re.search(r"\{.*\}", text, re.S)
    if found is None:
        raise ValueError(f"no JSON in the reply: {text[:200]!r}")
    reply = json.loads(found.group(0))
    pick = str(reply.get("winner", "")).strip()
    high_is = "A" if order == "high_first" else "B"
    if pick not in ("A", "B", "tie"):
        raise ValueError(f"winner must be A, B or tie, got {pick!r}")
    winner = TIE if pick == "tie" else HIGH if pick == high_is else LOW
    margin, why = reply.get("margin"), reply.get("why")
    usable = isinstance(margin, int | float) and not isinstance(margin, bool) and margin in (1, 2, 3)
    return winner, int(margin) if usable else None, None if why is None else str(why)


def asks_path(folder: RunFolder, model: str) -> Path:
    return check_dir(folder, CHECK) / "asks" / f"{hashlib.sha256(model.encode()).hexdigest()}.jsonl"


def model_asks(folder: RunFolder, model: str) -> list[Ask]:
    return [ask for ask in read_jsonl(asks_path(folder, model), Ask) if ask.model == model]


def picks(folder: RunFolder, model: str) -> dict[AskKey, Ask]:
    """The requested model's successful asks by key, with the latest pick taking precedence."""
    return {ask.key: ask for ask in model_asks(folder, model) if ask.winner is not None}


def _orders(seed: int, pair: TierPair, both_orders: bool) -> list[Order]:
    first = ask_order(seed, pair)
    return [first, "high_first" if first == "low_first" else "low_first"] if both_orders else [first]


def planned_asks(
    folder: RunFolder, pairs: Sequence[TierPair], model: str, seed: int, both_orders: bool
) -> list[tuple[TierPair, Order]]:
    """The asks still to make: every pair's order(s) with no pick yet."""
    done = picks(folder, model)
    return [
        (pair, order)
        for pair in pairs
        for order in _orders(seed, pair, both_orders)
        if ask_key(pair, order) not in done
    ]


def ask_all(
    folder: RunFolder,
    todo: Sequence[tuple[TierPair, Order]],
    client: ModelClient,
    model: str,
    *,
    workers: int,
    meter: SpendMeter,
    redact: Callable[[str], str] = str,
) -> str | None:
    """Make each ask, appending it to the asks file as it finishes; why it stopped early, else None. An ask's error
    is kept through ``redact``: a model client's error can quote the key it was called with."""
    path = asks_path(folder, model)
    path.parent.mkdir(parents=True, exist_ok=True)

    def one(job: tuple[TierPair, Order]) -> Ask:
        pair, order = job
        text = ask_prompt(pair, order)
        sent = hashlib.sha256(text.encode()).hexdigest()
        base = Ask(prompt_id=pair.prompt.id, variant=pair.variant, order=order, prompt_sha256=sent, model=model)
        try:
            reply = client.complete(model, text, max_tokens=MAX_TOKENS)
        except Exception as error:  # one ask's failure is its error record; the same command asks it again
            return base.model_copy(update={"error": redact(f"{type(error).__name__}: {error}")[:500]})
        try:
            winner, margin, why = parse_reply(reply.text, order)
        except ValueError as error:
            return base.model_copy(update={"error": redact(str(error))[:500], "cost_usd": reply.cost_usd})
        return base.model_copy(update={"winner": winner, "margin": margin, "why": why, "cost_usd": reply.cost_usd})

    return call_all(
        todo, one, cost=lambda ask: ask.cost_usd, done=lambda ask: append_jsonl(path, ask), workers=workers, meter=meter
    )


class SideBySide(Record):
    """The comparer's picks for one variant: ``pairs`` with a pick (both orders asked, with ``both_orders``), how
    many of those both orders agreed on, and the agreed picks' tally and sign test. ``agreement`` is the share of
    picks of a side that the judge's absolute scores also give that side (pairs both call a tie or the comparer
    calls one aside)."""

    pairs: int
    order_consistent: float | None
    high_wins: int
    low_wins: int
    ties: int
    high_win_share: float | None
    sign_test_p: float
    agreement: float | None
    agreement_pairs: int


class Absolute(Record):
    """The judge's own scores of every pair of a variant: the mean high - low gain in points (0-100), and the sign
    test of high against low."""

    pairs: int
    gain_pts: float
    high_wins: int
    low_wins: int
    sign_test_p: float


class BeyondNoise(Record):
    """Absolute wins counted only past ``threshold`` (``common.noise_gap``), the judge's own noise."""

    threshold: float
    high_wins: int
    low_wins: int
    sign_test_p: float


class PairwiseReport(Record):
    check: Literal["pairwise"] = "pairwise"
    model: str
    seed: int
    both_orders: bool
    variants: dict[str, SideBySide]
    absolute: dict[str, dict[str, Absolute]]  # metric (quality, factual_accuracy) → variant → tally
    absolute_beyond_noise: dict[str, BeyondNoise]
    judge_noise: dict[Vertical, JudgeNoise]


def _picked(pair: TierPair, done: Mapping[AskKey, Ask], seed: int, both_orders: bool) -> tuple[Winner | None, bool]:
    """The pair's pick (None when inconsistent) and whether every order it needs was asked."""
    keys = [ask_key(pair, order) for order in _orders(seed, pair, both_orders)]
    winners = [done[key].winner for key in keys if key in done]
    if len(winners) < (2 if both_orders else 1):
        return None, False
    return (winners[0] if len(set(winners)) == 1 else None), True


def _side_by_side(pairs: Sequence[TierPair], done: Mapping[AskKey, Ask], seed: int, both: bool) -> SideBySide:
    asked_pairs: list[tuple[TierPair, Winner | None]] = []
    for pair in pairs:
        pick, complete = _picked(pair, done, seed, both)
        if complete:
            asked_pairs.append((pair, pick))
    agreed = [pick for _, pick in asked_pairs if pick is not None]
    high, low = agreed.count(HIGH), agreed.count(LOW)
    judged = [
        (pick, pair.high_quality - pair.low_quality)
        for pair, pick in asked_pairs
        if pick in (HIGH, LOW) and pair.high_quality != pair.low_quality
    ]
    agree = sum((pick == HIGH) == (gap > 0) for pick, gap in judged)
    return SideBySide(
        pairs=len(asked_pairs),
        order_consistent=round(len(agreed) / len(asked_pairs), 4) if both and asked_pairs else None,
        high_wins=high,
        low_wins=low,
        ties=agreed.count(TIE),
        high_win_share=round(high / (high + low), 4) if high + low else None,
        sign_test_p=sign_test_p(high, low),
        agreement=agree / len(judged) if judged else None,
        agreement_pairs=len(judged),
    )


def _factual(verdict: Verdict) -> float | None:
    value = verdict.dims.get("factual_accuracy")
    return None if value is None else value / 10


def _absolute(gaps: Sequence[float]) -> Absolute:
    high, low = sum(gap > 0 for gap in gaps), sum(gap < 0 for gap in gaps)
    return Absolute(
        pairs=len(gaps),
        gain_pts=round(statistics.fmean(gaps) * 100, 1),
        high_wins=high,
        low_wins=low,
        sign_test_p=sign_test_p(high, low),
    )


def pairwise_report(
    pairs: Sequence[TierPair],
    asks: Sequence[Ask],
    noise: Mapping[Vertical, JudgeNoise],
    *,
    model: str = DEFAULT_MODEL,
    seed: int = 0,
    both_orders: bool = False,
) -> PairwiseReport:
    done = {ask.key: ask for ask in asks if ask.model == model and ask.winner is not None}
    by_variant: dict[str, list[TierPair]] = defaultdict(list)
    for pair in pairs:
        by_variant[pair.variant].append(pair)
    absolute: dict[str, dict[str, Absolute]] = {"quality": {}, "factual_accuracy": {}}
    beyond: dict[str, BeyondNoise] = {}
    for variant, group in sorted(by_variant.items()):
        gaps = [pair.high_quality - pair.low_quality for pair in group]
        absolute["quality"][variant] = _absolute(gaps)
        facts = [
            high - low
            for pair in group
            if (high := _factual(pair.high_verdict)) is not None and (low := _factual(pair.low_verdict)) is not None
        ]
        if facts:
            absolute["factual_accuracy"][variant] = _absolute(facts)
        if (threshold := noise_gap(noise.get(group[0].tool))) is not None:
            calibrated = [
                gap
                for pair in group
                if (gap := noise_difference(pair.high_verdict, pair.low_verdict, pair.tool)) is not None
            ]
            if not calibrated:
                continue
            high = sum(gap > threshold for gap in calibrated)
            low = sum(gap < -threshold for gap in calibrated)
            beyond[variant] = BeyondNoise(
                threshold=threshold, high_wins=high, low_wins=low, sign_test_p=sign_test_p(high, low)
            )
    return PairwiseReport(
        model=model,
        seed=seed,
        both_orders=both_orders,
        variants={
            variant: _side_by_side(group, done, seed, both_orders) for variant, group in sorted(by_variant.items())
        },
        absolute=absolute,
        absolute_beyond_noise=beyond,
        judge_noise=dict(noise),
    )


def _p(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def render(report: PairwiseReport, scorer_version: str) -> str:
    rows = []
    for variant, side in report.variants.items():
        absolute = report.absolute["quality"][variant]
        beyond = report.absolute_beyond_noise.get(variant)
        rows.append(
            f"| {variant} | {side.pairs} | {side.high_wins}-{side.low_wins}-{side.ties} | {side.sign_test_p:.4f} | "
            f"{absolute.high_wins}-{absolute.low_wins} | {absolute.sign_test_p:.4f} | {absolute.gain_pts:+.1f} | "
            f"{'-' if beyond is None else f'{beyond.high_wins}-{beyond.low_wins}'} | {_p(side.agreement)} |"
        )
    orders = "both A/B orders, a pick counted only when both agree" if report.both_orders else "one A/B order per pair"
    return "\n".join(
        [
            "# Judge check: pairwise",
            "",
            f"{report.model} compared each prompt's low and high answer side by side ({orders}, seed {report.seed}); "
            f"the judge ({scorer_version}) scored each alone. Wins are high-low(-tie); p is the two-sided sign test.",
            "",
            "| Variant | Pairs | Side-by-side | p | Judge | p | Judge gain (pts) | Judge past noise | Agreement |",
            "|---|---|---|---|---|---|---|---|---|",
            *rows,
            "",
            "Judge past noise counts a judge win only when the gap is over 1.96 x sqrt 2 x the per-answer SD of a "
            "repeat pass (`judge --repeat-sample`); `-` when the run has none.",
            NOISE_METRIC_NOTE,
            "",
        ]
    )
