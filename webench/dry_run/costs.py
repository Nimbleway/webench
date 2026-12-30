"""What a dry run estimates from: past run folders' costs, and else list and token prices.

The production ``CostHistory`` and ``PriceTable``. Neither makes a call: past costs are read from ``responses.jsonl``
files, WebRouter's prices from its shipped table, and litellm's from its own model map.
"""

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean

from pydantic import ValidationError

from webench.answer_writer import wire_model
from webench.config import STATICS, VendorConfig
from webench.errors import WebenchError
from webench.llm import TokenPrice, offline_token_price
from webench.models import AnswerWriterConfig, Response, ResultsAs, RunManifest, Step
from webench.rules import final_responses
from webench.store import RunFolder, read_jsonl
from webench.store.files import read_json_record
from webench.vendors.prices import PriceRowOf, price_for

CHARS_PER_TOKEN = 4  # a rough English average, for an estimate only


def _readable_responses(folder: Path) -> list[Response]:
    """A run folder's responses; none when its file can't be read (another schema, a corrupt line)."""
    try:
        return read_jsonl(RunFolder(folder).responses, Response)
    except (WebenchError, ValidationError, OSError):
        return []


def _results_as(folder: Path) -> ResultsAs:
    """How the folder's answer writer read results; ``page_starts``, the only way there once was, when it has no
    ``run.json`` that reads."""
    try:
        manifest = read_json_record(RunFolder(folder).manifest, RunManifest)
    except (WebenchError, ValidationError, OSError):
        manifest = None
    return manifest.answer_writer.results_as if manifest else "page_starts"


def _ok_steps(folder: Path) -> list[tuple[str, Step]]:
    """Every step of every final ok response in ``folder``, with its vendor config hash. Final only: a reconciled cost
    is a later line for the same response, and counts once."""
    final = final_responses(_readable_responses(folder)).values()
    return [
        (response.vendor_config_hash, step) for response in final if response.status == "ok" for step in response.steps
    ]


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


@dataclass(frozen=True)
class RunsCostHistory:
    """The ok responses of every folder in ``folders``: the mean cost and latency of each vendor config's vendor
    steps, and the mean cost of ``answer_writer_model``'s steps in the folders whose writer read results the same way
    (another model's cost says nothing about this one, nor does another length of results).
    A step with no cost is left out of the cost mean, never counted as 0."""

    costs: dict[str, list[float]] = field(default_factory=dict)
    latencies: dict[str, list[float]] = field(default_factory=dict)
    answer_writer_costs: list[float] = field(default_factory=list)

    @classmethod
    def read(
        cls, folders: Iterable[Path], answer_writer_model: str, results_as: ResultsAs = "page_starts"
    ) -> "RunsCostHistory":
        steps = {folder: _ok_steps(folder) for folder in dict.fromkeys(folders)}
        vendor_steps = [pair for found in steps.values() for pair in found if pair[1].kind == "vendor"]
        costs: defaultdict[str, list[float]] = defaultdict(list)
        latencies: defaultdict[str, list[float]] = defaultdict(list)
        for config_hash, step in vendor_steps:
            latencies[config_hash].append(step.latency_s)
            costs[config_hash] += [] if step.cost_usd is None else [step.cost_usd]
        answer_writer_costs = [
            step.cost_usd
            for folder, found in steps.items()
            if _results_as(folder) == results_as
            for _, step in found
            if step.kind != "vendor" and step.model == answer_writer_model and step.cost_usd is not None
        ]
        return cls(dict(costs), dict(latencies), answer_writer_costs)

    def mean_cost(self, vendor_config_hash: str) -> float | None:
        return _mean(self.costs.get(vendor_config_hash, []))

    def mean_latency(self, vendor_config_hash: str) -> float | None:
        return _mean(self.latencies.get(vendor_config_hash, []))

    def answer_writer_mean_cost(self) -> float | None:
        return _mean(self.answer_writer_costs)


def answer_writer_tokens(answer_writer: AnswerWriterConfig, statics: Path = STATICS) -> tuple[int, int]:
    """An estimate of one completion's tokens: its prompt file and a full ``results_chars`` of results in, and the
    whole ``max_tokens`` out. Both are upper-end figures: results are often shorter, and answers stop sooner."""
    prompt_chars = len((statics / answer_writer.prompt).read_text(encoding="utf-8"))
    return (prompt_chars + answer_writer.results_chars) // CHARS_PER_TOKEN, answer_writer.max_tokens


@dataclass(frozen=True)
class ListPrices:
    """WebRouter's list price for a vendor call; litellm's token prices for an answer writer completion."""

    row_of: PriceRowOf | None = None  # None: web_router.prices.price
    token_price: TokenPrice = offline_token_price
    statics: Path = STATICS

    def price(self, config: VendorConfig) -> float | None:
        return price_for(config, self.row_of)

    def answer_writer_price(self, answer_writer: AnswerWriterConfig) -> float | None:
        tokens_in, tokens_out = answer_writer_tokens(answer_writer, self.statics)
        return self.token_price(wire_model(answer_writer), tokens_in, tokens_out)  # a gateway's under its wire name
