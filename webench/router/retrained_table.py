"""Today's method table with another arm named first for a tool, and the costs and times a run measured."""

import json
from collections import Counter
from collections.abc import Collection, Mapping
from dataclasses import dataclass

from webrouter_data_driven.errors import ReleaseError
from webrouter_data_driven.methods import MethodRow, checked_methods

from webench.errors import MethodTableRefused
from webench.metrics import vendor_config_result
from webench.models import Record, Vertical
from webench.report.board import RunData
from webench.router.method_table import PreviousTable, table_bytes
from webench.rules import select_prompts
from webench.runner.plan import still_to_ask

LABEL = "WebBench"
"""For a table without one of its own, which the router refuses."""


class NewNumbers(Record):
    """What the run measured of a config asked every question."""

    cost: float  # mean US dollars a call
    latency: float  # median seconds
    first_day: str
    last_day: str


def new_numbers(run: RunData, ids: Collection[str]) -> dict[str, NewNumbers]:
    """By name, every config with nothing left to ask on the questions ``ids``. One without an answer or a known cost
    has no numbers."""
    prompts = select_prompts(run.prompts, ids=ids)
    numbers = {}
    for config_hash, entry in run.manifest.vendor_configs.items():
        if any(still_to_ask(run.finals.get((one, config_hash))) for one in ids):
            continue
        measured = vendor_config_result(prompts, run.finals, verdicts=run.verdicts, vendor_config_hash=config_hash)
        if measured.cost_per_query_usd is None or measured.latency is None:
            continue
        days = [run.finals[one, config_hash].asked_on().date().isoformat() for one in ids]
        numbers[entry.name] = NewNumbers(
            cost=round(measured.cost_per_query_usd, 5),  # as `router build plan-providers` writes it
            latency=measured.latency.p50_s,
            first_day=min(days),
            last_day=max(days),
        )
    return numbers


@dataclass(frozen=True)
class RetrainedTable:
    data: bytes
    rows: tuple[MethodRow, ...]
    carried: dict[str, int]  # rows without new numbers, by method
    carried_arms: tuple[str, ...]


def retrained_table(
    previous: PreviousTable, numbers: Mapping[str, NewNumbers], tool: Vertical, first: str
) -> RetrainedTable:
    """``previous`` with ``first`` named for ``tool``, and the cost and latency of every arm in ``numbers``."""
    carried = [row for row in previous.rows if row["arm"] not in numbers]
    rows = [
        {**row, "cost": new.cost, "latency": new.latency} if (new := numbers.get(row["arm"])) else row
        for row in previous.rows
    ]
    data = table_bytes(previous.measured or LABEL, rows, {**previous.first, tool: first})
    try:
        checked = checked_methods(json.loads(data))
    except ReleaseError as e:
        raise MethodTableRefused(str(e)) from e
    return RetrainedTable(
        data=data,
        rows=checked.rows,
        carried=dict(Counter(row["method"] for row in carried)),
        carried_arms=tuple(row["arm"] for row in carried),
    )
