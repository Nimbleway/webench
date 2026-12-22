"""Replay the golden file against this package's code, for :mod:`scripts.import_release`.

A golden row is what the training code gave one fixed request:

- ``[prompt, values, tool]``: the tool table's five feature values and its top method, for a delivery with no
  search-or-research model;
- ``[prompt, values, tool, stage2_values, p_research, method]``: also the model's feature values (in the model's
  order), its research score and the method the training code routes to after the model and the browse rule.

The replay recomputes each with web-router's features, table, model and browse rule, and names every row where
they differ: then a pattern in ``src/webrouter_data_driven/`` no longer matches the training code.
"""

from __future__ import annotations

from typing import Any

from webrouter_data_driven.browse_rule import browse_rule
from webrouter_data_driven.features import featurize
from webrouter_data_driven.stage2 import Stage2, shipped_stage2
from webrouter_data_driven.stage2_features import featurize_stage2
from webrouter_data_driven.table import ToolTable, shipped_table

TABLE_ROW = 3
MODEL_ROW = 6
P_RESEARCH_BOUND = 1e-9
"""How far web-router's research score may be from the training code's: the same formula, so only rounding."""

MSG_NO_MODEL_SHIPPED = "the golden rows replay a search-or-research model, but the release ships none"
MSG_NO_MODEL_REPLAY = (
    "the release ships a search-or-research model, but the golden rows do not replay it: deliver it beside the "
    "tool table as webrouter/artifacts/router1_stage2.json"
)
MSG_KEPT_MODEL_UNRECORDED = (
    "the release keeps the shipped search-or-research model, but the shipped golden file has no training answer "
    "with it for {count} request(s) at the delivered table's tool, such as {prompt!r}: deliver the training code's "
    "webrouter/stage2_features.py to replay the model on them"
)
_UNSET: Any = object()


def with_kept_model(rows: list[list[Any]], recorded: list[list[Any]]) -> list[list[Any]]:
    """Table-only ``rows`` with the kept model's columns the training code gave the same request and tool.

    ``recorded`` is the shipped golden file: what the training code returned with the model the release keeps.
    Its model columns depend only on the request, the table's tool and the model, so they stand for the training
    code's answers when the delivery brings no model code. The replay still checks them against web-router's.

    Raises:
        ValueError: when a request is not in ``recorded`` with the model at the same tool.
    """
    kept = {row[0]: row for row in recorded if len(row) == MODEL_ROW}
    missing = [row[0] for row in rows if row[0] not in kept or kept[row[0]][TABLE_ROW - 1] != row[TABLE_ROW - 1]]
    if missing:
        raise ValueError(MSG_KEPT_MODEL_UNRECORDED.format(count=len(missing), prompt=missing[0]))
    return [row + kept[row[0]][TABLE_ROW:] for row in rows]


def routed(tool: str, prompt: str, model: Stage2) -> str:
    """The method the table's ``tool`` becomes after the browse rule and the model, as the training code routes."""
    if tool == "extract" and browse_rule(prompt):
        return "browse"
    if tool in ("search", "research"):
        return "research" if model.research(prompt) else "search"
    return tool


def _model_lines(row: list[Any], tool: str, model: Stage2) -> list[str]:
    prompt, _, _, values, score, method = row
    found = featurize_stage2(prompt, model.features)
    got = [found[name] for name in model.features]
    out = []
    if got != values:
        out.append(f"{prompt!r}: training gave stage-2 features {values}, web-router gives {got}")
    if not abs(model.p_research(prompt) - score) <= P_RESEARCH_BOUND:
        out.append(f"{prompt!r}: training gave p_research {score!r}, web-router gives {model.p_research(prompt)!r}")
    if (mine := routed(tool, prompt, model)) != method:
        out.append(f"{prompt!r}: training routes -> {method}, web-router routes -> {mine}")
    return out


def differences(rows: list[list[Any]], *, table: ToolTable | None = None, stage2: Stage2 | None = _UNSET) -> list[str]:
    """Where web-router's features, table, model or browse rule disagree with the training code, one line each.

    ``table`` and ``stage2`` default to the shipped release's; ``stage2=None`` is a release that ships no model.
    """
    if table is None:
        shipped_table.cache_clear()
        table = shipped_table()
    if stage2 is _UNSET:
        shipped_stage2.cache_clear()
        stage2 = shipped_stage2()
    if stage2 is None and any(len(row) == MODEL_ROW for row in rows):
        return [MSG_NO_MODEL_SHIPPED]
    out = []
    for row in rows:
        prompt, values, tool = row[:TABLE_ROW]
        counts = table.row(prompt).counts
        got = (featurize(prompt, table.features), max(counts, key=counts.__getitem__))
        if got != (values, tool):
            out.append(f"{prompt!r}: training gave {values} -> {tool}, web-router gives {got[0]} -> {got[1]}")
        elif len(row) == MODEL_ROW and stage2 is not None:
            out.extend(_model_lines(row, tool, stage2))
    return out
