"""How well a router picks the tool: per-tool precision and recall, macro F1 with a bootstrap interval, and ordinal
scores that weigh a mistake by how far apart the two tools are.

Macro F1 averages the F1 of the tools the set's truth holds, so a set of only search and research questions isn't
marked down for extract and browse. The ordinal order is ``ORDER``: page actions, then reading one page, then an
open-web lookup, then multi-page research. A mistake costs ``|rank difference| / 3`` (linear); the soft cost makes
search and research, the closest pair, cost 0.25 and every other mistake at least 0.5. An ordinal score is
1 - mean cost. Routed "below" means to a tool earlier in ``ORDER`` than the right one, "above" later.

Standard library only: the numbers are the same with or without the train extra.
"""

import random
from collections.abc import Callable, Sequence

from webench.models import Record

ORDER = ("browse", "extract", "search", "research")
"""The tools from least to most open-ended: the ordinal scale."""
_RANK = {tool: rank for rank, tool in enumerate(ORDER)}
_SPAN = len(ORDER) - 1
SOFT_NEIGHBOURS = frozenset({"search", "research"})
SOFT_NEIGHBOUR_COST = 0.25
SOFT_MIN_COST = 0.5

Metric = Callable[[Sequence[str], Sequence[str]], float]


class Confusion(Record):
    labels: tuple[str, ...]
    rows_true_cols_pred: tuple[tuple[int, ...], ...]


class ToolScore(Record):
    precision: float
    recall: float
    f1: float
    support: int
    """Rows whose right tool this is."""
    predicted: int
    """Rows routed to it."""


class OrdinalScore(Record):
    linear: float
    soft: float
    quadratic_kappa: float | None
    below: float
    """Share of rows routed to a tool earlier in ``ORDER`` than the right one."""
    above: float
    """Share routed to a later one."""


class SetScore(Record):
    n: int
    accuracy: float
    macro_f1: float
    macro_f1_ci95: tuple[float, float]
    per_tool: dict[str, ToolScore]
    confusion: Confusion
    ordinal: OrdinalScore


def confusion(truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> Confusion:
    """Counts by right tool (rows) and routed tool (columns), in ``labels`` order."""
    index = {label: i for i, label in enumerate(labels)}
    counts = [[0] * len(labels) for _ in labels]
    for right, routed in zip(truth, predicted, strict=True):
        counts[index[right]][index[routed]] += 1
    return Confusion(labels=tuple(labels), rows_true_cols_pred=tuple(map(tuple, counts)))


def _ratio(part: int, whole: int) -> float:
    return part / whole if whole else 0.0


def per_tool(table: Confusion) -> dict[str, ToolScore]:
    """Precision, recall and F1 per tool; 0 where a ratio has nothing to divide by."""
    rows = table.rows_true_cols_pred
    scores = {}
    for i, label in enumerate(table.labels):
        hits, support, predicted = rows[i][i], sum(rows[i]), sum(row[i] for row in rows)
        precision, recall = _ratio(hits, predicted), _ratio(hits, support)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores[label] = ToolScore(precision=precision, recall=recall, f1=f1, support=support, predicted=predicted)
    return scores


def _mean_f1(scores: dict[str, ToolScore], tools: Sequence[str]) -> float:
    return sum(scores[label].f1 for label in tools) / len(tools)


def macro_f1(truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str]) -> float:
    """The mean F1 of the tools ``truth`` holds."""
    return table_macro_f1(confusion(truth, predicted, labels))


def table_macro_f1(table: Confusion) -> float:
    """The mean F1 of the tools ``table`` holds rows of."""
    scores = per_tool(table)
    return _mean_f1(scores, [label for label in table.labels if scores[label].support])


def table_accuracy(table: Confusion) -> float:
    """The share of ``table``'s rows routed to their right tool."""
    rows = table.rows_true_cols_pred
    return _ratio(sum(row[i] for i, row in enumerate(rows)), sum(map(sum, rows)))


def pooled(tables: Sequence[Confusion]) -> Confusion:
    """The counts of ``tables``, all over the same labels, added up."""
    rows = zip(*(table.rows_true_cols_pred for table in tables), strict=True)
    counts = tuple(tuple(map(sum, zip(*row, strict=True))) for row in rows)
    return Confusion(labels=tables[0].labels, rows_true_cols_pred=counts)


def ordinal_cost(right: str, routed: str, *, soft: bool) -> float:
    """What routing a ``right`` request to ``routed`` costs, 0 to 1."""
    distance = abs(_RANK[right] - _RANK[routed])
    if distance == 0:
        return 0.0
    if soft and {right, routed} == SOFT_NEIGHBOURS:
        return SOFT_NEIGHBOUR_COST
    return max(distance / _SPAN, SOFT_MIN_COST) if soft else distance / _SPAN


def quadratic_kappa(truth: Sequence[str], predicted: Sequence[str]) -> float | None:
    """Cohen's kappa with quadratic weights over the tools either side holds, in ``ORDER``: their positions in that
    shortened list are the weights' scale."""
    present = [tool for tool in ORDER if tool in truth or tool in predicted]
    position = {tool: i for i, tool in enumerate(present)}
    size, n = len(present), len(truth)
    observed = [[0.0] * size for _ in present]
    for right, routed in zip(truth, predicted, strict=True):
        observed[position[right]][position[routed]] += 1
    rows = [sum(row) for row in observed]
    columns = [sum(row[j] for row in observed) for j in range(size)]
    weight = [[(i - j) ** 2 for j in range(size)] for i in range(size)]
    disagreement = sum(weight[i][j] * observed[i][j] for i in range(size) for j in range(size))
    chance = sum(weight[i][j] * rows[i] * columns[j] / n for i in range(size) for j in range(size))
    return 1.0 - disagreement / chance if chance else None


def ordinal_scores(truth: Sequence[str], predicted: Sequence[str]) -> OrdinalScore:
    n = len(truth)
    pairs = list(zip(truth, predicted, strict=True))
    return OrdinalScore(
        linear=1 - sum(ordinal_cost(a, b, soft=False) for a, b in pairs) / n,
        soft=1 - sum(ordinal_cost(a, b, soft=True) for a, b in pairs) / n,
        quadratic_kappa=quadratic_kappa(truth, predicted),
        below=sum(_RANK[b] < _RANK[a] for a, b in pairs) / n,
        above=sum(_RANK[b] > _RANK[a] for a, b in pairs) / n,
    )


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between the closest ranks (numpy's default)."""
    position = q * (len(sorted_values) - 1)
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def bootstrap_interval(
    truth: Sequence[str], predicted: Sequence[str], metric: Metric, *, seed: int, resamples: int
) -> tuple[float, float]:
    """The 95% percentile interval of ``metric`` over ``resamples`` resamples of the rows, with replacement."""
    if resamples < 1:
        raise ValueError(f"resamples must be at least 1, got {resamples}")
    rng = random.Random(seed)
    n = len(truth)
    values = []
    for _ in range(resamples):
        picks = [rng.randrange(n) for _ in range(n)]
        values.append(metric([truth[i] for i in picks], [predicted[i] for i in picks]))
    values.sort()
    return _percentile(values, 0.025), _percentile(values, 0.975)


def grouped_interval(
    score: Callable[[Sequence[int]], float], *, groups: int, seed: int, resamples: int
) -> tuple[float, float]:
    """The 95% percentile interval of ``score`` over ``resamples`` redraws of whole groups with replacement. ``score``
    takes the positions of the groups redrawn, out of ``groups``: one redrawn twice is there twice."""
    rng = random.Random(seed)
    values = sorted(score(rng.choices(range(groups), k=groups)) for _ in range(resamples))
    return _percentile(values, 0.025), _percentile(values, 0.975)


def score(
    truth: Sequence[str], predicted: Sequence[str], labels: Sequence[str], *, seed: int, resamples: int
) -> SetScore:
    """Every number for one set of rows routed by one router."""
    if not truth:
        raise ValueError("a scored set has no rows")
    table = confusion(truth, predicted, labels)

    scores = per_tool(table)
    present = [label for label in labels if scores[label].support]

    def f1(t: Sequence[str], p: Sequence[str]) -> float:
        return _mean_f1(per_tool(confusion(t, p, labels)), present)

    return SetScore(
        n=len(truth),
        accuracy=sum(a == b for a, b in zip(truth, predicted, strict=True)) / len(truth),
        macro_f1=_mean_f1(scores, present),
        macro_f1_ci95=bootstrap_interval(truth, predicted, f1, seed=seed, resamples=resamples),
        per_tool=scores,
        confusion=table,
        ordinal=ordinal_scores(truth, predicted),
    )
