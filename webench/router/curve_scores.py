"""How well one router routes the scored rows in one test of ``webench router curve``, family by family."""

from collections.abc import Sequence
from statistics import fmean

from webench.models import Record
from webench.router.metrics import Confusion, per_tool, pooled, table_accuracy, table_macro_f1


class RouterScores(Record):
    """One router's picks for every scored row, and its scores over them, each averaged over the draws."""

    families: tuple[str, ...]
    draws: tuple[tuple[Confusion, ...], ...]
    """Per draw, each family's rows' right tools against the picks, in the order of ``families``."""

    def macro_f1(self, picked: Sequence[int]) -> float:
        """Over the rows of the families at these positions, the same in every draw. One picked twice counts twice."""
        return fmean(table_macro_f1(pooled([tables[i] for i in picked])) for tables in self.draws)

    @property
    def recall(self) -> dict[str, float]:
        """Per tool the scored rows hold: the share of its rows routed to it."""
        draws = [per_tool(pooled(tables)) for tables in self.draws]
        return {tool: fmean(draw[tool].recall for draw in draws) for tool, score in draws[0].items() if score.support}

    @property
    def by_family(self) -> dict[str, float]:
        """Per family: the share of its rows routed right."""
        return {name: fmean(table_accuracy(tables[i]) for tables in self.draws) for i, name in enumerate(self.families)}
