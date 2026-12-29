"""The whole line: what a new method table changes over every preference and limit a caller can set, not only for the
call with none.

Both tables are read by the installed WebRouter's own pick code, so the grid is what would ship. It is about a method's
tiers: which method a request gets is another table's.
"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from itertools import product
from typing import Literal

from webrouter_data_driven.lines import tier_rows
from webrouter_data_driven.methods import MethodRow
from webrouter_data_driven.wire import Budget, Candidate, Prefer, Request

from webench.models import Record, Vertical
from webench.router.modes import providers_of
from webench.router.provider_answers import Setting, complete_questions, points_of
from webench.router.provider_compare import Sizes, max_added, min_added, sizes, unreadable
from webench.router.provider_rule import ProviderRule
from webench.stats import TOLERANCE, PairedDiff, paired_bootstrap

PREFERENCES: tuple[Prefer | None, ...] = (None, "cheap", "fast")
"""``accurate`` picks as no preference does."""

LineWord = Literal["PASSES", "FAILS", "NOTHING CHANGES", "NO VERDICT"]


class ChangedPick(Record):
    """One preference and pair of limits under which the two tables pick differently."""

    prefer: str | None
    cap_usd: float | None
    limit_s: float | None
    old: str
    new: str
    size: Sizes | None = None  # what the new pick changes; None when the run doesn't say


class WholeLine(Record):
    word: LineWord
    why: list[str]
    cells: int  # the preferences and limits under which today's table picks something
    changed: list[ChangedPick]
    change: PairedDiff | None = None  # points a call over every cell, those that don't change included


def within_reach(rows: Sequence[MethodRow], rule: ProviderRule, tool: Vertical) -> list[MethodRow]:
    """The rows of ``tool`` a caller can get: the router has a backend for them, and the caller a key."""
    usable = {*providers_of(tool)} - {*rule.without_key}
    return [row for row in rows if row.method == tool and row.provider in usable]


def pick(
    rows: Sequence[MethodRow],
    tool: Vertical,
    *,
    prefer: Prefer | None,
    cap: float | None,
    limit_s: float | None,
    first: str | None = None,
) -> MethodRow | None:
    """The tier the installed router tries first of ``rows``, those ``within_reach``; None when it measured none that
    fits. ``first`` is the arm the table names to try first."""
    shown = dict.fromkeys(
        Candidate(tool=tool, provider=row.provider, mode=row.mode, measured=True, id=row.id) for row in rows
    )
    request = Request(prompt="", candidates=tuple(shown), budget=Budget(max_cost_usd=cap, time_limit_s=limit_s))
    return next(iter(tier_rows(request, rows, prefer, first=first)), None)


class _Cell(Record):
    prefer: Prefer | None
    cap: float | None
    limit_s: float | None
    old: str
    new: str | None
    old_extra: float  # dollars a call above today's pick without a limit, 0 when it isn't dearer
    new_extra: float  # the same in the new table


def _extra(row: MethodRow | None, free: MethodRow | None) -> float:
    return 0.0 if row is None or free is None else max(0.0, row.cost - free.cost)


def _cells(
    old: Sequence[MethodRow],
    new: Sequence[MethodRow],
    rule: ProviderRule,
    tool: Vertical,
    *,
    old_first: str | None,
    new_first: str | None,
) -> Iterator[_Cell]:
    tables = ((old, old_first), (new, new_first))
    costs = sorted({row.budget_cost for row in (*old, *new)})
    limits = rule.bars(tool).time_limits_s
    for prefer in PREFERENCES:
        old_free, new_free = (
            pick(rows, tool, prefer=prefer, cap=None, limit_s=None, first=first) for rows, first in tables
        )
        for cap, limit_s in product((None, *costs), (None, *limits)):
            before, after = (
                pick(rows, tool, prefer=prefer, cap=cap, limit_s=limit_s, first=first) for rows, first in tables
            )
            if before is None:
                continue
            yield _Cell(
                prefer=prefer,
                cap=cap,
                limit_s=limit_s,
                old=before.point.id,
                new=None if after is None else after.point.id,
                old_extra=_extra(before, old_free),
                new_extra=_extra(after, new_free),
            )


Pair = tuple[str, str]
"""The old pick and the new one."""


def _pair(cell: _Cell) -> Pair | None:
    """The two picks when they differ."""
    return (cell.old, cell.new) if cell.new is not None and cell.new != cell.old else None


def _failures(cells: Sequence[_Cell], changes: Mapping[Pair, Sizes], rule: ProviderRule) -> list[str]:
    failures = []
    if lost := sum(cell.new is None for cell in cells):
        failures.append(f"{lost} limits have no pick that had one")
    for prefer in PREFERENCES:
        was = max((cell.old_extra for cell in cells if cell.prefer == prefer), default=0.0)
        now = max((cell.new_extra for cell in cells if cell.prefer == prefer), default=0.0)
        if now > was + TOLERANCE:
            asked = prefer or "no preference"
            failures.append(f"with {asked}, a limit can lead to a pick ${now:g} dearer than no limit, today ${was:g}")
    for (old, new), size in changes.items():
        if size.change.ci95[1] < -rule.may_lose_points_per_call:
            failures.append(f"{old} -> {new} is surely more than {rule.may_lose_points_per_call:g} points worse")
        if min_added(size) > rule.may_add_pct:
            failures.append(f"{old} -> {new} surely adds more than {rule.may_add_pct:g}% to an answer's cost or time")
    for cell in cells:
        plain = (cell.prefer, cell.cap, cell.limit_s) == (None, None, None)
        change = changes.get((cell.old, cell.new or cell.old))
        if plain and change is not None:
            failures.extend(_plain_call_failures(change, rule))
    return failures


def _plain_call_failures(size: Sizes, rule: ProviderRule) -> Iterator[str]:
    """Most calls set no preference or limit, so there even a loss that could be is too much."""
    if (worst := size.change.ci95[0]) <= -rule.may_lose_points_per_call:
        yield f"a call with no preference or limit could lose {-worst:.1f} points"
    if min_added(size) <= rule.may_add_pct < (most := max_added(size)):
        yield f"a call with no preference or limit could add {most:.1f}% to an answer's cost or time"


class _Changes(Record):
    of_pairs: dict[Pair, Sizes]
    over_all: PairedDiff


def _measured_changes(
    moved: Mapping[Pair, int], measured: Mapping[str, Setting], cells: int, rule: ProviderRule, tool: Vertical
) -> _Changes | str:
    """Each changed pick's size and the points over all ``cells``, on the questions every one of them answered; or why
    the run can't say."""
    bars = rule.bars(tool)
    picked = sorted({name for pair in moved for name in pair})
    if missing := [name for name in picked if name not in measured]:
        return f"the picks change from or to {', '.join(missing)}, which the run doesn't hold"
    settings = [measured[name] for name in picked]
    asked = set.intersection(*(set(setting.answers) for setting in settings))
    if len(asked) < bars.verdict:
        return f"{len(asked)} questions were asked of every changed pick, not {bars.verdict}"
    questions = complete_questions(settings, asked)
    for old, new in moved:
        if why := unreadable(measured[old], measured[new], asked, questions, rule):
            return why
    points = {setting.name: points_of(setting, questions) for setting in settings}
    over_all = {
        question: sum(times * (points[new][question] - points[old][question]) for (old, new), times in moved.items())
        / cells
        for question in questions
    }
    return _Changes(
        of_pairs={(old, new): sizes(measured[old], measured[new], questions, bars, rule) for old, new in sorted(moved)},
        over_all=paired_bootstrap(over_all, dict.fromkeys(questions, 0.0), resamples=rule.resamples),
    )


def whole_line(
    old: Sequence[MethodRow],
    new: Sequence[MethodRow],
    measured: Mapping[str, Setting],
    rule: ProviderRule,
    tool: Vertical,
    *,
    old_first: str | None = None,
    new_first: str | None = None,
) -> WholeLine:
    """The new table's rows against today's, both ``within_reach``, wherever they pick differently, valued on
    ``measured``'s own answers. Every preference and pair of limits counts the same. ``old_first`` and ``new_first``
    are the arms the two tables name to try first."""
    cells = list(_cells(old, new, rule, tool, old_first=old_first, new_first=new_first))
    moved = Counter(pair for cell in cells if (pair := _pair(cell)) is not None)

    def line(word: LineWord, why: list[str], changes: Mapping[Pair, Sizes]) -> WholeLine:
        changed = [
            ChangedPick(
                prefer=cell.prefer,
                cap_usd=cell.cap,
                limit_s=cell.limit_s,
                old=pair[0],
                new=pair[1],
                size=changes.get(pair),
            )
            for cell in cells
            if (pair := _pair(cell)) is not None
        ]
        return WholeLine(word=word, why=why, cells=len(cells), changed=changed)

    if not moved:
        failures = _failures(cells, {}, rule)
        return line("FAILS" if failures else "NOTHING CHANGES", failures, {})
    if isinstance(found := _measured_changes(moved, measured, len(cells), rule, tool), str):
        return line("NO VERDICT", [found], {})
    failures = _failures(cells, found.of_pairs, rule)
    if (worst := found.over_all.ci95[0]) <= -rule.may_lose_points_per_call:
        failures.append(f"over every preference and limit the loss could reach {-worst:.1f} points")
    read = line("FAILS" if failures else "PASSES", failures, found.of_pairs)
    return read.model_copy(update={"change": found.over_all})
