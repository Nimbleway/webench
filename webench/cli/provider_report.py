"""What ``webench router compare-providers`` prints: the word first, then what it rests on. ``router retrain
providers`` prints a rival and the whole line the same way."""

from collections import defaultdict

from webench.api.router_compare_providers import ProviderChoice
from webench.api.router_provider_final import Lead, ProviderFinal
from webench.router.pick_grid import ChangedPick, WholeLine
from webench.router.provider_compare import RivalVerdict, Sizes
from webench.stats import PairedDiff

SHOWN_CELLS = 3
FLATTERED = "these questions picked the winner, which flatters it: test it on questions nobody has seen"


def _change(change: PairedDiff) -> str:
    low, high = change.ci95
    return f"{change.mean_diff:+.1f} points a call ({low:+.1f} to {high:+.1f})"


def _percent(change: PairedDiff) -> str:
    low, high = change.ci95
    return f"{change.mean_diff:+.1f}% ({low:+.1f} to {high:+.1f})"


def _size(size: Sizes) -> str:
    most = "at most " if size.answer_points > 0 else ""
    return (
        f"{_change(size.change)}, ahead in {size.leads:.1%} of redraws. On an average answer: {most}"
        f"{size.answer_points:+.1f} points, cost {_percent(size.answer_cost)}, time {_percent(size.answer_time)}"
    )


def rival_lines(one: RivalVerdict) -> list[str]:
    lines = [f"{one.word}: {one.rival}, {one.why} ({one.questions} of {one.asked} questions compared)"]
    return [*lines, f"  {_size(one.size)}"] if one.size is not None else lines


def _where(cell: ChangedPick) -> str:
    asked = [cell.prefer or "no preference"]
    asked += [f"${cell.cap_usd:g}"] if cell.cap_usd is not None else []
    asked += [f"{cell.limit_s:g} s"] if cell.limit_s is not None else []
    return " + ".join(asked)


def whole_line_lines(line: WholeLine) -> list[str]:
    lines = [f"the new table {line.word}: {len(line.changed)} of {line.cells} preferences and limits pick differently"]
    lines += [f"  {why}" for why in line.why]
    if line.change is not None:
        lines.append(f"  over all of them {_change(line.change)}")
    pairs: dict[tuple[str, str], list[ChangedPick]] = defaultdict(list)
    for cell in line.changed:
        pairs[cell.old, cell.new].append(cell)
    for (old, new), cells in pairs.items():
        more = f" and {len(cells) - SHOWN_CELLS} more" if len(cells) > SHOWN_CELLS else ""
        lines.append(f"  {old} -> {new}: at {', '.join(map(_where, cells[:SHOWN_CELLS]))}{more}")
        lines += [f"    {_size(cells[0].size)}"] if cells[0].size is not None else []
    return lines


def print_provider_choice(choice: ProviderChoice) -> None:
    for one in choice.rivals:
        print("\n".join(rival_lines(one)))
    print(f"against today's choice, {choice.today}; judged by {choice.scorer_version}; ranges are 95% intervals")
    if any(one.word in ("TEST", "SHARED TEST") for one in choice.rivals):
        print(FLATTERED)
    if choice.table is not None:
        print("\n".join(whole_line_lines(choice.table.line)))
    if choice.table is not None and (count := len(choice.tables_before)):
        words = ", ".join(one.line.word for one in choice.tables_before)
        print(f"{count} other readings of a new table on these answers came before this one: {words}")


def _lead(lead: Lead) -> str:
    return f"{_change(lead.change)}, above 0 in {lead.leads:.1%} of redraws"


def print_provider_final(final: ProviderFinal) -> None:
    print(f"{final.result}: {final.rival}, {final.why} ({final.questions} questions compared)")
    print(f"  average of both judges: {_lead(final.average)}")
    print(f"  first judge, {final.first_scorer_version}: {_lead(final.first_judge)}")
    print(f"  second judge, {final.second_scorer_version}: {_lead(final.second_judge)}")
    print(f"  on an average answer: cost {_percent(final.answer_cost)}, time {_percent(final.answer_time)}")
    print("apart, which never changes the result:")
    for group in final.groups:
        print(
            f"  {group.name}, {group.questions} questions: first judge {_change(group.first_judge)}, "
            f"second judge {_change(group.second_judge)}"
        )
    print(f"against today's choice, {final.today}; ranges are 95% intervals")
