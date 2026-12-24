"""What ``webench explain`` prints: the files it wrote, and how the report's totals compare with the reference ones."""

from webench.api.explain import ExplainOutcome
from webench.explain.standard import Explained
from webench.explain.verify import Verified


def _mismatch(one: Verified) -> str:
    asked = one.reference
    where = f"{asked.subject} ({asked.condition}) {asked.measure}"
    if one.found is None:
        return f"  {where}: the report has no such number"
    bounds = "" if asked.low is None else f" [{asked.low}, {asked.high}]"
    found = "" if asked.low is None else f" [{one.found_low}, {one.found_high}]"
    return f"  {where}: expected {asked.value}{bounds}, found {one.found}{found}"


def print_standard(out: Explained) -> None:
    for path in out.files:
        print(f"wrote {path}")
    if out.skipped:
        print(f"not explained: {out.skipped}")


def print_explained(out: ExplainOutcome) -> None:
    for path in out.files:
        print(f"wrote {path}")
    if out.verified:
        print(f"verified: {sum(one.matches for one in out.verified)} of {len(out.verified)} reference totals match")
    for one in out.verified:
        if not one.matches:
            print(_mismatch(one))
    if not out.sums:
        print("a split doesn't add up to what it splits: see the report's arithmetic check")
