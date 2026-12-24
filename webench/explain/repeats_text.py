"""The report's section on questions asked more than once."""

import math
from collections.abc import Sequence

from webench.explain.repeats import RerunNoise
from webench.explain.report import ContrastReport
from webench.explain.text import Units, heading, table


def _row(name: str, noise: RerunNoise, units: Units) -> list[str]:
    def score(value: float, *, signed: bool = False) -> str:
        return units.value(units.headline, value, signed=signed)

    low, high = noise.true_gap_variance_ci95
    interval = f" ({low:.3g} to {high:.3g})" if noise.questions >= units.min_pairs else ""
    return [
        name,
        f"{noise.questions} / {noise.cases}",
        f"{score(noise.later_sd)} / {score(noise.reference_sd)}",
        f"{noise.gap_variance:.3g}",
        f"{noise.true_gap_variance:.3g}{interval}",
        score(math.sqrt(max(0.0, noise.true_gap_variance))),
        f"{units.change(units.headline, noise.gain_over_later, noise.questions)}, "
        f"at most {score(noise.most_over_later, signed=True)}",
        f"{units.change(units.headline, noise.gain_over_reference, noise.questions)}, "
        f"at most {score(noise.most_over_reference, signed=True)}",
    ]


def rerun_text(reports: Sequence[ContrastReport], units: Units) -> str | None:
    """None when no question was asked twice."""
    rows = [
        _row(heading(report.contrast.name, report.condition), report.rerun_noise, units)
        for report in reports
        if report.rerun_noise is not None
    ]
    if not rows:
        return None
    header = ["Contrast", "Questions / cases", "SD of an arm against itself, later / reference"]
    header += ["Variance of one repeat's gap", "True part of it", "True gap SD"]
    header += ["Choosing per question, over always the later arm", "Over always the reference"]
    return (
        f"### Rerun noise and room to improve\n\n{table(header, rows)}\n\nOn the headline score, over questions asked "
        "more than once; a case is one question in one setup. The true part of the gap's variance is the covariance "
        "of the gaps from different repeats: their noise is independent, so it cancels. Below 0 means no "
        "sign that the true gap varies. The gain from choosing the better arm for each question picks on one "
        "repeat and scores on another, so it has no selection bias, but one repeat picks imperfectly. A perfect "
        "choice would gain between it and the 'at most' figure, on average: that one picks and scores on the same "
        "repeat, so noise inflates it. This limits what choosing between these two arms can add, not what a better "
        "answer than either could reach."
    )
