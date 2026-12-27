"""What ``router curve`` prints: a line per point measured, then one per point that couldn't be."""

from webench.router.curve import CurvePoint, RouterCurve, UnavailablePoint


def _name(point: CurvePoint | UnavailablePoint) -> str:
    setting = "" if point.setting is None else f"{point.setting:g}"
    return f"{point.test:<17} {setting:>5} {point.router:<9}"


def router_curve_lines(curve: RouterCurve) -> list[str]:
    lines = []
    for point in curve.points:
        low, high = point.macro_f1_ci95
        recall = "  ".join(f"{tool} {share:.2f}" for tool, share in point.recall.items())
        lines.append(
            f"{_name(point)} {point.train_rows:>7.1f} training rows  macro F1 {point.macro_f1:.3f} "
            f"[{low:.3f}, {high:.3f}]  recall {recall}"
        )
    return lines + [f"{_name(point)} unavailable: {point.reason}" for point in curve.unavailable]
