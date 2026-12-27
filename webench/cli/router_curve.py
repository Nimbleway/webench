"""What ``router curve`` prints: a line per point measured, one per gain, then one per point that couldn't be."""

from webench.router.curve import Measured, RouterCurve


def _name(measured: Measured, kind: str) -> str:
    setting = "" if measured.setting is None else f"{measured.setting:g}"
    return f"{measured.test:<17} {setting:>5} {kind:<9}"


def router_curve_lines(curve: RouterCurve) -> list[str]:
    lines = []
    for point in curve.points:
        low, high = point.macro_f1_ci95
        questions = f" + {point.question_rows:.1f} question rows" if point.question_rows else ""
        recall = "  ".join(f"{tool} {share:.2f}" for tool, share in point.recall.items())
        lines.append(
            f"{_name(point, point.router)} {point.train_rows:>7.1f} training rows{questions}  "
            f"macro F1 {point.macro_f1:.3f} [{low:.3f}, {high:.3f}]  recall {recall}"
        )
    for gain in curve.gains:
        low, high = gain.macro_f1_ci95
        lines.append(f"{_name(gain, 'gain')} macro F1 {gain.macro_f1:+.3f} [{low:+.3f}, {high:+.3f}]")
    return lines + [f"{_name(point, point.router)} unavailable: {point.reason}" for point in curve.unavailable]
