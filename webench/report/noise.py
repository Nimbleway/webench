"""``judge_noise.json`` and the summary's "Judge noise" section: per tool, how much one answer's quality moves between
the first judge pass and the repeat pass (``scoring.repeat``). Written only when a repeat pass exists."""

from collections.abc import Mapping
from pathlib import Path

from pydantic import RootModel

from webench.models import Vertical
from webench.scoring.repeat import NOISE_DIMS, NoiseTool
from webench.stats import JudgeNoise
from webench.store import RunFolder, atomic_write

NONE = "-"


def noise_path(folder: RunFolder) -> Path:
    return folder.root / "judge_noise.json"


def write_noise(folder: RunFolder, noise: Mapping[Vertical, JudgeNoise]) -> Path | None:
    """Writes ``judge_noise.json`` and returns its path. With no noise to report, removes a file left by an earlier
    board instead (its repeat pass is gone, or another scorer version is on the board) and returns None."""
    path = noise_path(folder)
    if not noise:
        path.unlink(missing_ok=True)
        return None
    text = RootModel[dict[Vertical, JudgeNoise]](dict(noise)).model_dump_json(indent=2) + "\n"
    atomic_write(path, text.encode("utf-8"))
    return path


def render_noise[T: NoiseTool](noise: Mapping[T, JudgeNoise], scorer_version: str) -> str:
    """A markdown section: per tool, the answers judged twice, the per-answer SD and the mean |first - second|, in
    the reference judge-noise units."""
    rows = []
    for tool, item in noise.items():
        dimensions = ", ".join(name.replace("_", " ") for name in NOISE_DIMS[tool])
        sd = NONE if item.sd is None else f"{item.sd:.4f}"
        rows.append(f"| {tool} | {dimensions} | {item.n} | {sd} | {item.mean_abs_diff:.4f} |")
    return "\n".join(
        [
            "## Judge noise",
            "",
            f"A repeat pass of {scorer_version} on a sample of scored answers in the board's test split, "
            "never counted on the board. "
            "Each pass scales the mean of its scored dimensions as (mean − 1) / 9. "
            "The per-answer SD is the sample SD of the paired differences divided by √2.",
            "",
            "| Tool | Scored dimensions | Judged twice | Per-answer SD | Mean abs. difference |",
            "|---|---|---|---|---|",
            *rows,
            "",
        ]
    )
