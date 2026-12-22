"""What every judge check shares: where it writes, the judge-noise gap, and calling a model on worker threads under a
spend cap."""

import math
from collections.abc import Callable, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from pathlib import Path
from tempfile import TemporaryDirectory

from webench.models import Record
from webench.spend import SpendMeter
from webench.stats import JudgeNoise, Z
from webench.store import RunFolder, atomic_write
from webench.store.locks import directory_lock

CHECKS_DIR = "checks"
NOISE_METRIC_NOTE = (
    "For the noise comparison, both scores use (mean − 1) / 9 over factual accuracy, coverage, hallucination "
    "and sources cited. Research also includes result quality. Only scored dimensions contribute."
)


def check_dir(folder: RunFolder, check: str) -> Path:
    """``<run>/checks/<check>/``: what a check makes on the way (asks, a judge pass, planted copies)."""
    return folder.root / CHECKS_DIR / check


def write_report(folder: RunFolder, check: str, report: Record, markdown: str) -> tuple[Path, Path]:
    """``<run>/checks/<check>.json`` and ``<check>.md``, under one lock shared by all models and scorers. The JSON is
    written last and marks a complete pair: it is withdrawn while the Markdown is swapped, so a process killed in
    between leaves no JSON until the next run publishes again."""
    base = folder.root / CHECKS_DIR
    json_path, md_path = base / f"{check}.json", base / f"{check}.md"
    work = check_dir(folder, check)
    work.mkdir(parents=True, exist_ok=True)
    with directory_lock(work), TemporaryDirectory(dir=work) as tmp:
        staged_json, staged_md, withdrawn = (Path(tmp) / name for name in (json_path.name, md_path.name, "old.json"))
        atomic_write(staged_json, (report.model_dump_json(indent=2) + "\n").encode("utf-8"))
        atomic_write(staged_md, markdown.encode("utf-8"))
        if json_path.exists():
            json_path.replace(withdrawn)
        _swap_markdown(staged_md, md_path, withdrawn, json_path)
        staged_json.replace(json_path)
    return json_path, md_path


def _swap_markdown(staged: Path, md_path: Path, withdrawn: Path, json_path: Path) -> None:
    """Install the staged Markdown; when that fails, put the withdrawn JSON back so the old pair stays whole."""
    try:
        staged.replace(md_path)
    except OSError:
        if withdrawn.exists():
            withdrawn.replace(json_path)
        raise


def noise_gap(noise: JudgeNoise | None) -> float | None:
    """The gap between two answers' single scores that the judge's own noise leaves under 5% of the time:
    1.96 x sqrt 2 x the per-answer SD of the repeat pass (``judge --repeat-sample``). None without that SD."""
    return None if noise is None or noise.sd is None else Z * math.sqrt(2) * noise.sd


def call_all[T, R](
    items: Sequence[T],
    call: Callable[[T], R],
    *,
    cost: Callable[[R], float | None],
    done: Callable[[R], None],
    workers: int,
    meter: SpendMeter,
) -> str | None:
    """``call`` on each item, at most ``workers`` at once, in order; ``done`` gets each result on this thread. Stops
    starting items once ``meter`` reaches its cap, and returns why; None when every item ran. ``call`` must not
    raise: a failure is its result."""
    todo = list(reversed(items))
    running: set[Future[R]] = set()
    stopped: str | None = None
    with ThreadPoolExecutor(max(1, workers)) as pool:
        while True:
            while stopped is None and todo and len(running) < max(1, workers):
                running.add(pool.submit(call, todo.pop()))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for future in finished:
                result = future.result()
                meter.add(cost(result))
                done(result)
            if todo and stopped is None:
                stopped = meter.reached()
    return stopped
