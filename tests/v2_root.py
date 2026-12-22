"""A checkout root whose data_sets/ also holds small synthetic V2 suites.

The real V2 questions are an S3 dataset, not files in the repo, so the tests that run the ``v2-search``,
``v2-research`` and ``router-e2e`` suites run against this root instead.
"""

import atexit
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROWS_PER_SPLIT = 2
RUNS = {"scale_s21": "search", "scale_s22": "search", "scale_r21": "research", "scale_r22": "research"}
SUITES = {"v2-search": ["scale_s21", "scale_s22"], "v2-research": ["scale_r21", "scale_r22"]}
ROUTER_E2E = (
    'name = "router-e2e"\nmanifests = ["webrouter-v2/scale_r21.toml", "webrouter-v2/scale_r22.toml", '
    '"webrouter-v2/scale_s21.toml"]\n\n[pair_tools]\nsearch = "nimble.search@base"\n'
    'research = "nimble.research@medium"\n'
)


def v2_rows(run: str, rows: int = ROWS_PER_SPLIT) -> list[dict[str, str]]:
    tool = RUNS[run]
    return [
        {"id": f"v2:{tool}:{run}{split}{n}", "tool": tool, "query": f"question {run} {split} {n}", "split": split}
        for split in ("test", "pick")
        for n in range(rows)
    ]


def install_v2(data_sets: Path, rows: int = ROWS_PER_SPLIT) -> None:
    """Write the three V2 suites, their manifests and question files into ``data_sets``, ``rows`` per split a file."""
    folder = data_sets / "webrouter-v2"
    folder.mkdir(parents=True, exist_ok=True)
    (data_sets / "suites").mkdir(parents=True, exist_ok=True)
    for run, tool in RUNS.items():
        body = "".join(json.dumps(row) + "\n" for row in v2_rows(run, rows)).encode()
        (folder / f"{run}.questions.jsonl").write_bytes(body)
        (folder / f"{run}.toml").write_text(
            f'name = "{run}"\nsource = "{run}.questions.jsonl"\nsha256 = "{hashlib.sha256(body).hexdigest()}"\n'
            f'tools = ["{tool}"]\nlicense = "Apache-2.0"\n'
        )
    for name, runs in SUITES.items():
        manifests = ", ".join(f'"webrouter-v2/{run}.toml"' for run in runs)
        (data_sets / "suites" / f"{name}.toml").write_text(f'name = "{name}"\nmanifests = [{manifests}]\n')
    (data_sets / "suites" / "router-e2e.toml").write_text(ROUTER_E2E)


def build_root(dest: Path) -> Path:
    """``dest`` as a checkout root: the repo's files linked in, its data_sets/ copied with the V2 suites added."""
    skip = {"data_sets", ".git", ".venv", ".cache", ".scratch", "runs"}
    for entry in REPO.iterdir():
        if entry.name not in skip:
            (dest / entry.name).symlink_to(entry)
    shutil.copytree(REPO / "data_sets", dest / "data_sets")
    install_v2(dest / "data_sets")
    return dest


_HOLDER = Path(tempfile.mkdtemp(prefix="webench-v2-root-"))
atexit.register(shutil.rmtree, _HOLDER, ignore_errors=True)
V2_ROOT = build_root(_HOLDER)
