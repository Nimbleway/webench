"""Building the candidate WebRouter's wheel with ``uv build``, and smoke-checking it in a throwaway environment.

The smoke check installs the wheel alone, loads the tables named by the data-driven router's release as the router does
(each file checked against the manifest's sha256), and prints the release it reports. A bad table fails here,
before anything is paid for. A WebRouter wheel loads them from ``web_router``; a ``webrouter-data-driven`` wheel, which
needs nothing beyond the standard library, from ``webrouter_data_driven``.
"""

import subprocess
from collections.abc import Mapping
from pathlib import Path

from webench.errors import CandidateBuildFailed
from webench.validation.candidate_build import TABLES_PACKAGE, is_tables_wheel

BUILD_TIMEOUT_S = 600
SMOKE_TIMEOUT_S = 600
OUTPUT_CHARS = 400  # of a failed command's output, in the error
SMOKE = """\
import json
from importlib.resources import files

from web_router.routing.data_driven.providers import shipped_providers
from web_router.routing.data_driven.table import shipped_table

manifest = json.loads((files("web_router") / "data/data_driven/manifest.json").read_bytes())
shipped_providers()
if "stage2" in manifest:
    from web_router.routing.data_driven.stage2 import shipped_stage2
    shipped_stage2()
if "method_table" in manifest:
    from web_router.routing.data_driven.methods import shipped_methods
    shipped_methods()
print(shipped_table().version)
"""
TABLES_SMOKE = """\
from webrouter_data_driven.constants import DATA_DRIVEN_MANIFEST_FILE
from webrouter_data_driven.providers import shipped_providers
from webrouter_data_driven.table import read_release, shipped_table

manifest = read_release(DATA_DRIVEN_MANIFEST_FILE)
shipped_providers()
if "stage2" in manifest:
    from webrouter_data_driven.stage2 import shipped_stage2
    shipped_stage2()
if "method_table" in manifest:
    from webrouter_data_driven.methods import shipped_methods
    shipped_methods()
print(shipped_table().version)
"""


def _run(command: list[str], timeout_s: int, what: str, *, env: Mapping[str, str] | None = None) -> str:
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=timeout_s, env=env)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise CandidateBuildFailed(f"{what}: {error}") from error
    if done.returncode != 0:
        tail = (done.stderr or done.stdout).strip()[-OUTPUT_CHARS:]
        raise CandidateBuildFailed(f"{what} failed: {tail}")
    return done.stdout


class UvWheels:
    """``candidate_build.WheelBuilder`` with uv."""

    def __init__(self, *, replay_env: Mapping[str, str] | None = None) -> None:
        self.replay_env = replay_env

    def build(self, tree: Path, out: Path) -> Path:
        for old in out.glob("*.whl"):
            old.unlink()
        _run(
            ["uv", "build", "--wheel", "--out-dir", str(out), str(tree)],
            BUILD_TIMEOUT_S,
            "building the wheel",
            env=self.replay_env,
        )
        wheels = sorted(out.glob("*.whl"))
        if len(wheels) != 1:
            raise CandidateBuildFailed(f"uv build left {len(wheels)} wheels in {out}, not one")
        return wheels[0]

    def release_of(self, wheel: Path) -> str:
        package, smoke = (TABLES_PACKAGE, TABLES_SMOKE) if is_tables_wheel(wheel) else ("webrouter", SMOKE)
        command = ["uv", "run", "--no-project", "--isolated", "--with", f"{package} @ {wheel.resolve().as_uri()}"]
        if self.replay_env is None:
            command += ["python", "-c", smoke]
        else:
            # The isolated wheel environment does not have WebBench installed. Load the same standard-library
            # guard as the planner, by absolute path, before importing the candidate package.
            guarded = "import runpy, sys\nrunpy.run_path(sys.argv[1])['block_network']()\n" + smoke
            command += ["python", "-I", "-c", guarded, str(Path(__file__).with_name("replay_worker.py").resolve())]
        lines = (
            _run(command, SMOKE_TIMEOUT_S, "the smoke check of the built WebRouter", env=self.replay_env)
            .strip()
            .splitlines()
        )
        return lines[-1] if lines else ""
