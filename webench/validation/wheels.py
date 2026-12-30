"""Building the candidate WebRouter's wheel with ``uv build``, and smoke-checking it in a throwaway environment.

The smoke check installs the wheel alone, loads the tables named by the data-driven router's release as the router does
(each file checked against the manifest's sha256), and prints the release it reports. A bad table fails here,
before anything is paid for. A WebRouter wheel loads them from ``web_router``; a ``webrouter-data-driven`` wheel, which
needs nothing beyond the standard library, from ``webrouter_data_driven``.
"""

import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType

from webench.errors import CandidateBuildFailed
from webench.validation.candidate_build import TABLES_PACKAGE, WEBROUTER_PACKAGE, Package
from webench.vendors.keys import without_keys

BUILD_TIMEOUT_S = 600
SMOKE_TIMEOUT_S = 600
OUTPUT_CHARS = 400  # of a failed command's output, in the error
SMOKE = """\
{manifest}
from {module}.providers import shipped_providers
from {module}.table import shipped_table

shipped_providers()
if "stage2" in manifest:
    from {module}.stage2 import shipped_stage2
    shipped_stage2()
if "method_table" in manifest:
    from {module}.methods import shipped_methods
    shipped_methods()
print(shipped_table().version)
"""
SMOKES = MappingProxyType(  # by the package the wheel is a build of
    {
        WEBROUTER_PACKAGE: SMOKE.format(
            module="web_router.routing.data_driven",
            manifest="import json\nfrom importlib.resources import files\n\n"
            'manifest = json.loads((files("web_router") / "data/data_driven/manifest.json").read_bytes())',
        ),
        TABLES_PACKAGE: SMOKE.format(
            module="webrouter_data_driven",
            manifest='from webrouter_data_driven.table import read_release\n\nmanifest = read_release("manifest.json")',
        ),
    }
)


def _run(command: list[str], timeout_s: int, what: str, *, env: Mapping[str, str] | None = None) -> str:
    """``command``'s stdout, run in ``env``, else in this process's environment without its keys: a build runs the
    code of packages it downloads."""
    given = without_keys(os.environ) if env is None else env
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False, timeout=timeout_s, env=given)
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

    def release_of(self, wheel: Path, package: Package) -> str:
        smoke = SMOKES[package]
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
