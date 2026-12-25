"""The agent package runs where webench isn't installed: with the standard library and its own folder only."""

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
MODULES = (
    "webench.agent.loop",
    "webench.agent.web",
    "webench.agent.prompt",
    "webench.agent.served",
    "webench.agent.models",
    "webench.agent.wire",
    "webench.agent.worker",
)
CODE = """
import sys
sys.path.insert(0, {src!r})
import {modules}
others = sorted(
    name for name in sys.modules
    if name.startswith("webench.") and name != "webench.agent" and not name.startswith("webench.agent.")
)
assert not others, others
"""


def test_the_agent_package_needs_no_other_package() -> None:
    """``-S -I`` leaves out site-packages and the environment, so any third-party import fails; and nothing else of
    webench may be loaded, since it won't be there."""
    code = CODE.format(src=str(SRC), modules=", ".join(MODULES))
    done = subprocess.run([sys.executable, "-S", "-I", "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
