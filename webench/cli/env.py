"""Keys: read from the repo's .env and ~/.config/webrouter/*.env, passed to the api, never written out."""

import os
from pathlib import Path

from webench.api.models import WEBROUTER_CACHE_SETTING


def parse_env_file(path: Path) -> dict[str, str]:
    """``KEY=value`` lines; blank lines, comments and ``export`` prefixes allowed; surrounding quotes dropped."""
    values: dict[str, str] = {}
    for raw in path.read_text().splitlines():
        line = raw.strip().removeprefix("export ").strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip("'\"")
    return values


def env_files(root: Path, home: Path | None = None) -> list[Path]:
    """webrouter's ``~/.config/webrouter/*.env`` first, then the repo's ``.env``, which wins on a clash."""
    config = (home or Path.home()) / ".config" / "webrouter"
    return [*sorted(config.glob("*.env")), *[p for p in [root / ".env"] if p.exists()]]


def run_env(root: Path, home: Path | None = None) -> dict[str, str]:
    """The environment a command runs in: this process's, with the key files filled in underneath it. WebRouter's own
    answer cache is left out, so no later export of this environment switches it back on (``api.runtime``)."""
    merged: dict[str, str] = {}
    for path in env_files(root, home):
        merged |= parse_env_file(path)
    merged |= os.environ
    merged.pop(WEBROUTER_CACHE_SETTING, None)
    return merged
