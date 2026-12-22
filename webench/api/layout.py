"""Where v3 reads and writes under the repo root: ``vendor_configs.toml``, ``data_sets/`` and ``runs/v3/``."""

from pathlib import Path

from webench import config
from webench.errors import VendorConfigsMissing

VENDOR_CONFIGS_FILE = "vendor_configs.toml"


def runs_dir(root: Path) -> Path:
    """New v3 runs go to ``runs/v3/`` (gitignored)."""
    return root / "runs" / "v3"


def data_sets_dir(root: Path) -> Path:
    return root / "data_sets"


def suites_dir(root: Path) -> Path:
    return data_sets_dir(root) / "suites"


def load_configs(root: Path) -> config.VendorConfigs:
    """The repo's vendor configs; VendorConfigsMissing when the file isn't there."""
    if not (path := root / VENDOR_CONFIGS_FILE).is_file():
        raise VendorConfigsMissing(f"no {VENDOR_CONFIGS_FILE} at {root}: run from the repo root")
    return config.load_vendor_configs(path)
