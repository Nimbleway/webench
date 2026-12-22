"""Where the repo is: found from the working directory, so the CLI runs from anywhere inside it."""

from pathlib import Path


class NotInRepoError(RuntimeError):
    pass


def repo_root(start: Path | None = None) -> Path:
    """The nearest directory, from ``start`` up, that holds ``data_sets/`` and ``vendor_configs.toml``."""
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "data_sets").is_dir() and (candidate / "vendor_configs.toml").is_file():
            return candidate
    raise NotInRepoError(f"{here} is not inside a WebBench checkout (no data_sets/ and vendor_configs.toml above it)")
