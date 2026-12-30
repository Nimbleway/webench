"""Where a path is, whatever name it is given by."""

from pathlib import Path


def is_within(path: Path, place: Path) -> bool:
    """Whether ``path`` is ``place`` or inside it, by any name: a disk may not tell letter case apart."""
    at = path.resolve()
    return at.is_relative_to(place.resolve()) or (
        place.exists() and any(up.exists() and up.samefile(place) for up in (at, *at.parents))
    )
