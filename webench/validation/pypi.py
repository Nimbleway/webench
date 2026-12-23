"""The baseline WebRouter's source from PyPI: the release's sdist, checked against the sha256 PyPI publishes.

A release up to 0.19 ships its data-driven tables inside ``web_router``, so its own sdist is the baseline. A later
release moved them into the ``webrouter-data-driven`` package and requires it (``PKG-INFO``'s ``Requires-Dist``): the
baseline is then that package's sdist, at the version the requirement pins, or for a range the newest final,
non-yanked release on PyPI it allows (the one a fresh install of that WebRouter resolves to today).

Each verified sdist is unpacked privately. Its completed source tree is published once at the sdist's digest,
so a concurrent fetch never changes the files another build is reading.
"""

import errno
import io
import json
import re
import tarfile
import urllib.error
import urllib.request
from collections.abc import Callable
from email.parser import BytesHeaderParser
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from packaging.specifiers import InvalidSpecifier, SpecifierSet
from packaging.version import InvalidVersion, Version

from webench.errors import BaselineUnavailable
from webench.hashing import sha256_hex
from webench.models import Record
from webench.validation.candidate_build import (
    DATA_DIR,
    MANIFEST,
    RELEASE_VERSION,
    TABLES_PACKAGE,
    WEBROUTER_PACKAGE,
    Baseline,
)

_PIN = re.compile(
    r"\s*webrouter[-_.]data[-_.]driven(?![-_.A-Za-z0-9])\s*(\[[^\]]*\])?\s*(?P<spec>[^;]*)(;.*)?", re.IGNORECASE
)
INDEX = "https://pypi.org/pypi"
TIMEOUT_S = 60


def _get(url: str) -> bytes:
    try:
        with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:  # noqa: S310 (a fixed https URL)
            body: bytes = response.read()
            return body
    except urllib.error.HTTPError as error:
        raise BaselineUnavailable(f"{url}: PyPI answered {error.code}; check the version") from error
    except (urllib.error.URLError, TimeoutError) as error:
        raise BaselineUnavailable(f"{url}: PyPI didn't answer ({error}); check your network") from error


class UnpackedSdist(Record):
    """A verified sdist, unpacked: ``tree`` is its project folder."""

    sha256: str
    tree: Path


def tables_requirement(tree: Path, version: str) -> SpecifierSet | None:
    """The ``webrouter-data-driven`` versions a WebRouter sdist allows, read from its ``PKG-INFO`` (the metadata an
    install resolves); None when it requires no such package. BaselineUnavailable when the specifier can't be read."""
    try:
        with (tree / "PKG-INFO").open("rb") as metadata:
            requirements = BytesHeaderParser().parse(metadata).get_all("Requires-Dist") or []
    except OSError as error:
        raise BaselineUnavailable(f"{WEBROUTER_PACKAGE} {version}'s sdist has no readable PKG-INFO") from error
    for requirement in requirements:
        if (match := _PIN.fullmatch(str(requirement))) is None:
            continue
        spec = match["spec"].strip().strip("()")
        try:
            return SpecifierSet(spec)
        except InvalidSpecifier as error:
            raise BaselineUnavailable(
                f"{WEBROUTER_PACKAGE} {version} requires {TABLES_PACKAGE} with an unreadable version: {spec!r}"
            ) from error
    return None


def _exact(spec: SpecifierSet) -> str | None:
    """The one version an ``==X`` specifier pins, else None."""
    [*specifiers] = spec
    if len(specifiers) == 1 and specifiers[0].operator == "==" and RELEASE_VERSION.fullmatch(specifiers[0].version):
        return specifiers[0].version
    return None


class PyPI:
    """``candidate_build.BaselineSource`` over PyPI's JSON API; ``get`` fetches a URL's bytes."""

    def __init__(self, index: str = INDEX, get: Callable[[str], bytes] = _get) -> None:
        self.index = index
        self.get = get

    def _json(self, url: str) -> dict[str, Any]:
        try:
            data: dict[str, Any] = json.loads(self.get(url))
        except ValueError as error:
            raise BaselineUnavailable(f"{url}: PyPI's answer isn't JSON") from error
        return data

    def latest(self) -> str:
        return str(self._json(f"{self.index}/{WEBROUTER_PACKAGE}/json")["info"]["version"])

    def tables_version(self, spec: SpecifierSet, version: str) -> str:
        """The ``webrouter-data-driven`` version WebRouter ``version``'s ``spec`` resolves to: the version an ``==``
        pin names, else the newest final, non-yanked release on PyPI the range allows."""
        if (pinned := _exact(spec)) is not None:
            return pinned
        published: dict[Version, str] = {}
        for name, files in self._json(f"{self.index}/{TABLES_PACKAGE}/json").get("releases", {}).items():
            try:
                parsed = Version(name)
            except InvalidVersion:
                continue
            if files and not all(file.get("yanked") for file in files):
                published[parsed] = name
        if not (allowed := sorted(spec.filter(published))):
            raise BaselineUnavailable(
                f"{WEBROUTER_PACKAGE} {version} requires {TABLES_PACKAGE}{spec}, "
                "which allows no published final release"
            )
        return published[allowed[-1]]

    def _sdist(self, package: str, version: str) -> dict[str, Any]:
        files = self._json(f"{self.index}/{package}/{version}/json")["urls"]
        if not (sdists := [file for file in files if file.get("packagetype") == "sdist"]):
            raise BaselineUnavailable(f"{package} {version} has no sdist on PyPI, so no source to build from")
        sdist: dict[str, Any] = sdists[0]
        return sdist

    def _source(self, project: str, version: str, folder: Path) -> UnpackedSdist:
        """``project`` ``version``'s sdist, checked against its published sha256 and unpacked once under
        ``folder``."""
        sdist = self._sdist(project, version)
        sha256 = str(sdist["digests"]["sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise BaselineUnavailable(f"{project} {version}: invalid published sha256")
        tree = folder / sha256
        if not tree.is_dir():
            filename = str(sdist["filename"])
            data = self.get(str(sdist["url"]))
            if sha256_hex(data) != sha256:
                raise BaselineUnavailable(f"{filename}: its sha256 isn't the one PyPI publishes; not used")
            folder.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix=".extract-", dir=folder) as temp:
                unpacked = Path(temp)
                try:
                    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
                        archive.extractall(unpacked, filter="data")
                except (tarfile.TarError, OSError, EOFError) as error:
                    raise BaselineUnavailable(f"{filename}: cannot extract the sdist") from error
                roots = list(unpacked.iterdir())
                if len(roots) != 1 or roots[0].is_symlink() or not roots[0].is_dir():
                    raise BaselineUnavailable(f"{filename} isn't one project folder: not a {project} source")
                try:
                    roots[0].rename(tree)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not tree.is_dir():
                        raise
        return UnpackedSdist(sha256=sha256, tree=tree)

    def fetch(self, version: str, cache: Path) -> Baseline:
        own = self._source(WEBROUTER_PACKAGE, version, cache / version)
        if (own.tree / DATA_DIR / MANIFEST).is_file():
            return Baseline(
                version=version,
                sdist_sha256=own.sha256,
                tree=own.tree,
                package=WEBROUTER_PACKAGE,
                sdist_version=version,
            )
        if (spec := tables_requirement(own.tree, version)) is None:
            raise BaselineUnavailable(
                f"{WEBROUTER_PACKAGE} {version} ships no {(DATA_DIR / MANIFEST).as_posix()} and pins no "
                f"{TABLES_PACKAGE}: no data-driven tables to build from"
            )
        pinned = self.tables_version(spec, version)
        tables = self._source(TABLES_PACKAGE, pinned, cache / TABLES_PACKAGE / pinned)
        return Baseline(
            version=version, sdist_sha256=tables.sha256, tree=tables.tree, package=TABLES_PACKAGE, sdist_version=pinned
        )
