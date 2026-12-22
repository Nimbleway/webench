"""The baseline WebRouter's source from PyPI: the release's sdist, checked against the sha256 PyPI publishes.

The verified sdist is unpacked privately. Its completed source tree is published once at the sdist's digest,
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
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from webench.errors import BaselineUnavailable
from webench.hashing import sha256_hex
from webench.validation.candidate_build import DATA_DIR, Baseline

PACKAGE = "webrouter"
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


class PyPI:
    """``candidate_build.BaselineSource`` over PyPI's JSON API; ``get`` fetches a URL's bytes."""

    def __init__(self, index: str = INDEX, package: str = PACKAGE, get: Callable[[str], bytes] = _get) -> None:
        self.index = index
        self.package = package
        self.get = get

    def _json(self, url: str) -> dict[str, Any]:
        try:
            data: dict[str, Any] = json.loads(self.get(url))
        except ValueError as error:
            raise BaselineUnavailable(f"{url}: PyPI's answer isn't JSON") from error
        return data

    def latest(self) -> str:
        return str(self._json(f"{self.index}/{self.package}/json")["info"]["version"])

    def _sdist(self, version: str) -> dict[str, Any]:
        files = self._json(f"{self.index}/{self.package}/{version}/json")["urls"]
        if not (sdists := [file for file in files if file.get("packagetype") == "sdist"]):
            raise BaselineUnavailable(f"{self.package} {version} has no sdist on PyPI, so no source to build from")
        sdist: dict[str, Any] = sdists[0]
        return sdist

    def fetch(self, version: str, cache: Path) -> Baseline:
        sdist = self._sdist(version)
        sha256 = str(sdist["digests"]["sha256"])
        if not re.fullmatch(r"[0-9a-f]{64}", sha256):
            raise BaselineUnavailable(f"{self.package} {version}: invalid published sha256")
        folder = cache / version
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
                roots = [path for path in unpacked.iterdir() if path.is_dir() and (path / DATA_DIR).is_dir()]
                if len(roots) != 1 or roots[0].is_symlink():
                    raise BaselineUnavailable(f"{filename} has no unique {DATA_DIR.as_posix()}: not a WebRouter source")
                try:
                    roots[0].rename(tree)
                except OSError as error:
                    if error.errno not in (errno.EEXIST, errno.ENOTEMPTY) or not tree.is_dir():
                        raise
        return Baseline(version=version, sdist_sha256=sha256, tree=tree)
