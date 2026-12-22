"""The baseline's tables in either layout a WebRouter release can have: inside ``web_router`` (up to 0.19), or in the
``webrouter-data-driven`` package the release pins (later releases)."""

import io
import json
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from tests.validation_fakes import GOLDEN_TABLE, SHIPPED, FakeBaseline, FakeWheels, candidate_folder, ports
from webench.errors import BaselineUnavailable
from webench.hashing import sha256_hex
from webench.validation import replay_worker, wheels
from webench.validation.candidate_build import BUILT, DATA_DIR, TABLES_DATA_DIR, TABLES_PACKAGE, build_candidate
from webench.validation.environments import build_args
from webench.validation.pypi import PyPI

REPO = Path(__file__).resolve().parents[1]
TABLES_SRC = REPO / "webrouter_data_driven" / "src"
TABLE_FILES = ("manifest.json", "tool_table.json")


def _tar(root: str, files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def _tables(folder: Path) -> dict[str, bytes]:
    return {f"{folder.as_posix()}/{name}": (SHIPPED / name).read_bytes() for name in TABLE_FILES}


def _pyproject(*dependencies: str) -> bytes:
    return f"[project]\nname = 'webrouter'\ndependencies = {json.dumps(list(dependencies))}\n".encode()


def old_webrouter() -> bytes:
    """A WebRouter sdist up to 0.19: the tables inside ``web_router``."""
    return _tar("webrouter-0.19.0", {"pyproject.toml": _pyproject("httpx>=0.27"), **_tables(DATA_DIR)})


def new_webrouter(pin: str = "webrouter-data-driven==0.2.0") -> bytes:
    """A WebRouter sdist from 0.20, as webrouter main builds it: no tables, a pin on the package that ships them."""
    return _tar("webrouter-0.20.0", {"pyproject.toml": _pyproject("httpx>=0.27", pin), "src/web_router/x.py": b""})


def tables_sdist() -> bytes:
    pyproject = b"[project]\nname = 'webrouter-data-driven'\nversion = '0.2.0'\n"
    return _tar("webrouter_data_driven-0.2.0", {"pyproject.toml": pyproject, **_tables(TABLES_DATA_DIR)})


class FakeIndex:
    """PyPI's JSON API and files for several packages, from memory: ``sdists`` by (package, version)."""

    def __init__(self, sdists: dict[tuple[str, str], bytes]) -> None:
        self.sdists = sdists
        self.urls: list[str] = []

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        for (package, version), body in self.sdists.items():
            if url.endswith(f"/{package}/{version}/json"):
                file = {"packagetype": "sdist", "filename": f"{package}-{version}.tar.gz", "url": f"files/{package}"}
                return json.dumps({"urls": [{**file, "digests": {"sha256": sha256_hex(body)}}]}).encode()
            if url == f"files/{package}":
                return body
        raise BaselineUnavailable(f"{url}: PyPI answered 404")


def test_an_old_release_is_its_own_baseline(tmp_path: Path) -> None:
    body = old_webrouter()
    baseline = PyPI(get=FakeIndex({("webrouter", "0.19.0"): body})).fetch("0.19.0", tmp_path)
    assert (baseline.package, baseline.sdist_sha256) == ("webrouter", sha256_hex(body))
    assert baseline.data == baseline.tree / DATA_DIR
    assert baseline.release == json.loads((SHIPPED / "manifest.json").read_bytes())["version"]


def test_a_release_that_pins_webrouter_data_driven_is_built_from_that_packages_sdist(tmp_path: Path) -> None:
    tables = tables_sdist()
    index = FakeIndex({("webrouter", "0.20.0"): new_webrouter(), (TABLES_PACKAGE, "0.2.0"): tables})
    baseline = PyPI(get=index).fetch("0.20.0", tmp_path)
    assert (baseline.version, baseline.package, baseline.sdist_sha256) == ("0.20.0", TABLES_PACKAGE, sha256_hex(tables))
    assert baseline.data == baseline.tree / TABLES_DATA_DIR
    assert baseline.release == json.loads((SHIPPED / "manifest.json").read_bytes())["version"]
    assert f"/{TABLES_PACKAGE}/0.2.0/json" in index.urls[-2]
    assert PyPI(get=index).fetch("0.20.0", tmp_path) == baseline


@pytest.mark.parametrize(
    ("pin", "why"), [("webrouter-data-driven>=0.2", "one version"), ("webrouter-data-driven==0.3.0", "404")]
)
def test_a_pin_that_names_no_published_version_is_refused(tmp_path: Path, pin: str, why: str) -> None:
    index = FakeIndex({("webrouter", "0.20.0"): new_webrouter(pin), (TABLES_PACKAGE, "0.2.0"): tables_sdist()})
    with pytest.raises(BaselineUnavailable, match=why):
        PyPI(get=index).fetch("0.20.0", tmp_path)


def test_a_release_with_no_tables_and_no_pin_is_refused(tmp_path: Path) -> None:
    body = _tar("webrouter-0.20.0", {"pyproject.toml": _pyproject("httpx>=0.27")})
    with pytest.raises(BaselineUnavailable, match=f"pins no {TABLES_PACKAGE}"):
        PyPI(get=FakeIndex({("webrouter", "0.20.0"): body})).fetch("0.20.0", tmp_path)


def test_a_candidate_over_the_package_baseline_replaces_the_packages_tables(tmp_path: Path) -> None:
    fakes = FakeWheels()
    baseline = FakeBaseline(package=TABLES_PACKAGE).fetch("0.20.0", tmp_path / "baseline")
    built = build_candidate(
        str(candidate_folder(tmp_path / "candidate")),
        baseline,
        cache=tmp_path / "cache",
        allow_identical=False,
        ports=ports(wheels=fakes),
    )
    assert fakes.last_tree()["tool_table.json"] == GOLDEN_TABLE.read_bytes()
    assert built.wheel.name.startswith("webrouter_data_driven-")
    assert json.loads(fakes.last_tree()["manifest.json"])["version"] == built.build.candidate_release


def test_a_package_wheel_installs_beside_its_baseline_release(tmp_path: Path) -> None:
    wheel = tmp_path / "webrouter_data_driven-0.2.0-py3-none-any.whl"
    wheel.write_bytes(b"")
    assert build_args("c", f"{BUILT}0.20.0+abc123", wheel=wheel) == [
        *("--with", "webrouter[all]==0.20.0"),
        *("--with", f"{TABLES_PACKAGE} @ {wheel.resolve().as_uri()}"),
    ]
    old = tmp_path / "webrouter-0.19.0-py3-none-any.whl"
    old.write_bytes(b"")
    assert build_args("c", f"{BUILT}0.19.0+abc123", wheel=old) == ["--with", f"webrouter[all] @ {old.as_uri()}"]


def test_a_package_wheels_smoke_check_installs_and_loads_that_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], *_: object, **__: object) -> str:
        commands.append(command)
        return "0.2.0\n"

    monkeypatch.setattr(wheels, "_run", run)
    wheels.UvWheels().release_of(tmp_path / "webrouter_data_driven-0.2.0-py3-none-any.whl")
    [command] = commands
    assert command[command.index("--with") + 1].startswith(f"{TABLES_PACKAGE} @ ")
    assert command[-1] == wheels.TABLES_SMOKE


def test_the_package_smoke_reports_the_release_its_tables_name() -> None:
    done = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {str(TABLES_SRC)!r})\n{wheels.TABLES_SMOKE}"],
        capture_output=True,
        text=True,
        check=True,
    )
    manifest = json.loads((TABLES_SRC / "webrouter_data_driven" / "data" / "manifest.json").read_bytes())
    assert done.stdout.strip() == manifest["version"]


def test_the_replay_reads_the_packages_tables_when_web_router_ships_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    web_router = tmp_path / "web_router"
    web_router.mkdir()
    monkeypatch.syspath_prepend(str(TABLES_SRC))
    monkeypatch.delitem(sys.modules, "webrouter_data_driven", raising=False)
    plugin = replay_worker.tables_package(web_router)
    assert plugin == TABLES_SRC / "webrouter_data_driven"
    (web_router / replay_worker.DATA).mkdir(parents=True)
    (web_router / replay_worker.DATA / "manifest.json").write_text("{}")
    assert replay_worker.tables_package(web_router) is None
    assert replay_worker.build_sha256([web_router]) == replay_worker.package_sha256(web_router)
    assert replay_worker.build_sha256([web_router, plugin]) != replay_worker.package_sha256(web_router)
