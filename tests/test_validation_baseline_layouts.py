"""The baseline's tables in either layout a WebRouter release can have: inside ``web_router`` (up to 0.19), or in the
``webrouter-data-driven`` package the release requires (later releases): the version it pins, or the newest release
its range allows."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.validation_fakes import (
    GOLDEN_TABLE,
    SHIPPED,
    FakeBaseline,
    FakePyPI,
    FakeWheels,
    candidate_folder,
    ports,
    sdist_tar,
    shipped_tables,
    webrouter_sdist,
)
from webench.errors import BaselineUnavailable
from webench.hashing import sha256_hex
from webench.validation import replay_worker, wheels
from webench.validation.candidate_build import BUILT, DATA_DIR, TABLES_DATA_DIR, TABLES_PACKAGE, build_candidate
from webench.validation.environments import CandidateInstall, build_args
from webench.validation.pypi import PyPI
from webench.validation.setup import CandidateInputs, sides_of

REPO = Path(__file__).resolve().parents[1]
TABLES_SRC = REPO / "webrouter_data_driven" / "src"
OLD, NEW, TABLES = ("webrouter", "0.19.0"), ("webrouter", "0.20.0"), (TABLES_PACKAGE, "0.2.0")


def _pkg_info(*requirements: str) -> bytes:
    lines = ["Metadata-Version: 2.4", "Name: webrouter", "Version: 0.20.0"]
    return "\n".join([*lines, *(f"Requires-Dist: {requirement}" for requirement in requirements)]).encode() + b"\n"


def new_webrouter(*pins: str, files: dict[str, bytes] | None = None) -> bytes:
    """A WebRouter sdist from 0.20, as webrouter main builds it: no tables, and ``PKG-INFO`` requiring one version of
    the package that ships them."""
    pkg_info = _pkg_info("httpx>=0.27", *(pins or ("webrouter-data-driven==0.2.0",)))
    return sdist_tar("webrouter-0.20.0", {"PKG-INFO": pkg_info, "src/web_router/x.py": b"", **(files or {})})


def tables_sdist(version: str = "0.2.0") -> bytes:
    pyproject = f"[project]\nname = 'webrouter-data-driven'\nversion = '{version}'\n".encode()
    return sdist_tar(
        f"webrouter_data_driven-{version}", {"pyproject.toml": pyproject, **shipped_tables(TABLES_DATA_DIR)}
    )


def published_tables(*versions: str) -> dict[tuple[str, str], bytes]:
    return {(TABLES_PACKAGE, version): tables_sdist(version) for version in versions}


def test_an_old_release_is_its_own_baseline(tmp_path: Path) -> None:
    body = webrouter_sdist("0.19.0")
    baseline = PyPI(get=FakePyPI({OLD: body})).fetch("0.19.0", tmp_path)
    assert (baseline.package, baseline.sdist_version, baseline.sdist_sha256) == (
        "webrouter",
        "0.19.0",
        sha256_hex(body),
    )
    assert baseline.data == baseline.tree / DATA_DIR
    assert baseline.release == json.loads((SHIPPED / "manifest.json").read_bytes())["version"]


def test_a_release_that_pins_webrouter_data_driven_is_built_from_that_packages_sdist(tmp_path: Path) -> None:
    index = FakePyPI({NEW: new_webrouter(), TABLES: tables_sdist()})
    baseline = PyPI(get=index).fetch("0.20.0", tmp_path)
    assert (baseline.version, baseline.package, baseline.sdist_version) == ("0.20.0", TABLES_PACKAGE, "0.2.0")
    assert baseline.sdist_sha256 == index.sha256(*TABLES)
    assert baseline.data == baseline.tree / TABLES_DATA_DIR
    assert baseline.release == json.loads((SHIPPED / "manifest.json").read_bytes())["version"]
    assert PyPI(get=index).fetch("0.20.0", tmp_path) == baseline


def test_a_leftover_tables_folder_without_a_manifest_is_not_the_old_layout(tmp_path: Path) -> None:
    leftover = {f"{DATA_DIR.as_posix()}/README.md": b"moved to webrouter-data-driven"}
    index = FakePyPI({NEW: new_webrouter(files=leftover), TABLES: tables_sdist()})
    assert PyPI(get=index).fetch("0.20.0", tmp_path).package == TABLES_PACKAGE


@pytest.mark.parametrize(
    "pin", ["webrouter-data-driven==0.2.0; python_version >= '3.11'", "webrouter-data-driven==0.2.0; extra == 'all'"]
)
def test_a_pin_with_a_marker_is_still_the_pin(tmp_path: Path, pin: str) -> None:
    index = FakePyPI({NEW: new_webrouter(pin), TABLES: tables_sdist()})
    assert PyPI(get=index).fetch("0.20.0", tmp_path).sdist_version == "0.2.0"


def test_a_package_whose_name_only_starts_with_webrouter_data_driven_is_not_the_pin(tmp_path: Path) -> None:
    pins = ("webrouter-data-driven-extras==1.0", "webrouter-data-driven==0.2.0")
    index = FakePyPI({NEW: new_webrouter(*pins), TABLES: tables_sdist()})
    assert PyPI(get=index).fetch("0.20.0", tmp_path).sdist_version == "0.2.0"


def test_a_pin_that_names_no_published_version_is_refused(tmp_path: Path) -> None:
    index = FakePyPI({NEW: new_webrouter("webrouter-data-driven==0.3.0"), TABLES: tables_sdist()})
    with pytest.raises(BaselineUnavailable, match="404"):
        PyPI(get=index).fetch("0.20.0", tmp_path)


def test_an_exact_pin_never_lists_the_packages_releases(tmp_path: Path) -> None:
    index = FakePyPI({NEW: new_webrouter(), **published_tables("0.2.0", "0.3.0")})
    assert PyPI(get=index).fetch("0.20.0", tmp_path).sdist_version == "0.2.0"
    assert not any(url.endswith(f"/{TABLES_PACKAGE}/json") for url in index.urls)


@pytest.mark.parametrize(
    "pin",
    [
        "webrouter-data-driven>=0.2.0,<1",
        "webrouter-data-driven (>=0.2.0,<1)",
        "webrouter-data-driven>=0.2.0,<1; python_version >= '3.11'",
        "webrouter-data-driven~=0.2",
    ],
)
def test_a_range_is_built_from_the_newest_final_release_it_allows(tmp_path: Path, pin: str) -> None:
    sdists = {NEW: new_webrouter(pin), **published_tables("0.1.0", "0.2.0", "0.3.0", "0.3.5", "0.4.0rc1", "1.0.0")}
    index = FakePyPI(sdists, yanked=frozenset({(TABLES_PACKAGE, "0.3.5")}))
    baseline = PyPI(get=index).fetch("0.20.0", tmp_path)
    assert (baseline.package, baseline.sdist_version) == (TABLES_PACKAGE, "0.3.0")
    assert baseline.sdist_sha256 == index.sha256(TABLES_PACKAGE, "0.3.0")


def test_a_range_that_allows_no_published_final_release_is_refused(tmp_path: Path) -> None:
    sdists = {NEW: new_webrouter("webrouter-data-driven>=0.4,<1"), **published_tables("0.2.0", "0.4.0rc1", "1.0.0")}
    with pytest.raises(BaselineUnavailable, match="allows no published final release"):
        PyPI(get=FakePyPI(sdists)).fetch("0.20.0", tmp_path)


def test_an_unreadable_version_specifier_is_refused(tmp_path: Path) -> None:
    index = FakePyPI({NEW: new_webrouter("webrouter-data-driven>=>0.2"), TABLES: tables_sdist()})
    with pytest.raises(BaselineUnavailable, match="unreadable version"):
        PyPI(get=index).fetch("0.20.0", tmp_path)


def test_a_release_with_no_tables_and_no_pin_is_refused(tmp_path: Path) -> None:
    body = sdist_tar("webrouter-0.20.0", {"PKG-INFO": _pkg_info("httpx>=0.27")})
    with pytest.raises(BaselineUnavailable, match=f"pins no {TABLES_PACKAGE}"):
        PyPI(get=FakePyPI({NEW: body})).fetch("0.20.0", tmp_path)


def test_a_candidate_over_the_package_baseline_replaces_its_tables_and_records_whose_sdist(tmp_path: Path) -> None:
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
    assert json.loads(fakes.last_tree()["manifest.json"])["version"] == built.build.candidate_release
    assert (built.build.baseline_version, built.build.sdist_package) == ("0.20.0", TABLES_PACKAGE)


def test_the_package_candidate_installs_beside_the_baseline_release(tmp_path: Path) -> None:
    request = CandidateInputs(candidate=str(candidate_folder(tmp_path / "candidate")), cache=tmp_path / "cache")
    sides = sides_of(request, ports(baseline=FakeBaseline(latest="0.20.0", package=TABLES_PACKAGE)))
    assert sides.install.beside == sides.base.webrouter == "webrouter[all]==0.20.0"
    assert sides.install.wheel is not None
    assert build_args("c", sides.candidate.webrouter, install=sides.install) == [
        *("--with", "webrouter[all]==0.20.0"),
        *("--with", f"{TABLES_PACKAGE} @ {sides.install.wheel.resolve().as_uri()}"),
    ]
    old = sides_of(request, ports(baseline=FakeBaseline(latest="0.19.0")))
    assert old.install.beside is None and old.install.wheel is not None
    assert build_args("c", f"{BUILT}0.19.0+abc", install=CandidateInstall(wheel=old.install.wheel)) == [
        *("--with", f"webrouter[all] @ {old.install.wheel.resolve().as_uri()}")
    ]


def test_a_package_wheels_smoke_check_installs_and_loads_that_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands: list[list[str]] = []

    def run(command: list[str], *_: object, **__: object) -> str:
        commands.append(command)
        return "0.2.0\n"

    monkeypatch.setattr(wheels, "_run", run)
    wheels.UvWheels().release_of(tmp_path / "webrouter_data_driven-0.2.0-py3-none-any.whl", TABLES_PACKAGE)
    [command] = commands
    assert command[command.index("--with") + 1].startswith(f"{TABLES_PACKAGE} @ ")
    assert command[-1] == wheels.SMOKES[TABLES_PACKAGE]


def test_the_package_smoke_reports_the_release_its_tables_name() -> None:
    script = f"import sys; sys.path.insert(0, {str(TABLES_SRC)!r})\n{wheels.SMOKES[TABLES_PACKAGE]}"
    done = subprocess.run([sys.executable, "-I", "-c", script], capture_output=True, text=True, check=True)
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
    assert replay_worker.build_sha256(web_router, None) == replay_worker.package_sha256(web_router)
    assert replay_worker.build_sha256(web_router, plugin) != replay_worker.package_sha256(web_router)
