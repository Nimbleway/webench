"""What ``validate`` refuses before anything is asked: an ``--out`` inside the candidate's checkout, over a user's own
hidden files or where no folder can be made, and a ``release.toml`` that is there but can't be read. A near miss of a
threshold never prints as the threshold itself."""

from pathlib import Path

import pytest

from tests.test_validation_commands import plan_of, request
from tests.test_validation_release import make_root
from webench.errors import CandidateCheckoutMismatch, NotARunFolder, UnreadableRelease
from webench.validation.gate import decimal, percent


@pytest.fixture
def root(tmp_path: Path) -> Path:
    return make_root(tmp_path)


def test_out_inside_the_candidate_checkout_is_refused(root: Path) -> None:
    with pytest.raises(CandidateCheckoutMismatch, match="--out"):
        plan_of(root, request(root, out=root / "webrouter" / "validation"))


@pytest.mark.parametrize("name", [".env", ".git"])
def test_out_holding_a_users_hidden_file_is_refused(root: Path, name: str) -> None:
    out = root / "runs" / "mine"
    out.mkdir(parents=True)
    (out / name).write_text("KEY=value\n")
    with pytest.raises(NotARunFolder):
        plan_of(root, request(root, out=out))


def test_out_under_a_file_is_refused(root: Path) -> None:
    with pytest.raises(NotARunFolder, match="not a directory"):
        plan_of(root, request(root, out=root / "release.toml" / "validation"))


def test_out_under_an_unwritable_folder_is_refused(root: Path) -> None:
    locked = root / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        with pytest.raises(NotARunFolder, match="writable"):
            plan_of(root, request(root, out=locked / "validation"))
    finally:
        locked.chmod(0o700)


def test_a_dangling_release_toml_is_refused_not_read_as_defaults(root: Path) -> None:
    (root / "release.toml").unlink()
    (root / "release.toml").symlink_to(root / "moved.toml")
    with pytest.raises(UnreadableRelease):
        plan_of(root, request(root, max_usd=5.0))


def test_a_release_toml_that_is_a_folder_is_refused(root: Path) -> None:
    (root / "release.toml").unlink()
    (root / "release.toml").mkdir()
    with pytest.raises(UnreadableRelease, match="a directory"):
        plan_of(root, request(root, max_usd=5.0))


@pytest.mark.parametrize(
    ("share", "text"), [(0.75, "75%"), (0.955, "95.5%"), (189 / 199, "94.9749%"), (0.9999, "99.99%")]
)
def test_percent_never_rounds_onto_a_threshold(share: float, text: str) -> None:
    assert percent(share) == text


@pytest.mark.parametrize(
    ("value", "places", "text"), [(1.1, 2, "1.10"), (1.104, 2, "1.104"), (0.0001, 2, "0.0001"), (-5.25, 1, "-5.25")]
)
def test_decimal_keeps_its_places_unless_they_would_round(value: float, places: int, text: str) -> None:
    assert decimal(value, places) == text
