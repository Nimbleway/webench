"""Reading a settings file into its model: each way the file can't be used reaches the caller's error, naming it."""

from pathlib import Path

import pytest

from webench.models import Record
from webench.toml_files import load_toml_model


class Inner(Record):
    limit: int


class Settings(Record):
    inner: Inner


class SettingsUnusable(Exception):
    pass


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (None, "doesn't exist"),
        (b"\xff", r"not UTF-8 \(byte 0\)"),
        (b"[inner\n", "not valid TOML"),
        (b'[inner]\nlimit = "many"\n', "inner.limit: Input should be a valid integer"),
        (b"[inner]\nlimit = 3\nsurprise = 1\n", "inner.surprise: Extra inputs are not permitted"),
        (b'[inner]\nlimit = 3\n"gpt-5.6" = 1\n', r"inner\.gpt-5\.6: Extra inputs are not permitted"),
    ],
)
def test_a_file_that_cant_be_used_raises_the_callers_error_with_the_reason(
    tmp_path: Path, data: bytes | None, reason: str
) -> None:
    path = tmp_path / "settings.toml"

    with pytest.raises(SettingsUnusable, match=reason):
        load_toml_model(path, Settings, SettingsUnusable, data=data)


def test_a_file_on_disk_is_read_into_its_model(tmp_path: Path) -> None:
    path = tmp_path / "settings.toml"
    path.write_text("[inner]\nlimit = 3\n")

    assert load_toml_model(path, Settings, SettingsUnusable) == Settings(inner=Inner(limit=3))
