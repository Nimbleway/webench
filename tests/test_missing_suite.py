"""A suite that isn't there: what its readers, `webench run` and `webench datasets` say. No network, no keys."""

import shutil
from collections.abc import Callable
from pathlib import Path

import pytest

import webench.storage  # noqa: F401  webench.datasets and webench.storage import each other: storage first
from tests.test_cli import ENV, ROOT, FakeApi, fake, v3  # noqa: F401  (fake is a fixture)
from webench.cli import __main__ as cli
from webench.cli import env
from webench.datasets import load_labels, load_suite
from webench.errors import WebenchError

Capsys = pytest.CaptureFixture[str]
Refusal = Callable[[str, Path, Capsys], str]


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A repo root with vendor configs and no suite."""
    monkeypatch.setattr(env, "run_env", lambda root: dict(ENV))  # never the developer's own key files
    (tmp_path / "data_sets" / "suites").mkdir(parents=True)
    shutil.copy(ROOT / "vendor_configs.toml", tmp_path / "vendor_configs.toml")
    return tmp_path


def _load_suite_refusal(suite: str, root: Path, capsys: Capsys) -> str:
    with pytest.raises(WebenchError) as refused:
        load_suite(suite, root / "data_sets", root / "cache")
    return str(refused.value)


def _load_labels_refusal(suite: str, root: Path, capsys: Capsys) -> str:
    with pytest.raises(WebenchError) as refused:
        load_labels(suite, root / "data_sets")
    return str(refused.value)


def _cli_refusal(suite: str, root: Path, capsys: Capsys) -> str:
    assert cli.run(["run", "search", "--suite", suite, "--dry-run"], root=root) == 2
    return capsys.readouterr().err


@pytest.mark.parametrize("suite", ["nope", "v9-ghost", "{root}/gone.toml"])
@pytest.mark.parametrize("refusal", [_load_suite_refusal, _load_labels_refusal, _cli_refusal])
def test_a_missing_suite_is_refused_saying_what_to_give_instead(
    root: Path, capsys: Capsys, refusal: Refusal, suite: str
) -> None:
    suite = suite.format(root=root)
    message = refusal(suite, root, capsys)
    assert "doesn't exist" in message
    assert suite in message
    assert "webench datasets" in message
    assert "dataset folder" in message
    assert "fix the TOML" not in message
    assert "[Errno" not in message


@pytest.mark.parametrize("suite", ["broken", "{root}/data_sets/suites/broken.toml"])
@pytest.mark.parametrize("refusal", [_load_suite_refusal, _load_labels_refusal, _cli_refusal])
def test_an_invalid_suite_toml_is_still_refused_with_fix_the_toml(
    root: Path, capsys: Capsys, refusal: Refusal, suite: str
) -> None:
    (root / "data_sets" / "suites" / "broken.toml").write_text("files = [\n")
    message = refusal(suite.format(root=root), root, capsys)
    assert "fix the TOML" in message
    assert "broken" in message
    assert "doesn't exist" not in message


def test_datasets_points_at_a_dataset_folder_only_when_there_is_no_suite(
    fake: FakeApi,  # noqa: F811
    monkeypatch: pytest.MonkeyPatch,
    capsys: Capsys,
) -> None:
    assert v3("datasets") == 0
    (row,) = capsys.readouterr().out.splitlines()
    assert "v2-research" in row
    assert "--suite" not in row

    monkeypatch.setattr(fake, "suites", lambda root: [])
    assert v3("datasets") == 0
    out = capsys.readouterr().out
    assert "no suite" in out.lower()
    assert "--suite" in out
    assert "dataset folder" in out
