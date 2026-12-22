"""Where the CLI finds the repo and the keys."""

from pathlib import Path

import pytest

from webench.cli.env import parse_env_file, run_env
from webench.cli.paths import NotInRepoError, repo_root

ROOT = Path(__file__).resolve().parents[1]


def test_env_files_fill_in_under_the_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home, root = tmp_path / "home", tmp_path / "repo"
    (home / ".config" / "webrouter").mkdir(parents=True)
    root.mkdir()
    (home / ".config" / "webrouter" / "a.env").write_text("EXA_API_KEY=from-config\nYOU_API_KEY='from-config'\n")
    (root / ".env").write_text('# keys\nexport EXA_API_KEY=from-repo\n\nBRAVE_API_KEY="b"\n')
    monkeypatch.setenv("BRAVE_API_KEY", "from-process")
    for name in ("EXA_API_KEY", "YOU_API_KEY"):  # the developer's own shell may export these
        monkeypatch.delenv(name, raising=False)
    env = run_env(root, home)
    assert env["EXA_API_KEY"] == "from-repo"
    assert env["YOU_API_KEY"] == "from-config"
    assert env["BRAVE_API_KEY"] == "from-process"


def test_parse_skips_comments_and_junk(tmp_path: Path) -> None:
    f = tmp_path / ".env"
    f.write_text("# c\nnot a pair\nA=1=2\n")
    assert parse_env_file(f) == {"A": "1=2"}


def test_repo_root_found_from_inside_and_not_outside(tmp_path: Path) -> None:
    assert repo_root(ROOT / "src" / "webench") == ROOT
    with pytest.raises(NotInRepoError):
        repo_root(tmp_path)
