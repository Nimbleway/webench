"""What ``webench release run`` does with an error nobody planned for, a missing settings file and a damaged result."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from botocore.exceptions import ClientError  # type: ignore[import-untyped]
from pydantic_settings import get_subcommand

from tests.release_run_fakes import PAIRS, attempt, make_root, written
from tests.release_run_targets_fakes import RESULTS, FullBaseline, StoredOutside, boards_of, make_full_root, planned
from tests.storage_fakes import MemoryStore
from tests.test_release_run_cli import ENV, SECRET, ReleaseApi, release_run
from tests.test_release_run_upload import BUILT, PILOTED, RECORDS, assert_finished_upload
from webench import api as real_api
from webench.built_from import BUILT_FROM_FILE
from webench.cli import commands
from webench.cli.settings import Webench
from webench.errors import InvalidVendorConfigs

dry_run_or_not = pytest.mark.parametrize("dry_run", [(), ("--dry-run",)], ids=["run", "dry-run"])


@pytest.fixture
def root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.chdir(tmp_path)
    return make_root(tmp_path)


class LiveApi:
    """``webench.api`` whose release run is the real one, in ``outside``."""

    def __init__(self, outside: StoredOutside) -> None:
        self.outside = outside

    def __getattr__(self, name: str) -> Any:
        return getattr(real_api, name)

    def release_run(self, root: Path, request: Any, env: dict[str, str]) -> real_api.ReleaseRunOutcome:
        return real_api.release_run(root, request, env, self.outside.runtime())


class ExpiredCredentials(MemoryStore):
    """A MemoryStore that refuses every put with S3's ExpiredToken, quoting a key."""

    def put(self, bucket: str, key: str, data: bytes) -> None:
        said = {"Code": "ExpiredToken", "Message": f"the token {SECRET} has expired"}
        raise ClientError({"Error": said}, "PutObject")


def interrupted(*_: Any) -> None:
    raise KeyboardInterrupt


def fell_over(*_: Any) -> None:
    raise RuntimeError("the suites fell over")


@dry_run_or_not
@pytest.mark.parametrize(
    "error",
    [
        RuntimeError(f"worker pool fell over with key {SECRET}"),
        OSError(28, f"worker pool fell over with key {SECRET}"),
        ValueError(f"worker pool fell over with key {SECRET}"),
    ],
    ids=["runtime-error", "os-error", "value-error"],
)
def test_an_unexpected_error_exits_2_with_its_message_and_a_key_in_it_redacted(
    root: Path, capsys: pytest.CaptureFixture[str], error: Exception, dry_run: tuple[str, ...]
) -> None:
    fake = ReleaseApi()
    fake.error = error
    assert release_run(fake, root, *dry_run) == 2
    printed = capsys.readouterr()
    assert "worker pool fell over with key" in printed.err and SECRET not in printed.out + printed.err


def test_a_passed_run_whose_upload_s3_refused_exits_2_and_keeps_its_result(
    root: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    outside = StoredOutside(store=ExpiredCredentials())
    assert release_run(LiveApi(outside), root, "--results", RESULTS, "--built-from", BUILT_FROM_FILE) == 2  # type: ignore[arg-type]
    printed = capsys.readouterr()
    assert "ExpiredToken" in printed.err and SECRET not in printed.out + printed.err
    assert len(outside.asked()) == PAIRS
    assert written(root, "release_result.json")["result"] == "passed"


@dry_run_or_not
def test_an_interrupt_is_not_swallowed(root: Path, monkeypatch: pytest.MonkeyPatch, dry_run: tuple[str, ...]) -> None:
    fake = ReleaseApi()
    monkeypatch.setattr(fake, "plan_release_run" if dry_run else "release_run", interrupted)
    with pytest.raises(KeyboardInterrupt):
        release_run(fake, root, *dry_run)


def test_another_commands_unexpected_error_still_reaches_the_caller(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = ReleaseApi()
    monkeypatch.setattr(fake, "suites", fell_over, raising=False)
    with pytest.raises(RuntimeError, match="the suites fell over"):
        commands.dispatch(get_subcommand(Webench(_cli_parse_args=["datasets"])), root, dict(ENV), api=fake)


@pytest.mark.parametrize("act", [attempt, planned], ids=["run", "plan"])
def test_boards_without_a_vendor_configs_file_are_refused_before_the_folder_is_created(
    tmp_path: Path, act: Callable[..., Any]
) -> None:
    root = make_full_root(tmp_path)
    (root / "vendor_configs.toml").unlink()
    with pytest.raises(InvalidVendorConfigs, match=r"vendor_configs\.toml"):
        act(root, StoredOutside(baseline=FullBaseline()), boards=boards_of(root))
    assert not (root / "out").exists()


@pytest.mark.parametrize("results", [None, RESULTS], ids=["kept-local", "uploaded"])
@pytest.mark.parametrize("damaged", [b'{"schema_version": 1, "resu', b"\xff\xfe{}"], ids=["broken-json", "not-utf-8"])
@pytest.mark.parametrize(("first_cap", "first_verdict"), [(None, "passed"), (0.10, "incomplete")])
def test_an_unreadable_result_is_written_again_without_asking_an_answered_question(
    root: Path, first_cap: float | None, first_verdict: str, damaged: bytes, results: str | None
) -> None:
    store = MemoryStore()
    first = StoredOutside(store=store)
    assert attempt(root, first, results=results, max_usd=first_cap).result.result == first_verdict
    (root / "out" / "release_result.json").write_bytes(damaged)

    second = StoredOutside(store=store)
    outcome = attempt(root, second, results=results)

    assert outcome.exit_code == 0
    result = written(root, "release_result.json")
    assert (result["result"], result["lost"], result["not_asked"]) == ("passed", 0, 0)
    assert not set(first.asked()) & set(second.asked())
    assert len(first.asked()) + len(second.asked()) == PAIRS
    if results:
        assert_finished_upload(root, second.uploaded(), RECORDS | BUILT | PILOTED)
        assert json.loads(second.uploaded()["release_result.json"]) == result
