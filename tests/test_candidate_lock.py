import fcntl
import os
from pathlib import Path

import pytest

from tests.test_router_build_stage2 import setup
from webench import api
from webench.api.router_build import CandidateDestination, candidate_build


def test_candidate_build_holds_the_directory_lock(tmp_path: Path) -> None:
    request = CandidateDestination(out=tmp_path, release=tmp_path / "release.toml")
    descriptor = os.open(tmp_path, os.O_RDONLY)
    try:
        with candidate_build(request, None), pytest.raises(BlockingIOError):
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


@pytest.mark.parametrize("failure", ["mkdir", "lock"])
@pytest.mark.parametrize("target", ["plan-tools", "plan-depth", "plan-providers"])
def test_setup_failure_invalidates_results_without_copying_unlocked_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str, target: str
) -> None:
    request = setup(tmp_path).model_copy(update={"results": str(tmp_path / "results")})
    out = request.out
    results = tmp_path / "results"
    results.mkdir()
    marker = results / "index.json"
    marker.write_text("previously complete")
    if failure == "mkdir":
        out.touch()
    else:
        out.mkdir()
        (out / "candidate.json").write_text('{"schema_version":2,"artifacts":{},"files":{}}')

        def unavailable(fd: int, flags: int) -> None:
            raise OSError("directory lock unavailable")

        monkeypatch.setattr(fcntl, "flock", unavailable)
    with pytest.raises(OSError):
        if target == "plan-providers":
            api.build_method_table(
                tmp_path,
                api.BuildMethodTableRequest(
                    out=out, results=str(results), release=tmp_path / "release.toml", boards=["unused"]
                ),
            )
        else:
            build = api.build_tool_table if target == "plan-tools" else api.build_stage2
            build(tmp_path, request)
    assert list(results.iterdir()) == []
