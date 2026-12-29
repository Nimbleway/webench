"""Build the method table from judged board files, then record its measured and carried inputs in the candidate."""

from collections.abc import Iterable
from pathlib import Path

from pydantic import Field

from webench.api.layout import VENDOR_CONFIGS_FILE
from webench.api.router_build import CandidateDestination, candidate_build, git_state, web_router_version
from webench.config import parse_vendor_configs, read_vendor_configs_bytes
from webench.errors import ReleaseTargetMissing
from webench.hashing import sha256_hex
from webench.models import Record
from webench.release import parse_release, read_release_bytes
from webench.router.candidate import Artifact, read_candidate, write_candidate
from webench.router.measures import measures, read_board
from webench.router.method_table import METHOD_TABLE_FILE, method_table, previous_table
from webench.storage.objects import ObjectStore

_BOARDS = "boards/"


class BuildMethodTableRequest(CandidateDestination):
    boards: list[str] = Field(min_length=1)
    previous: Path | None = None
    previous_version: str | None = None
    """The WebRouter release ``previous`` comes from, when the caller knows it; the installed one's without one."""


class MethodTableOutcome(Record):
    file: Path
    sha256: str
    measured_rows: int
    carried: dict[str, int]
    first_left_out: tuple[str, ...]
    ignored: list[str]


def board_inputs(sha256s: Iterable[str]) -> dict[str, str]:
    """The boards as the candidate records them among the provider table's inputs, in the order given."""
    return {f"{_BOARDS}{number}/board.json": sha256 for number, sha256 in enumerate(sha256s, 1)}


def is_board_input(name: str) -> bool:
    return name.startswith(_BOARDS)


def build_method_table(
    root: Path, request: BuildMethodTableRequest, store: ObjectStore | None = None
) -> MethodTableOutcome:
    with candidate_build(request, store):
        commit, dirty = git_state(root)
        raw_release = read_release_bytes(request.release)
        release = parse_release(raw_release, request.release).method_table
        if release is None:
            raise ReleaseTargetMissing(str(request.release), "method_table")
        config_path = root / VENDOR_CONFIGS_FILE
        config_data = read_vendor_configs_bytes(config_path)
        configs = parse_vendor_configs(config_data, config_path)
        boards = [read_board(uri, store) for uri in request.boards]
        measured = measures(boards, release, configs)
        previous = previous_table(request.previous)
        built = method_table(release, configs, measured, previous)
        data, carried = built.data, built.carried
        inputs = board_inputs(board.sha256 for board in boards)
        inputs.update({VENDOR_CONFIGS_FILE: sha256_hex(config_data), f"previous/{METHOD_TABLE_FILE}": previous.sha256})
        artifact = Artifact(
            file=METHOD_TABLE_FILE,
            version=release.version,
            trained_at=measured.trained_at,
            inputs=inputs,
            release_sha256=sha256_hex(raw_release),
            web_router_version=web_router_version(),
            webench_commit=commit,
            webench_dirty=dirty,
            scorer_version=measured.scorer,
            measured_rows=len(measured.rows),
            carried=carried,
            carried_from_sha256=previous.sha256,
            carried_arms=built.carried_arms,
            carried_from_version=web_router_version() if request.previous is None else request.previous_version,
        )
        digest = sha256_hex(data)
        write_candidate(
            folder=request.out,
            previous=read_candidate(request.out),
            name="method_table",
            artifact=artifact,
            data=data,
            sha256=digest,
        )
        return MethodTableOutcome(
            file=request.out / METHOD_TABLE_FILE,
            sha256=digest,
            measured_rows=len(measured.rows),
            carried=carried,
            first_left_out=built.first_left_out,
            ignored=measured.ignored,
        )
