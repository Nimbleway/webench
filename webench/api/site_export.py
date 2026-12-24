"""``webench site export``: read the boards, the base site file and vendor_configs.toml; write the site file."""

import json
from collections.abc import Mapping
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from webench.api.setup import read_ids
from webench.config import VendorConfig, load_vendor_configs
from webench.errors import SiteExportRefused
from webench.models import Record, Vertical
from webench.report.board import Board, board_of, load_run, parse_board
from webench.report.site import KeptRow, LeftOff, site_export
from webench.store import RunFolder, atomic_write


class SiteExportRequest(Record):
    boards: dict[Vertical, Path]
    base: Path
    out: Path
    run_date: date
    vendor_configs: Path
    ids: Path | None = None


class SiteExportOutcome(Record):
    out: Path
    left_off: tuple[LeftOff, ...]
    kept: tuple[KeptRow, ...]
    changed: bool


def _read(path: Path) -> bytes:
    try:
        return path.read_bytes()
    except OSError as error:
        raise SiteExportRefused(f"{path}: {error}") from error


def _board(path: Path) -> Board:
    try:
        board = parse_board(_read(path))
    except ValidationError as error:
        raise SiteExportRefused(f"{path}: not a board.json: {error.error_count()} errors") from error
    if not isinstance(board, Board):
        raise SiteExportRefused(f"{path}: board schema_version {board.schema_version}; run `webench board` again")
    return board


def _site_board(tool: Vertical, run_dir: Path, ids: Path | None, configs: Mapping[str, VendorConfig]) -> Board:
    """The board of a run folder over only the site's prompt ids and the configs the site shows, so those configs
    are tiered among themselves and the tool's question count is the site's."""
    if ids is None:
        raise SiteExportRefused(f"--board {tool}={run_dir} is a run folder: give the site's prompt ids with --ids")
    shown = {key for key, config in configs.items() if config.tool == tool and config.site is not None}
    return board_of(load_run(RunFolder(run_dir)), only=read_ids(ids, tool), configs=shown)


def export_site(request: SiteExportRequest) -> SiteExportOutcome:
    """Write ``request.out`` unless it already holds these bytes, so a second run with the same inputs changes no
    file. The file is written whole or not at all. A ``--board`` that is a run folder is boarded here, over
    ``request.ids``; a board.json is read as it is."""
    configs = load_vendor_configs(request.vendor_configs).configs
    boards = {
        tool: _site_board(tool, path, request.ids, configs) if path.is_dir() else _board(path)
        for tool, path in request.boards.items()
    }
    try:
        base = json.loads(_read(request.base))
    except ValueError as error:
        raise SiteExportRefused(f"{request.base}: not JSON: {error}") from error
    export = site_export(base, boards, configs, request.run_date)
    changed = not request.out.is_file() or request.out.read_bytes() != export.content
    if changed:
        atomic_write(request.out, export.content)
    return SiteExportOutcome(out=request.out, left_off=export.left_off, kept=export.kept, changed=changed)
