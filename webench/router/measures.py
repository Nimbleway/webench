"""Read each input once and select the release's measured rows across judged test boards."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, date

from pydantic import ValidationError

from webench.config import VendorConfigs
from webench.errors import BoardNotUsable, BoardsOfTwoRuns, BoardsOfTwoScorers, MethodRowsUnmeasured, UnreadableBoard
from webench.hashing import sha256_hex
from webench.metrics import VendorConfigResult
from webench.models import Vertical
from webench.release import MethodTableRelease
from webench.report.board import Board, LegacyBoard, parse_board
from webench.storage.files import read_file
from webench.storage.objects import ObjectStore


@dataclass(frozen=True)
class BoardInput:
    where: str
    sha256: str
    board: Board


def read_board(uri: str, store: ObjectStore | None) -> BoardInput:
    try:
        where, data = read_file(uri, name_in_folder="board.json", store=store)
    except OSError as e:
        raise UnreadableBoard(uri, str(e)) from e
    try:
        board = parse_board(data)
    except ValidationError as e:
        fields = ", ".join(".".join(map(str, err["loc"])) for err in e.errors(include_input=False))
        raise UnreadableBoard(where, f"invalid board fields ({fields})") from e
    if isinstance(board, LegacyBoard):
        why = f"schema {board.schema_version} has no n_prompts or job_requests; regenerate the full-split board.json"
        raise BoardNotUsable(where, why)
    if not isinstance(board, Board):
        raise BoardNotUsable(
            where, f"schema {board.schema_version} lacks explicit scope; regenerate the full-split board.json"
        )
    if board.scope != "full_split":
        raise BoardNotUsable(where, "board covers a label or prompt-ID subset; use the full-split board.json")
    if board.split != "test" or not (board.scorer_version or "").strip():
        raise BoardNotUsable(where, "expected the test split and a scorer_version")
    if board.created_at.utcoffset() is None:
        raise BoardNotUsable(where, "created_at must include a timezone")
    return BoardInput(where, sha256_hex(data), board)


@dataclass(frozen=True)
class Measure:
    quality: float
    cost: float
    latency: float
    arrivals_s: tuple[float | None, ...] | None
    """How many seconds each of its questions took; ``None`` from a board written without them, and for a tool whose
    quality already counts a question never answered as 0."""


def _measure(row: VendorConfigResult, tool: Vertical, total: int, release: MethodTableRelease) -> Measure:
    """The row's measure; ValueError saying what it lacks when the board doesn't measure it fully."""
    if total <= 0:
        raise ValueError(f"missing positive n_prompts for {tool}; regenerate the board")
    if not 0 <= row.n_asked <= total:
        raise ValueError(f"asked {row.n_asked} questions, but the board counts {total} in the split (n_prompts)")
    if row.n_asked / total < release.min_attempted_share:
        raise ValueError(f"attempted {row.n_asked}/{total} questions (need at least {release.min_attempted_share:.0%})")
    if row.dropped:
        raise ValueError("dropped")
    if (
        row.n_asked != row.n_answered + row.n_vendor_error
        or row.n_vendor_error < 0
        or not 0 <= row.n_unscored <= row.n_answered
    ):
        raise ValueError("inconsistent attempted, answered, vendor-error or unscored counts")
    judged = row.n_answered - row.n_unscored
    # The quality is the mean over the judged answers alone, so a few verdicts must not stand for the whole tier.
    if not row.n_answered or judged / row.n_answered < release.min_judged_share:
        raise ValueError(f"judged {judged}/{row.n_answered} answers (need at least {release.min_judged_share:.0%})")
    judged_only = tool in {"search", "research"}
    quality = row.quality_scored if judged_only else row.quality
    if quality is None or row.cost_per_query_usd is None or row.latency is None:
        fields = {"quality": quality, "cost": row.cost_per_query_usd, "latency": row.latency}
        raise ValueError(f"missing {', '.join(name for name, value in fields.items() if value is None)}")
    return Measure(
        quality.mean, round(row.cost_per_query_usd, 5), row.latency.p50_s, row.arrivals_s if judged_only else None
    )


@dataclass(frozen=True)
class Measurements:
    rows: dict[str, Measure]
    scorer: str
    trained_at: date
    ignored: list[str]


def _sent_as_asked(row: VendorConfigResult, board: Board) -> None:
    """ValueError unless ``board`` says every question reached ``arm``'s vendor as its text: a row is a backend at
    a tier, so WebRouter sends it the caller's question and none of a job's instructions or schema."""
    jobs = board.job_requests.get(row.vendor_config_hash)
    if jobs is None and sum(r.vendor_config == row.vendor_config for rows in board.tools.values() for r in rows) == 1:
        jobs = board.job_requests.get(row.vendor_config)
    if jobs is None:
        raise ValueError("the board doesn't record how its questions were sent; regenerate it with `webench board`")
    if jobs:
        raise ValueError(
            f"{jobs} of its questions were sent as jobs (instructions and a schema in the vendor's own fields); "
            "a row runs on the question alone, so measure it on a suite of plain questions"
        )


Entry = tuple[BoardInput, Vertical, VendorConfigResult]
"""A board, one of its tools and a config's result under it."""


def _only_entry(arm: str, entries: Sequence[Entry], configs: VendorConfigs) -> Entry:
    """The one board entry that measures ``arm`` as vendor_configs.toml has it now; ValueError saying why none does."""
    if not entries:
        raise ValueError("missing from every board")
    current = []
    for source, tool, row in entries:
        config = configs.configs.get(row.vendor_config_hash)
        if config is not None and (config.name, config.tool) == (arm, tool):
            current.append((source, tool, row))
    if not current:
        raise ValueError("board config hash or tool differs from vendor_configs.toml")
    if len(current) != 1:
        locations = ", ".join(sorted({source.where for source, _, _ in current}))
        raise ValueError(f"listed twice in {locations}")
    return current[0]


def _check_full_split(tool: Vertical, sources: dict[str, Board]) -> None:
    """Tiers of a tool must measure one run's full split with the same denominator."""
    runs = {where: board.run_hash for where, board in sources.items()}
    for where, run_hash in runs.items():
        if not run_hash.strip():
            raise BoardNotUsable(where, f"missing run_hash for {tool}")
    if len(set(runs.values())) > 1:
        raise BoardsOfTwoRuns(tool, runs)
    first, board = next(iter(sources.items()))
    expected = board.n_prompts[tool]
    for where, other in sources.items():
        if other.n_prompts[tool] != expected:
            raise BoardNotUsable(where, f"{tool} n_prompts is {other.n_prompts[tool]}, but {first} reports {expected}")


def measures(boards: Sequence[BoardInput], release: MethodTableRelease, configs: VendorConfigs) -> Measurements:
    scorers = {}
    for source in boards:
        if source.where in scorers:
            raise BoardNotUsable(source.where, "board source listed twice; supply it once")
        scorers[source.where] = source.board.scorer_version or ""
    if len(set(scorers.values())) != 1:
        raise BoardsOfTwoScorers(scorers)
    by_arm: dict[str, list[Entry]] = defaultdict(list)
    for source in boards:
        for tool, row in ((tool, row) for tool, results in source.board.tools.items() for row in results):
            by_arm[row.vendor_config].append((source, tool, row))

    rows: dict[str, Measure] = {}
    contributing: dict[Vertical, dict[str, Board]] = defaultdict(dict)
    problems: dict[str, str] = {}
    for arm in release.arms:
        try:
            source, tool, row = _only_entry(arm, by_arm.get(arm, []), configs)
            _sent_as_asked(row, source.board)
            rows[arm] = _measure(row, tool, source.board.n_prompts.get(tool, 0), release)
        except ValueError as error:
            problems[arm] = str(error)
            continue
        contributing[tool][source.where] = source.board
    if problems:
        raise MethodRowsUnmeasured(problems)
    for tool, sources in contributing.items():
        _check_full_split(tool, sources)
    newest = max(b.board.created_at for b in boards)
    return Measurements(
        rows, next(iter(scorers.values())), newest.astimezone(UTC).date(), sorted(by_arm.keys() - rows.keys())
    )
