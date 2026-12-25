"""Fakes for validation tests: workers that answer as told, a suite on disk, a WebRouter checkout, a baseline
source and a wheel builder, and a candidate folder."""

import asyncio
import io
import json
import shutil
import subprocess
import tarfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import web_router

from tests.judge_fakes import FakeJudge
from tests.judge_fakes import scorer as make_scorer
from webench import api
from webench.agent.loop import Attempt, Call, Turn
from webench.agent.wire import AnswerLine, BadReply, Hello, Job
from webench.api.one_arm import OneArmJudge, OneArmPlan
from webench.built_from import BUILT_FROM_FILE, CHECKOUT, page_sha256, wording_sha256
from webench.datasets import Suite, load_suite
from webench.errors import BaselineUnavailable
from webench.hashing import agent_config_hash, sha256_hex
from webench.models import AgentConfig, Response, Step
from webench.parity.facts import ProbeAsk
from webench.parity.rules import PARITY_RULES
from webench.router.candidate import Artifact, Candidate
from webench.router.method_table import METHOD_TABLE_FILE
from webench.router.stage2 import STAGE2_FILE
from webench.router.tool_table import TOOL_TABLE_FILE
from webench.scoring.web_evals import WebEvalsScorer
from webench.store import RunFolder, append_jsonl, atomic_write
from webench.validation.candidate_build import (
    DATA_DIR,
    TABLES_DATA_DIR,
    WEBROUTER_PACKAGE,
    Baseline,
    BuildPorts,
    Package,
)
from webench.validation.manifest import ValidationManifest, read_validation
from webench.validation.replay import Build, Pick, price_table
from webench.validation.run import ValidationTally

HELLO = Hello("0.18.0", "data-driven")
REPO_ROOT = Path(__file__).parents[1]
ROWS = [
    {"id": "s1", "tool": "search", "query": "who?", "split": "test"},
    {"id": "e1", "tool": "extract", "query": "read https://example.com", "split": "test"},
    {"id": "b1", "tool": "browse", "query": "find it on https://example.com", "split": "test"},
    {"id": "r1", "tool": "research", "query": "compare", "split": "test"},
]


class FakeWorker:
    """Says ``hello``, then answers each job ``delay_s`` after it gets it, at ``cost`` a turn, after ``retried``
    discarded attempts, with one web call routed by ``router`` when set. It ends after ``dies_after`` answers, never
    answers when ``silent``, and sends unreadable lines when ``garbled``."""

    def __init__(
        self,
        *,
        hello: Hello | None = HELLO,
        ok: bool = True,
        cost: float = 0.01,
        delay_s: float = 0.0,
        dies_after: int | None = None,
        silent: bool = False,
        garbled: bool = False,
        retried: int = 0,
        router: str | None = None,
        served_by: str | None = None,
    ) -> None:
        self.ok, self.cost, self.delay_s, self.dies_after, self.silent, self.garbled = (
            ok, cost, delay_s, dies_after, silent, garbled,
        )  # fmt: skip
        self.retried = retried  # attempts discarded before each answer, each spending one turn
        self.router = router  # each answer makes one web call routed by it, when set
        self.served_by = served_by  # the provider WebRouter says served that call
        self.jobs: list[Job] = []
        self.lines: asyncio.Queue[Hello | AnswerLine | Exception | None] = asyncio.Queue()
        self.lines.put_nowait(hello)
        self.out = self.peak = 0
        self.closed = False

    async def send(self, job: Job) -> None:
        self.jobs.append(job)
        self.out += 1
        self.peak = max(self.peak, self.out)
        if not self.silent:
            asyncio.get_running_loop().call_later(self.delay_s, self._answer, job)

    def _answer(self, job: Job) -> None:
        if self.dies_after is not None and len(self.jobs) - self.out >= self.dies_after:
            self.lines.put_nowait(None)
            return
        self.out -= 1
        if self.garbled:
            self.lines.put_nowait(BadReply("an ok answer has no text"))
            return
        text, error = ("An answer.", None) if self.ok else ("", "RuntimeError: refused")
        turns = [Turn(1.0, 100, 10, self.cost)]
        tried = [Attempt(error="RuntimeError: HTTP 429", turns=list(turns)) for _ in range(self.retried)]
        calls = (
            [Call("q", method="search", served_by=self.served_by, router=self.router, fee_usd=0.0)]
            if self.router
            else []
        )
        self.lines.put_nowait(AnswerLine(job.prompt_id, self.ok, text, error, 1 + self.retried, turns, calls, tried))

    async def receive(self) -> Hello | AnswerLine | None:
        line = await self.lines.get()
        if isinstance(line, Exception):
            raise line
        return line

    async def close(self) -> None:
        self.closed = True


class Workers:
    """Starts a ``FakeWorker`` per agent config, as ``how`` says, or as ``by_side`` says for its side."""

    def __init__(self, by_side: Mapping[str, Mapping[str, Any]] | None = None, **how: Any) -> None:
        self.how, self.by_side = how, by_side or {}
        self.sessions: dict[str, FakeWorker] = {}

    async def __call__(self, config: AgentConfig) -> FakeWorker:
        self.sessions[config.name] = FakeWorker(**{**self.how, **self.by_side.get(config.side or "", {})})
        return self.sessions[config.name]

    def asked(self) -> set[str]:
        return {job.prompt_id for session in self.sessions.values() for job in session.jobs}


class AgentApi:
    """``webench.api`` for ``webench agent``: answers from ``workers`` into ``folder``, judged by ``judge``. Records
    the order of its calls: ready, ask, judge."""

    def __init__(self, workers: Workers, judge: FakeJudge, folder: Path) -> None:
        self.workers = workers
        self.judge = judge
        self.folder = folder
        self.calls: list[str] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(api, name)

    def judge_ready(self, env: Mapping[str, str]) -> WebEvalsScorer:
        self.calls.append("ready")
        ready = make_scorer(self.judge)
        ready.check()
        return ready

    def ask_one_arm(self, root: Path, plan: OneArmPlan, env: Mapping[str, str]) -> tuple[Path, ValidationTally]:
        self.calls.append("ask")
        return api.ask_one_arm(root, plan, env, start=self.workers, folder=self.folder)

    def judge_one_arm(
        self, folder: Path, plan: OneArmPlan, env: Mapping[str, str], scorer: WebEvalsScorer | None = None
    ) -> OneArmJudge:
        self.calls.append("judge")
        return api.judge_one_arm(folder, plan, env, scorer=scorer or make_scorer(self.judge))


RELEASES = {"0.17.0": "0.1.2", "0.18.0": "0.1.3", "0.19.0": "0.1.4"}  # the router release in each WebRouter
CHECKOUT_RELEASE = "0.2.0"


def installed_release(install: Sequence[str]) -> str:
    """The router release a build's install logs: a wheel's own (``FakeWheels``), a checkout's, or a version's."""
    if wheels := [part for part in install if part.endswith(".whl")]:
        return str(json.loads(Path(unquote(urlsplit(wheels[0].split(" @ ")[1]).path)).read_bytes())["version"])
    if "--with-editable" in install:
        return CHECKOUT_RELEASE
    return next(release for version, release in RELEASES.items() if f"=={version}" in " ".join(install))


class FakeProbe:
    """A build's server as the parity check reads it, with ``of_run``'s facts when it is started as a run starts it
    (without the ``mcp`` extra alone). Records what it was asked."""

    def __init__(self, of_run: Mapping[str, str] | None = None) -> None:
        self.of_run = of_run or {}
        self.asked: list[tuple[list[str], ProbeAsk]] = []

    def __call__(self, install: Sequence[str], ask: ProbeAsk) -> dict[str, str]:
        self.asked.append((list(install), ask))
        release = installed_release(install)
        facts = {"tool.web_run": "served", "reply.max_chars": "8000", "router.release": f"data-driven {release}"}
        users = any("[mcp]" in part for part in install)
        return {**facts, **({} if users else self.of_run)}


def data_sets(root: Path, rows: list[dict[str, str]] = ROWS) -> tuple[Path, Suite]:
    """``root/data_sets`` with one question file of ``rows``, its manifest, and a suite ``fresh`` naming it."""
    folder = root / "data_sets"
    (folder / "fresh").mkdir(parents=True, exist_ok=True)
    (folder / "suites").mkdir(exist_ok=True)
    shutil.copy(REPO_ROOT / PARITY_RULES, root / PARITY_RULES)
    body = "".join(json.dumps(row) + "\n" for row in rows).encode()
    (folder / "fresh" / "questions.jsonl").write_bytes(body)
    tools = json.dumps(sorted({row["tool"] for row in rows}))
    manifest = f'name = "fresh"\nsource = "questions.jsonl"\nsha256 = "{sha256_hex(body)}"\ntools = {tools}\n'
    (folder / "fresh" / "questions.toml").write_text(manifest)
    (folder / "suites" / "fresh.toml").write_text('name = "fresh"\nmanifests = ["fresh/questions.toml"]\n')
    return folder, load_suite("fresh", data_sets=folder)


def git(repo: Path, *args: str) -> str:
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com", "GIT_COMMITTER_NAME": "t"}
    env |= {"GIT_COMMITTER_EMAIL": "t@example.com", "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin"}
    return subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True, env=env
    ).stdout.strip()


def checkout(path: Path) -> str:
    """A WebRouter checkout at ``path`` with one commit; its commit."""
    path.mkdir()
    git(path, "init", "-q")
    (path / "pyproject.toml").write_text("[project]\nname = 'webrouter'\n")
    git(path, "add", "-A")
    git(path, "commit", "-q", "-m", "one")
    return git(path, "rev-parse", "HEAD")


SHIPPED = Path(web_router.__file__).parent / "data" / "data_driven"  # the installed WebRouter's release
GOLDEN_TABLE = Path(__file__).parent / "data" / "router" / "golden_tool_table.json"  # a table webench builds


class FakeBaseline:
    """A ``BaselineSource`` that unpacks a source tree of ``package`` with the installed WebRouter's release files, as
    release ``release``. ``fetched`` lists each version asked for."""

    def __init__(
        self,
        *,
        latest: str = "0.18.0",
        release: str = "0.1.3",
        names: tuple[str, ...] = (),
        package: Package = WEBROUTER_PACKAGE,
    ) -> None:
        self.newest, self.release, self.package = latest, release, package
        self.names = names or ("tool_table.json", "provider_table.json")
        self.fetched: list[str] = []

    def latest(self) -> str:
        return self.newest

    def fetch(self, version: str, cache: Path) -> Baseline:
        self.fetched.append(version)
        tree = cache / version / "src" / f"{self.package}-{version}"
        baseline = Baseline(
            version=version, sdist_sha256="ab" * 32, tree=tree, package=self.package, sdist_version=version
        )
        data = baseline.data
        data.mkdir(parents=True, exist_ok=True)
        (tree / "pyproject.toml").write_text(f"[project]\nname = '{self.package}'\n")
        manifest = json.loads((SHIPPED / "manifest.json").read_bytes())
        manifest["version"] = self.release
        for key in [key for key, entry in manifest.items() if isinstance(entry, dict) and "file" in entry]:
            if manifest[key]["file"] not in self.names:
                del manifest[key]
        for name in self.names:
            shutil.copyfile(SHIPPED / name, data / name)
        (data / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        return baseline


def sdist_tar(root: str, files: Mapping[str, bytes]) -> bytes:
    """A gzipped tar of ``files`` (by path) under the folder ``root``, as an sdist is."""
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, data in files.items():
            info = tarfile.TarInfo(f"{root}/{name}")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def shipped_tables(folder: Path) -> dict[str, bytes]:
    """The installed WebRouter's manifest and tool table, by their paths under ``folder``."""
    return {
        f"{folder.as_posix()}/{name}": (SHIPPED / name).read_bytes() for name in ("manifest.json", "tool_table.json")
    }


def webrouter_sdist(version: str) -> bytes:
    """A WebRouter sdist up to 0.19: the tables inside ``web_router``."""
    return sdist_tar(f"webrouter-{version}", shipped_tables(DATA_DIR))


class FakePyPI:
    """PyPI's JSON API and files for ``sdists`` (by package and version), from memory. ``published`` replaces the
    sha256 the API gives for every sdist; ``latest`` is WebRouter's newest version; ``yanked`` names sdists PyPI marks
    yanked. ``urls`` lists each URL asked."""

    def __init__(
        self,
        sdists: Mapping[tuple[str, str], bytes],
        *,
        published: str | None = None,
        latest: str = "0.18.0",
        yanked: frozenset[tuple[str, str]] = frozenset(),
    ) -> None:
        self.sdists, self.published, self.newest, self.yanked = dict(sdists), published, latest, yanked
        self.urls: list[str] = []

    def sha256(self, package: str, version: str) -> str:
        return self.published or sha256_hex(self.sdists[(package, version)])

    def __call__(self, url: str) -> bytes:
        self.urls.append(url)
        if url.endswith("/webrouter/json"):
            return json.dumps({"info": {"version": self.newest}}).encode()
        releases = {
            version: [{"packagetype": "sdist", "yanked": (package, version) in self.yanked}]
            for package, version in self.sdists
            if url.endswith(f"/{package}/json")
        }
        if releases:
            return json.dumps({"releases": releases}).encode()
        for (package, version), body in self.sdists.items():
            if url.endswith(f"/{package}/{version}/json"):
                file = {
                    "packagetype": "sdist",
                    "filename": f"{package}-{version}.tar.gz",
                    "url": f"files/{package}/{version}",
                }
                return json.dumps({"urls": [{**file, "digests": {"sha256": self.sha256(package, version)}}]}).encode()
            if url == f"files/{package}/{version}":
                return body
        raise BaselineUnavailable(f"{url}: PyPI answered 404")


class FakeWheels:
    """A ``WheelBuilder`` whose wheel holds the built tree's manifest; its smoke check reports that manifest's release
    (``reports`` instead, when set). ``built`` lists each tree it built."""

    def __init__(self, reports: str | None = None) -> None:
        self.reports = reports
        self.built: list[Path] = []
        self.trees: dict[Path, dict[str, bytes]] = {}

    def build(self, tree: Path, out: Path) -> Path:
        self.built.append(tree)
        tables = (tree / TABLES_DATA_DIR).is_dir()
        files = {path.name: path.read_bytes() for path in (tree / (TABLES_DATA_DIR if tables else DATA_DIR)).iterdir()}
        self.trees[tree] = files
        wheel = out / (
            "webrouter_data_driven-0.2.0-py3-none-any.whl" if tables else "webrouter-0.18.0-py3-none-any.whl"
        )
        wheel.write_bytes(files["manifest.json"])
        return wheel

    def release_of(self, wheel: Path, package: Package) -> str:
        return self.reports or str(json.loads(wheel.read_bytes())["version"])

    def last_tree(self) -> dict[str, bytes]:
        return self.trees[self.built[-1]]


def candidate_folder(path: Path, files: dict[str, bytes] | None = None) -> Path:
    """A candidate folder at ``path`` holding ``files`` (the golden tool table by default) and its candidate.json."""
    files = {"tool_table.json": GOLDEN_TABLE.read_bytes()} if files is None else files
    path.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for name, data in files.items():
        (path / name).write_bytes(data)
        artifacts[name.removesuffix(".json")] = Artifact(
            file=name,
            version="0.0.1",
            trained_at=date(2026, 11, 24),
            inputs={},
            datasets_manifest_sha256="cd" * 32,
            release_sha256="ef" * 32,
            web_router_version="0.16.0",
            webench_commit=None,
            webench_dirty=None,
        )
    candidate = Candidate(artifacts=artifacts, files={name: sha256_hex(data) for name, data in files.items()})
    (path / "candidate.json").write_bytes(candidate.to_bytes())
    built_from(path / BUILT_FROM_FILE, files)
    return path


def built_from_nothing(root: Path) -> None:
    """The ``built_from.json`` in ``root`` saying no question built any router file, nor a checkout."""
    built_from(root / BUILT_FROM_FILE, [CHECKOUT, METHOD_TABLE_FILE, STAGE2_FILE, TOOL_TABLE_FILE])


def built_from(path: Path, names: Iterable[str], questions: Sequence[Mapping[str, str]] = ()) -> Path:
    """The list at ``path`` saying ``questions`` (``id``, ``query``, maybe ``url``) built each of ``names``,
    or that none did."""
    behind = [
        {
            "id": each["id"],
            "wording_sha256": wording_sha256(each["query"]),
            "page_sha256": [page_sha256(each["url"])] if "url" in each else [],
        }
        for each in questions
    ]
    entry = {"questions": behind} if behind else {"none_because": "made up for a test"}
    path.write_text(json.dumps({"schema_version": 1, "files": dict.fromkeys(names, entry)}))
    return path


def ports(baseline: FakeBaseline | None = None, wheels: FakeWheels | None = None, store: Any = None) -> BuildPorts:
    return BuildPorts(baseline=baseline or FakeBaseline(), wheels=wheels or FakeWheels(), store=store)


TABLE_ROWS = [
    {"method": "search", "provider": "parallel", "effort": None, "mode": "turbo", "quality": 0.6, "cost": 0.001},
    {"method": "search", "provider": "exa", "effort": None, "mode": None, "quality": 0.7, "cost": 0.004},
    {"method": "research", "provider": "nimble", "effort": "high", "mode": None, "quality": 0.9, "cost": 0.5},
]


class FakePlanner:
    """A ``replay.Planner`` that picks ``picks[request]`` (``default`` for any other request) and records each
    ``(request, budget left)`` it was asked. It fails a request in ``fails``."""

    def __init__(
        self,
        picks: Mapping[str, Pick],
        *,
        version: str = "0.18.0",
        default: Pick | None = None,
        table: list[dict[str, Any]] | None = None,
        fails: tuple[str, ...] = (),
    ) -> None:
        self.picks, self.default, self.fails = picks, default or Pick(tool="search", backend="search:exa"), fails
        self.build = Build(webrouter=f"webrouter[all]=={version}", version=version, sha256="0" * 64)
        prices_from, self.prices = price_table(TABLE_ROWS if table is None else table, None)
        self.build = self.build.model_copy(update={"prices_from": prices_from})
        self.asked: list[tuple[str, float]] = []
        self.closed = False

    def plan(self, request: str, budget_usd: float) -> Pick:
        self.asked.append((request, budget_usd))
        if request in self.fails:
            return Pick(error="ValueError: refused")
        return self.picks.get(request, self.default)

    def close(self) -> None:
        self.closed = True


def web_call(request: str, fee: float | None) -> Step:
    return Step(kind="web_call", latency_s=1.0, cost_usd=fee, cost_source=None if fee is None else "reported",
                request=request)  # fmt: skip


def calls_folder(
    path: Path,
    answers: Mapping[str, list[tuple[str, float | None]]],
    *,
    budget: float = 0.36,
    webrouter: str = "built:0.18.0+ab",
) -> Path:
    """A validation folder at ``path`` whose agent config ``claude@candidate`` (at ``budget``, on ``webrouter``)
    answered each prompt id of ``answers`` with those ``(request, fee)`` web calls, after a model turn. A folder
    that is already there keeps its earlier agent configs, as a validation folder does."""
    config = AgentConfig(
        name="claude@candidate", model="claude", side="candidate", budget_usd=budget, price_in_per_m=1.0,
        price_out_per_m=1.0, webrouter=webrouter, router="data-driven", release="0.2.1", prompt_sha256="1" * 64,
        loop="1",
    )  # fmt: skip
    config_hash = agent_config_hash(config)
    folder = RunFolder(path)
    path.mkdir(parents=True, exist_ok=True)
    now = datetime(2026, 12, 1, tzinfo=UTC)
    earlier = read_validation(folder).agent_configs if folder.validation.exists() else {}
    manifest = ValidationManifest(
        run_hash="r" * 16, suite="fresh", files=[], agent_configs={**earlier, config_hash: config}, requirements=[],
        versions={}, created_at=now,
    )  # fmt: skip
    atomic_write(folder.validation, manifest.model_dump_json(indent=2).encode())
    for prompt_id, calls in answers.items():
        turn = Step(kind="model_turn", latency_s=1.0, cost_usd=0.002, cost_source="estimated", model="claude")
        steps = [turn, *(web_call(request, fee) for request, fee in calls)]
        append_jsonl(folder.responses, Response(
            response_id=f"r-{prompt_id}", prompt_id=prompt_id, vendor_config=config.name,
            vendor_config_hash=config_hash, started_at=now, status="ok", attempts=1, text="An answer.", steps=steps,
        ))  # fmt: skip
    return path
