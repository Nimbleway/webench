"""A made-up repo for `webench router retrain providers`: its suites, prices, method tables, provider rule and
`retrain.toml`, and stand-ins for the outside systems. Every question, score, price and time here is invented."""

import hashlib
import json
import re
import tomllib
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from web_router.types import SearchResponse, SearchResult

from tests.fixtures import FakeClock, FakeSleeper
from tests.judge_fakes import FakeJudge, dims, scorer
from tests.vendor_fakes import (
    JINA_BODY,
    FakeCompletion,
    FakeHttp,
    FakeHttpResponse,
    FakeResearchJob,
    FakeRouter,
    completion_response,
    research_response,
    search_response,
)
from webench import api
from webench.answer_writer import AnswerWriter
from webench.api.router_retrain import SentRequest
from webench.config import VendorConfig, VendorConfigs, load_vendor_configs
from webench.models import ResultsAs, Vertical
from webench.router.modes import tier_of
from webench.tools import CallContext, ToolAdapter, build_tools

ROOT = Path(__file__).resolve().parents[1]
LOW, HIGH = "exa.search@low", "exa.search@high"
TAVILY = "tavily.search@base"
NIMBLE = "nimble.search@base"
TURBO = "parallel.search@low"
NOT_IN_THE_TABLE = "brave.search@base"
RESEARCH_TODAY = "parallel.research@low"
YOU_RESEARCH, NIMBLE_RESEARCH = "you.research@low", "nimble.research@low"
QUESTIONS_PER_FILE = 63
ENV = {
    name: f"made-up-{name.lower()}-123456"
    for name in (
        "EXA_API_KEY",
        "TAVILY_API_KEY",
        "NIMBLE_API_KEY",
        "PARALLEL_API_KEY",
        "YOU_API_KEY",
        "BRAVE_SEARCH_API_KEY",
        "ANTHROPIC_API_KEY",
        "VALAR_API_KEY",
    )
}

Numbers = tuple[float, float, float]  # quality, dollars a call, seconds
LOW_IS_TODAYS: Mapping[str, Numbers] = {
    HIGH: (0.63, 0.007, 0.9),
    LOW: (0.60, 0.005, 0.4),
    TAVILY: (0.62, 0.008, 0.8),
    NIMBLE: (0.55, 0.006, 0.7),
    TURBO: (0.30, 0.004, 0.3),
}
"""LOW is today's choice: the cheapest that is good enough, and neither the first row, the best nor the cheapest."""
HIGH_IS_TODAYS: Mapping[str, Numbers] = {**LOW_IS_TODAYS, LOW: (0.50, 0.005, 0.4)}
RESEARCH_TABLE: Mapping[str, Numbers] = {
    YOU_RESEARCH: (0.62, 0.012, 20.0),
    RESEARCH_TODAY: (0.60, 0.005, 25.0),
    NIMBLE_RESEARCH: (0.61, 0.025, 30.0),
}


def question(n: int) -> str:
    """Every text has the same length, so that no answer costs the writer more than another."""
    return f"made-up question {n:03d}"


def rows(texts: Sequence[str], *, label: str, tool: Vertical = "search", split: str = "test") -> list[dict[str, str]]:
    return [
        {"id": f"made-up:{label}:{k:03d}", "tool": tool, "query": text, "split": split} for k, text in enumerate(texts)
    ]


def provider_rule(tool: Vertical, without_key: Sequence[str] = ()) -> str:
    return f"""
description = "made-up bars"
without_key = {json.dumps(list(without_key))}
lead = 0.95
may_lose_points_per_call = 2.0
may_add_pct = 10.0
least_pct = 1.0
max_failed_share = 0.1
min_complete_share = 0.9
resamples = 2000

[worth_a_test]
points = 1.0
cost_pct = 10.0
time_pct = 10.0

[{tool}]
first_look = 10
verdict = 40
time_limits_s = [0.5, 1.0]
answer = {{ share_using = 0.5, calls = 2.0, cost_usd = 0.10, seconds = 40.0 }}
"""


@dataclass(frozen=True)
class RetrainRepo:
    """A repo root with a search and a research suite of two question files, every vendor call at one cent."""

    root: Path

    @property
    def out(self) -> Path:
        return self.root / "retrain-out"

    @property
    def table(self) -> Path:
        return self.root / "settings" / "method_table.json"

    def suite(self, name: str, *files: Sequence[Mapping[str, str]]) -> str:
        """Writes the suite with one question file per ``files``, in that order, and returns its name."""
        data_sets = self.root / "data_sets"
        (data_sets / name).mkdir(parents=True)
        (data_sets / "suites").mkdir(exist_ok=True)
        for number, asked in enumerate(files):
            body = "".join(json.dumps(row) + "\n" for row in asked).encode()
            (data_sets / name / f"{number}.questions.jsonl").write_bytes(body)
            (data_sets / name / f"{number}.toml").write_text(
                f'name = "{name}-{number}"\nsource = "{number}.questions.jsonl"\n'
                f'sha256 = "{hashlib.sha256(body).hexdigest()}"\n'
                f"tools = {json.dumps(sorted({row['tool'] for row in asked}))}\n"
                'license = "Apache-2.0"\n'
            )
        manifests = [f"{name}/{number}.toml" for number in range(len(files))]
        (data_sets / "suites" / f"{name}.toml").write_text(
            f"name = {json.dumps(name)}\nmanifests = {json.dumps(manifests)}\n"
        )
        return name

    def vendor_configs(
        self, prices: Mapping[str, float | None] | None = None, results_as: ResultsAs = "server_reply"
    ) -> None:
        """The repo's own vendor configs at made-up prices: one cent a call unless ``prices`` says otherwise, and no
        price for None."""
        head, *blocks = (ROOT / "vendor_configs.toml").read_text().split("[[vendor_config]]")
        kept = [re.sub(r'results_as = "\w+"', f'results_as = "{results_as}"', head)]
        for block in blocks:
            config = tomllib.loads(block)
            if "variant" in config:
                continue
            price = {**(prices or {})}.get(f"{config['vendor']}.{config['tool']}@{config['tier']}", 0.01)
            lines = [line for line in block.strip().splitlines() if not line.startswith("price_usd")]
            if price is not None:
                lines.append(f"price_usd = {price}")
            kept.append("\n" + "\n".join(lines) + "\n\n")
        (self.root / "vendor_configs.toml").write_text("[[vendor_config]]".join(kept))

    def settings(
        self,
        tool: Vertical = "search",
        /,
        *,
        table: Mapping[str, Numbers] | None = None,
        without_key: Sequence[str] = (),
        **changes: Any,
    ) -> Path:
        """Writes `retrain.toml` with its rule and method table beside it, and returns its path. ``changes`` replace or
        add fields; None leaves a field out."""
        folder = self.root / "settings"
        folder.mkdir(exist_ok=True)
        (folder / "rule.toml").write_text(provider_rule(tool, without_key))
        search = tool == "search"
        measured = table or (LOW_IS_TODAYS if search else RESEARCH_TABLE)
        self.table.write_text(json.dumps({"measured": "made up", "rows": self._table_rows(measured)}))
        fields: dict[str, Any] = {
            "tool": tool,
            "suite": f"made-up-{tool}",
            "rivals": [TAVILY, HIGH] if search else [YOU_RESEARCH, NIMBLE_RESEARCH],
            "rule": "rule.toml",
            "version": "0.2.1",
            "judge_usd_per_answer": 0.05,
            "score_spread": 30.0,
            "previous": "method_table.json",
            **changes,
        }
        path = folder / "retrain.toml"
        path.write_text(
            "".join(f"{name} = {json.dumps(value)}\n" for name, value in fields.items() if value is not None)
        )
        return path

    def _table_rows(self, measured: Mapping[str, Numbers]) -> list[dict[str, Any]]:
        configs = load_vendor_configs(self.root / "vendor_configs.toml")
        return [
            {
                "arm": arm,
                "method": configs.by_name(arm).tool,
                **tier_of(configs.by_name(arm)).model_dump(include={"provider", "effort", "mode"}),
                "quality": quality,
                "cost": cost,
                "latency": latency,
            }
            for arm, (quality, cost, latency) in measured.items()
        ]


def make_repo(root: Path) -> RetrainRepo:
    repo = RetrainRepo(root)
    repo.vendor_configs()
    tools: tuple[Vertical, ...] = ("search", "research")
    for tool in tools:
        files = [
            rows([question(first + n) for n in range(QUESTIONS_PER_FILE)], label=f"{tool}-{first}", tool=tool)
            for first in (0, QUESTIONS_PER_FILE)
        ]
        repo.suite(f"made-up-{tool}", *files)
    return repo


@dataclass
class FakeSent:
    """Says which request fields differ, by vendor config, and records what it was asked."""

    differs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    direct_differs: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    calls: list[tuple[tuple[str, ...], Path | None, Vertical]] = field(default_factory=list)

    def __call__(self, configs: Sequence[VendorConfig], table: Path | None, tool: Vertical) -> tuple[SentRequest, ...]:
        self.calls.append((tuple(config.name for config in configs), table, tool))
        return tuple(
            SentRequest(
                vendor_config=config.name,
                differs=self.differs.get(config.name, ()),
                direct_differs=self.direct_differs.get(config.name, ()),
            )
            for config in configs
        )


@dataclass
class Outside:
    """The vendors, the answer writer and the judge, each recording what it was asked."""

    router: FakeRouter = field(
        default_factory=lambda: FakeRouter(search_returns=search_response(), research_returns=research_response())
    )
    http: FakeHttp = field(default_factory=lambda: FakeHttp(FakeHttpResponse(200, JINA_BODY)))
    completion: FakeCompletion = field(default_factory=FakeCompletion)
    judge: FakeJudge = field(default_factory=FakeJudge)

    def calls(self) -> int:
        judged = len(self.judge.gathered) + len(self.judge.scored)
        return len(self.router.calls) + len(self.http.requests) + len(self.completion.calls) + judged

    def runtime(self) -> api.Runtime:
        @asynccontextmanager
        async def tools(
            env: Mapping[str, str], configs: VendorConfigs
        ) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
            writer = AnswerWriter(configs.answer_writer, completion=self.completion, cost=lambda _: 0.001)
            yield build_tools(
                CallContext(
                    router=self.router,
                    http=self.http,
                    answer_writer=writer,
                    price_for=lambda _: None,
                    results_as=configs.answer_writer.results_as,
                )
            )

        @asynccontextmanager
        async def searcher(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[api.Search]:
            async def search(config: VendorConfig, query: str) -> object:
                return await self.router.search(query, provider=config.vendor, **config.params)

            yield search

        return api.Runtime(
            tools=tools,
            searcher=searcher,
            scorer=lambda env, policy: scorer(self.judge, policy=policy),
            clock=FakeClock(),
            sleeper=FakeSleeper(),
            versions=lambda: {"webench": "test"},
        )


# A repo whose vendors each deliver answers of their own, for the tests that ask, judge and compare.


def name_first(repo: RetrainRepo, **first: str) -> None:
    """Today's table names the arm to try first of each tool in ``first``."""
    repo.table.write_text(json.dumps({**json.loads(repo.table.read_text()), "first": first}))


def add_rows(repo: RetrainRepo, *more: Mapping[str, Any]) -> None:
    table = json.loads(repo.table.read_text())
    repo.table.write_text(json.dumps({**table, "rows": [*table["rows"], *more]}))


def name_rivals(repo: RetrainRepo, number: int) -> None:
    """The rule says how many rivals were named before the run."""
    rule = repo.table.with_name("rule.toml")
    rule.write_text(f"rivals = {number}\n{rule.read_text()}")


@dataclass(frozen=True)
class Made:
    """What a vendor config delivers: answers of ``points`` of 100, more by ``luck`` on odd questions and less on even
    ones, each at ``usd`` and ``seconds``."""

    points: float = 60.0
    luck: float = 0.0
    usd: float = 0.005
    seconds: float = 0.4


CONFIG_OF: Mapping[tuple[str, str, str | None], str] = {
    ("search", "exa", "low"): LOW,
    ("search", "exa", "high"): HIGH,
    ("search", "tavily", None): TAVILY,
    ("search", "nimble", None): NIMBLE,
    ("submit_research", "parallel", "low"): RESEARCH_TODAY,
    ("submit_research", "you", "low"): YOU_RESEARCH,
    ("submit_research", "nimble", "low"): NIMBLE_RESEARCH,
}
JUDGE_USD_PER_CALL = 0.015
"""The judge makes two priced calls for an answer: one to check its facts and one to score it."""


def question_number(text: str) -> int:
    found = re.search(r"made-up question (\d+)", text)
    assert found is not None, text
    return int(found[1])


def made_answer(name: str, number: int) -> str:
    return f"{name} | {question(number)} [https://e.com/1]"


@dataclass
class MadeRouter(FakeRouter):
    """Answers as ``made`` says. Every fourth question costs ``rare_usd`` and takes ``rare_seconds`` more, whoever is
    asked."""

    made: Mapping[str, Made] = field(default_factory=dict)
    rare_usd: float = 0.0
    rare_seconds: float = 0.0

    def _bill(self, name: str, number: int) -> dict[str, Any]:
        rare = number % 4 == 0
        one = self.made[name]
        return {
            "cost_usd": one.usd + rare * self.rare_usd,
            "cost_source": "reported",
            "elapsed_s": one.seconds + rare * self.rare_seconds,
        }

    async def search(self, query: str, *, provider: str, **params: Any) -> SearchResponse:
        await super().search(query, provider=provider, **params)
        name = CONFIG_OF["search", provider, params.get("effort")]
        found = SearchResult(url="https://e.com/1", title="T", content=f"[[{name}]] {query}")
        bill = self._bill(name, question_number(query))
        return SearchResponse(provider=provider, query=query, results=[found], **bill)

    async def submit_research(self, query: str, *, provider: str, **params: Any) -> FakeResearchJob:
        job = await super().submit_research(query, provider=provider, **params)
        name = CONFIG_OF["submit_research", provider, params.get("effort")]
        number = question_number(query)
        answered = {**vars(research_response(made_answer(name, number))), **self._bill(name, number)}
        return replace(job, returns=SimpleNamespace(**answered))


class RepeatingWriter(FakeCompletion):
    """Writes which config's results it read, and for which question."""

    async def __call__(self, **call: Any) -> Any:
        await super().__call__(**call)
        read = json.dumps(call["messages"])
        found = re.search(r"\[\[(.+?)\]\]", read)
        assert found is not None, read
        return completion_response(made_answer(found[1], question_number(read)))


@dataclass
class OvernightClock(FakeClock):
    """T0's day until ``calls`` vendor calls were made, and the day after from then on."""

    router: FakeRouter
    calls: int

    def __post_init__(self) -> None:
        super().__init__()

    def now(self) -> datetime:
        return super().now() + timedelta(days=len(self.router.calls) >= self.calls)


@dataclass
class MadeOutside(Outside):
    """Vendors, writer and judge that deliver what ``made`` says of each config, at a price."""

    made: Mapping[str, Made] = field(default_factory=dict)
    rare_usd: float = 0.0
    rare_seconds: float = 0.0
    next_day_after: int | None = None  # vendor calls

    def __post_init__(self) -> None:
        self.router = MadeRouter(made=self.made, rare_usd=self.rare_usd, rare_seconds=self.rare_seconds)
        self.completion = RepeatingWriter()
        for name, one in self.made.items():
            for number in range(2 * QUESTIONS_PER_FILE):
                score = (one.points + (one.luck if number % 2 else -one.luck)) / 10
                self.judge.judgements[made_answer(name, number)] = dims(score, score, score, score, score)

    def runtime(self) -> api.Runtime:
        clock = FakeClock() if self.next_day_after is None else OvernightClock(self.router, self.next_day_after)
        return replace(
            super().runtime(),
            scorer=lambda env, policy: scorer(self.judge, policy=policy, price=lambda *_: JUDGE_USD_PER_CALL),
            clock=clock,
        )

    def asked(self, name: str) -> list[int]:
        """The numbers of the questions ``name`` was asked, one per call."""
        asked = [
            (CONFIG_OF[method, params["provider"], params.get("effort")], question_number(query))
            for method, query, params in self.router.calls
            if method != "aresult"
        ]
        return sorted(number for config, number in asked if config == name)

    def judged(self, name: str) -> list[int]:
        """The numbers of the questions whose answer by ``name`` was scored, one per scoring."""
        return sorted(question_number(answer) for answer in self.judge.scored if answer.startswith(f"{name} | "))
