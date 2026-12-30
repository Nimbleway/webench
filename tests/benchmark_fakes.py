"""A repo root and a runtime for `webench release benchmark`, with fake vendors and a fake judge."""

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path

from tests.fixtures import FakeClock, FakeSleeper
from tests.judge_fakes import FakeJudge, scorer
from tests.vendor_fakes import JINA_BODY, FakeCompletion, FakeHttp, FakeHttpResponse, FakeRouter
from webench import api
from webench.answer_writer import AnswerWriter
from webench.config import VendorConfig, VendorConfigs
from webench.models import Vertical
from webench.tools import CallContext, ToolAdapter, build_tools

REPO = Path(__file__).resolve().parents[1]
ENV = {
    name: f"{name.removesuffix('_API_KEY').lower()}-secret-value-123456"
    for name in ("EXA_API_KEY", "ANTHROPIC_API_KEY", "VALAR_API_KEY", "NIMBLE_API_KEY", "PARALLEL_API_KEY")
}


def write_settings(root: Path, keep: Callable[[str], bool], benchmark: str) -> None:
    """The repo's vendor_configs.toml with only the blocks ``keep`` accepts, and a release.toml with ``benchmark``."""
    head, *blocks = (REPO / "vendor_configs.toml").read_text().split("[[vendor_config]]")
    (root / "vendor_configs.toml").write_text("[[vendor_config]]".join([head, *filter(keep, blocks)]))
    (root / "release.toml").write_text(f"[benchmark]\n{benchmark}\n")


def benchmark_runtime(
    router: FakeRouter,
    *,
    writer_usd: float,
    judge: FakeJudge | None = None,
    price: Callable[..., float | None] = lambda model, *tokens: None,
) -> api.Runtime:
    """``router`` answers, the answer writer costs ``writer_usd`` an answer, and ``price`` prices the judge's usage.
    The tools and the searcher export ``env``, as the production ones do."""

    @asynccontextmanager
    async def tools(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[Mapping[Vertical, ToolAdapter]]:
        api.export_env(env)
        writer = AnswerWriter(configs.answer_writer, completion=FakeCompletion(), cost=lambda _: writer_usd)
        http = FakeHttp(FakeHttpResponse(200, JINA_BODY))
        yield build_tools(
            CallContext(
                router=router,
                http=http,
                answer_writer=writer,
                price_for=lambda _: None,
                results_as=configs.answer_writer.results_as,
            )
        )

    @asynccontextmanager
    async def searcher(env: Mapping[str, str], configs: VendorConfigs) -> AsyncIterator[api.Search]:
        api.export_env(env)

        async def search(config: VendorConfig, query: str) -> object:
            return await router.search(query, provider=config.vendor, **config.params)

        yield search

    return api.Runtime(
        tools=tools,
        searcher=searcher,
        scorer=lambda env, policy: scorer(judge or FakeJudge(), policy=policy, price=price),
        clock=FakeClock(),
        sleeper=FakeSleeper(),
        versions=lambda: {"webench": "test"},
    )
