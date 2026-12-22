"""The provider check's possibly billed calls are recorded: every check run leaves its results, with each backend's
list price where WebRouter's price list has one, in a file of its own under the run folder's ``checks/``. A research
or browse submission may be billed, so a failed one is never sent again; a failed search or extract is retried once."""

from pathlib import Path

from tests.harness_fakes import (
    KEYS,
    WEBROUTER,
    FakeAgent,
    FakeEnvironment,
    FakeRouter,
    Sleeps,
    estimate_from,
    make_root,
    plan_for,
)
from webench.api.harness_run import ask_harness
from webench.harness.providers import RESULTS, ProviderResult, check_providers
from webench.harness.settings import ProviderCheckSettings

CHECK = ProviderCheckSettings(
    query="Who won the 2026 cup?",
    url="https://example.com/report.html",
    extra_search=[],
    workers=2,
    retry_wait_s=1.0,
    known_fail=[],
)
RESULT = ProviderResult(method="research", provider="parallel", ok=True, note="job accepted", seconds=0.2)


def test_each_provider_check_run_leaves_its_results_in_the_run_folder(tmp_path: Path) -> None:
    root = make_root(tmp_path)
    plan = plan_for(root, WEBROUTER, limit=2)
    questions = [p.text for p in plan.prompts]
    first = plan_for(root, WEBROUTER, limit=1)

    ask_harness(
        root, first, KEYS, run=FakeAgent(questions, server="webrouter"), environment=FakeEnvironment(results=[RESULT])
    )
    ask_harness(
        root, plan, KEYS, run=FakeAgent(questions, server="webrouter"), environment=FakeEnvironment(results=[RESULT])
    )

    recorded = sorted((plan.folder / "checks").glob("providers-*.json"))
    assert len(recorded) == 2
    assert [RESULTS.validate_json(path.read_bytes()) for path in recorded] == [[RESULT], [RESULT]]


def test_a_failed_research_or_browse_submission_is_never_sent_again() -> None:
    router = FakeRouter(
        {
            ("search", "exa"): "blip",
            ("extract", "nimble"): "empty",
            ("research", "parallel"): "raise",
            ("browse", "browserbase"): "raise",
        }
    )
    table = {"search": ["exa"], "extract": ["nimble"], "research": ["parallel"], "browse": ["browserbase"]}

    results = check_providers(router, table, CHECK, redact=str, sleep=Sleeps(), estimate=estimate_from({}))

    assert (router.count("search", "exa"), router.count("extract", "nimble")) == (2, 2)
    assert (router.count("submit_research", "parallel"), router.count("submit_browse", "browserbase")) == (1, 1)
    assert {(r.method, r.retry, r.ok) for r in results} == {
        ("search", False, False),
        ("search", True, True),
        ("extract", False, False),
        ("extract", True, False),
        ("research", False, False),
        ("browse", False, False),
    }


def test_each_result_carries_the_backends_list_price_when_webrouter_has_one() -> None:
    router = FakeRouter({("search", "exa"): "ok", ("research", "parallel"): "ok"})
    estimate = estimate_from({("parallel", "research", None): 0.1})

    results = check_providers(
        router, {"search": ["exa"], "research": ["parallel"]}, CHECK, redact=str, sleep=Sleeps(), estimate=estimate
    )

    assert {(r.method, r.provider): r.list_price_usd for r in results} == {
        ("search", "exa"): None,
        ("research", "parallel"): 0.1,
    }
