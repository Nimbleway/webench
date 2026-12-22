"""A web call whose cost the proxy can't know (a WebRouter call that raised after it was sent, a job started with no
price) is stored as an unknown fee, never as $0: the spend cap counts it apart, and the proxy's budget charges nothing
for it."""

from mcp.client.client import Client
from mcp.types import Tool

from tests.fixtures import T0, agent_config
from tests.harness_fakes import (
    CallLog,
    FakeUpstream,
    Reply,
    StepClock,
    estimate_from,
    process_result,
    text_result,
    unredacted,
)
from webench.harness.answer import ProcessResult, answer_line
from webench.harness.calls import CallRecord
from webench.harness.proxy.ledger import Ledger
from webench.harness.proxy.server import ProxyRules, proxy_server
from webench.hashing import agent_config_hash
from webench.spend import SpendMeter
from webench.validation.records import responses_of

WEB_RUN = Tool(name="web_run", input_schema={"type": "object", "properties": {"prompt": {"type": "string"}}})
CONFIG = agent_config()


async def logged(*replies: Reply) -> list[CallRecord]:
    upstream = FakeUpstream([WEB_RUN], replies={"web_run": list(replies)})
    log = CallLog()
    records = log.results
    rules = ProxyRules(price="webrouter")
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="webrouter", redact=unredacted
    )
    async with Client(proxy) as client:
        for n in range(len(replies)):
            await client.call_tool("web_run", {"prompt": f"q{n}"})
    return records


def metered(records: list[CallRecord]) -> SpendMeter:
    line = answer_line(
        "q1",
        "claude-code",
        "webrouter",
        ProcessResult(lines=(), timed_out=False, exit_code=0, seconds=1.0),
        records,
        None,
    )
    meter = SpendMeter(None)
    for response in responses_of(line, CONFIG, agent_config_hash(CONFIG), started_at=T0, redact=lambda text: text):
        for step in response.steps:
            if step.kind == "web_call":
                meter.add(step.cost_usd)
    return meter


async def test_a_webrouter_call_that_raised_after_it_was_sent_counts_as_unknown_spend() -> None:
    records = await logged(RuntimeError("connection reset"))

    assert records[0].price_usd is None
    assert records[0].spent_usd == 0.0
    meter = metered(records)
    assert (meter.unknown, meter.spent_usd) == (1, 0.0)


async def test_a_webrouter_call_that_never_reached_the_upstream_costs_nothing_known() -> None:
    records = await logged(ConnectionRefusedError("connection refused"))

    assert records[0].price_usd == 0.0
    assert metered(records).unknown == 0


async def test_an_unpriced_job_is_unknown_until_its_status_states_the_whole_cost() -> None:
    started = text_result(structured={"job_id": "browserbase:j1", "state": "queued", "tool": "browse", "handle": "h1"})
    upstream = FakeUpstream(
        [WEB_RUN, Tool(name="web_status", input_schema={"type": "object"})],
        replies={"web_run": [started], "web_status": [text_result(structured={"handle": "h1", "cost_usd": 0.2})]},
    )
    log = CallLog()
    records = log.results
    rules = ProxyRules(price="webrouter")
    proxy = await proxy_server(
        upstream, rules, estimate_from({}), log, StepClock(1.0), name="webrouter", redact=unredacted
    )
    async with Client(proxy) as client:
        await client.call_tool("web_run", {"prompt": "q"})
        await client.call_tool("web_status", {"handle": "h1"})

    assert [record.price_usd for record in records] == [None, 0.2]
    assert [record.spent_usd for record in records] == [0.0, 0.2]
    meter = metered(records)
    assert (meter.unknown, meter.spent_usd) == (1, 0.2)


def test_an_unknown_fee_is_never_netted_against_a_settlement() -> None:
    start = CallRecord(tool="web_run", args={}, price_usd=None, flagged=True, handle="h1")
    settled = CallRecord(
        tool="web_status", args={}, price_usd=0.2, how="job cost_usd less its start price", handle="h1"
    )

    line = answer_line("q1", "claude-code", "webrouter", process_result(()), [start, settled], None)

    assert [call.fee_usd for call in line.calls] == [None, 0.2]


def test_an_unknown_price_reserves_and_charges_nothing() -> None:
    ledger = Ledger(1.0)
    ledger.reserve(0.3)
    ledger.charge(None)
    ledger.reserve(None)
    ledger.refund(None)

    assert ledger.spent_usd == 0.3
