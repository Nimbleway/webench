"""Which vendors an agent's answer was written from."""

import pytest

from tests.fixtures import agent_config, agent_response, model_turn, response, web_call
from webench.scoring.used import served_vendor, vendors_used

AGENT = agent_config()


@pytest.mark.parametrize(
    ("served_by", "vendor"),
    [
        ("search:parallel", "parallel"),  # WebRouter's attempt id: method, provider
        ("search:exa:exa-deep-lite+fast", "exa"),  # ...and the vendor mode
        ("extract:nimble", "nimble"),
        ("exa", "exa"),  # no attempts: the response's bare provider
        ("parallel.search@high", "parallel"),  # a vendor config's name
    ],
)
def test_the_vendor_behind_a_web_call(served_by: str, vendor: str) -> None:
    assert served_vendor(served_by) == vendor


def test_vendors_used_keeps_order_without_repeats() -> None:
    steps = [
        model_turn(),
        web_call(served_by="search:parallel"),
        web_call(served_by="extract:nimble"),
        web_call(served_by="search:parallel:fast"),
        model_turn(),
    ]
    assert vendors_used(agent_response("q1", AGENT, steps=steps)) == ("parallel", "nimble")


def test_a_failed_call_and_a_call_with_no_provider_used_nothing() -> None:
    steps = [
        web_call(served_by="search:exa", error="AllProvidersFailedError: 500"),
        web_call(served_by=None),
        web_call(served_by="search:nimble"),
    ]
    assert vendors_used(agent_response("q1", AGENT, steps=steps)) == ("nimble",)


def test_a_vendor_configs_response_has_no_web_calls() -> None:
    assert vendors_used(response("q1")) == ()
