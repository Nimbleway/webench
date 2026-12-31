"""Which evidence vendor refused, read from the reason the real judge gives. No network, no keys."""

import pytest
from web_evals.clients.evidence.providers import PROVIDERS
from web_evals.clients.evidence.retries import CallFailed, with_retries
from web_evals.errors import EvidenceAuthError

from webench.vendors.errors import refused_evidence_vendor

VENDORS = tuple(PROVIDERS)


@pytest.mark.parametrize("vendor", VENDORS)
@pytest.mark.parametrize("status", [401, 402])
def test_a_refused_search_or_page_read_names_its_vendor(vendor: str, status: int) -> None:
    def refuse() -> str:
        raise CallFailed(status, detail="no", last="no")

    for name in (vendor, PROVIDERS[vendor].name):  # a search is named by the first, a page read by the second
        with pytest.raises(EvidenceAuthError) as refused:
            with_retries(refuse, name=name, failure="failed")
        assert refused_evidence_vendor(str(refused.value), VENDORS) == vendor


@pytest.mark.parametrize("vendor", VENDORS)
def test_a_missing_key_names_its_vendor(vendor: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(PROVIDERS[vendor].key_env, raising=False)
    with pytest.raises(EvidenceAuthError) as missing:
        PROVIDERS[vendor]()
    assert refused_evidence_vendor(str(missing.value), VENDORS) == vendor


@pytest.mark.parametrize(
    "reason",
    [
        "Valar HTTP 401: invalid API key",
        "exa search failed: HTTP 503",
        "RuntimeError: the judge's reply about how Nimble rejected the request to merge",
        "Linkup rejected the request (401): no",
    ],
)
def test_any_other_failure_names_none(reason: str) -> None:
    assert refused_evidence_vendor(reason, VENDORS) is None
