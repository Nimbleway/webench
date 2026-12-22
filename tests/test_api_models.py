"""The API's request and outcome models."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from webench.api import Check, RunRequest, StatusCounts


def test_run_request_defaults() -> None:
    req = RunRequest(tool="research", suite="v2-research")
    assert (req.split, req.limit, req.retry_failed, req.vendor_configs, req.run) == ("test", 0, False, None, None)


def test_run_request_carries_every_flag() -> None:
    req = RunRequest(
        tool="search",
        suite="v2-search",
        vendor_configs=["exa.search@high", "you.search@base"],
        limit=5,
        ids=Path("ids.csv"),
        split="pick",
        name="try1",
        retry_failed=True,
    )
    assert req.vendor_configs == ["exa.search@high", "you.search@base"] and req.split == "pick"


def test_run_request_refuses_unknown_tools_splits_and_fields() -> None:
    with pytest.raises(ValidationError):
        RunRequest.model_validate({"tool": "crawl", "suite": "s"})
    with pytest.raises(ValidationError):
        RunRequest.model_validate({"tool": "search", "suite": "s", "split": "train"})
    with pytest.raises(ValidationError):
        RunRequest.model_validate({"tool": "search", "suite": "s", "providers": ["exa"]})


def test_status_counts_start_at_zero() -> None:
    assert StatusCounts() == StatusCounts(ok=0, vendor_error=0, our_error=0, pending=0)


def test_check_names_are_the_lld_list() -> None:
    with pytest.raises(ValidationError):
        Check.model_validate({"name": "ping", "ok": True, "detail": ""})
