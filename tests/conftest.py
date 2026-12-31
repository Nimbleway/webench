"""Every test leaves the process environment as it found it: a command exports the keys it reads."""

import os
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def _process_environment() -> Iterator[None]:
    before = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(before)
