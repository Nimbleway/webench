"""The seams every part of webench shares: time and sleeping. Tests inject fakes for both."""

from collections.abc import Awaitable
from datetime import datetime
from typing import Protocol


class Clock(Protocol):
    def now(self) -> datetime: ...


class Sleeper(Protocol):
    def __call__(self, seconds: float) -> Awaitable[None]: ...
