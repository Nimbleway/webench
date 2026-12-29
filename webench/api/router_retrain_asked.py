"""Which rivals ``webench router retrain providers`` asks, and why it leaves out the others."""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Literal

from webench.api.router_retrain_folder import RetrainInputs
from webench.api.router_retrain_steps import Compared
from webench.config import VendorConfig
from webench.models import Record, Vertical
from webench.router.provider_answers import Setting, setting_of
from webench.router.provider_compare import out_of_reach
from webench.router.sent_requests import SentRequest

SentCheck = Callable[[Sequence[VendorConfig], Path | None, Vertical], Sequence[SentRequest]]
"""Compares the requests of the configs, each named first in the table (None: the installed one) for the tool."""


DifferenceEffect = Literal["stops it", "allowed by may_differ", "only on the server's own tool, which changes nothing"]


class RequestDifference(Record):
    """Fields of one config's request that differ between the run and a user's call, and what that does."""

    vendor_config: str
    fields: tuple[str, ...]
    effect: DifferenceEffect


@dataclass(frozen=True)
class Asked:
    """What users' calls send, and which rivals that leaves to ask."""

    requests: tuple[SentRequest, ...]
    differences: tuple[RequestDifference, ...]
    stopping: dict[str, tuple[str, ...]]  # by config whose request was compared: the fields that may not differ
    left_out: dict[str, str]  # by rival: why it isn't asked
    resumed: bool  # who is asked was fixed by an earlier attempt
    configs: tuple[VendorConfig, ...]  # today's choice, then the rivals that are asked

    @property
    def rivals(self) -> tuple[str, ...]:
        return tuple(one.name for one in self.configs[1:])


def _differences(one: SentRequest, may_differ: Collection[str]) -> list[RequestDifference]:
    fields: dict[DifferenceEffect, tuple[str, ...]] = {
        "stops it": tuple(name for name in one.differs if name not in may_differ),
        "allowed by may_differ": tuple(name for name in one.differs if name in may_differ),
        "only on the server's own tool, which changes nothing": tuple(
            name for name in one.direct_differs if name not in one.differs
        ),
    }
    return [
        RequestDifference(vendor_config=one.vendor_config, fields=names, effect=effect)
        for effect, names in fields.items()
        if names
    ]


def _why_left_out(rival: Setting, compared: Compared, differs: Sequence[str], started: RetrainInputs | None) -> str:
    """Why ``rival`` isn't asked; empty when it is. The first paid call fixed it for a run that was ``started``."""
    if started is not None:
        asked = rival.name in started.vendor_configs
        return "" if asked else started.left_out.get(rival.name, "this folder's run was started without it")
    if why := out_of_reach(rival, compared.rule):
        return why
    return f"users' calls would send another {', '.join(differs)} than the run" if differs else ""


def who_is_asked(compared: Compared, sent: SentCheck | None, started: RetrainInputs | None) -> Asked:
    """``started`` is what the run in the folder was started with; None before its first paid call."""
    settings = compared.settings
    rivals = {rival.name: setting_of(rival, {}) for rival in compared.rivals}
    # One that WebRouter can't run has no request to compare.
    runnable = [compared.today, *(rival for rival in compared.rivals if rivals[rival.name].refused is None)]
    requests = tuple(sent(runnable, settings.previous, settings.tool)) if sent else ()
    differences = tuple(chain.from_iterable(_differences(one, settings.may_differ) for one in requests))
    stopping: dict[str, tuple[str, ...]] = {one.vendor_config: () for one in requests}
    stopping |= {one.vendor_config: one.fields for one in differences if one.effect == "stops it"}
    left_out = {
        name: why
        for name, rival in rivals.items()
        if (why := _why_left_out(rival, compared, stopping.get(name, ()), started))
    }
    return Asked(
        requests=requests,
        differences=differences,
        stopping=stopping,
        left_out=left_out,
        resumed=started is not None,
        configs=(compared.today, *(rival for rival in compared.rivals if rival.name not in left_out)),
    )
