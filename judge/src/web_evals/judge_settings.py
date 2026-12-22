"""What a result records it was asked with (``Settings``): the models, what their calls sent, where the web calls
went, the version file's digest and thinking settings, the release, the libraries and the machine."""

import platform
from collections.abc import Iterable, Mapping
from functools import cache
from importlib import metadata

from web_evals._version import __version__
from web_evals.clients.evidence.providers import PROVIDERS as EVIDENCE_PROVIDERS
from web_evals.clients.models.base import CallSettings
from web_evals.clients.models.refs import client_class
from web_evals.scoring.judge_version import ThinkingBudget, ThinkingEffort
from web_evals.types import Runtime, Settings

_RUNTIME = Runtime(
    python=f"{platform.python_implementation()} {platform.python_version()}", platform=platform.platform()
)


def recorded_settings(
    *,
    models: Mapping[str, str],
    roles: Iterable[str],
    sent: CallSettings,
    evidence: str,
    excluded_evidence: Iterable[str],
    hosts: Mapping[str, str],
    version_sha256: str,
    thinking_budget: ThinkingBudget,
    effort: ThinkingEffort,
) -> Settings:
    """``Settings`` for a result of ``models`` whose ``roles`` called this judge's models, sending ``sent``; the web
    calls went to ``evidence`` (``version`` or the pinned provider), never to ``excluded_evidence``, the page reads to
    ``hosts``."""
    return Settings(
        models=dict(models),
        **sent.model_dump(exclude={"hosts"}),
        hosts={**hosts, **sent.hosts},
        dependencies=_dependencies(),
        runtime=_RUNTIME,
        version_sha256=version_sha256,
        thinking_budget=thinking_budget,
        effort=effort,
        thinking_control=thinking_control(models, roles),
        evidence=evidence,
        excluded_evidence=list(excluded_evidence),
        web_evals=__version__,
    )


def page_hosts(providers: Iterable[str]) -> dict[str, str]:
    """The host each evidence provider's page reads go to (none for tools of the caller's own)."""
    return {p: EVIDENCE_PROVIDERS[p].base_url() for p in providers if p in EVIDENCE_PROVIDERS}


def thinking_control(models: Mapping[str, str], roles: Iterable[str]) -> dict[str, str]:
    """Which thinking setting each of ``roles``' model is sent (``ModelClient.thinking_control``), ``none`` for
    neither."""
    return {role: client_class(models[role]).thinking_control(models[role]) or "none" for role in roles}


@cache
def _dependencies() -> dict[str, str]:
    """The installed versions of the libraries that build every request; a missing optional one is left out."""
    found = {}
    for name in ("litellm", "webrouter", "boto3"):
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found
