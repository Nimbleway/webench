"""What a server is, as named facts, and the facts two servers differ in."""

from collections.abc import Mapping

from webench.models import Record

Facts = Mapping[str, str]
"""A server's facts by dotted name: ``tool.web_run.description``, ``providers.search``, ``setting.<variable>``."""
NONE = "none"  # a fact one of the two doesn't have
PROVIDERS = "providers."
KEYS_NOT_SET = "keys.not_set"
SHOWN_CHARS = 100  # of each side of a difference


class ProbeAsk(Record):
    """What a probe starts: a build's server with ``settings``, or ``server`` when it isn't the build's own command,
    seen through ``proxy`` when the run puts one before it."""

    settings: dict[str, str] = {}
    set_names: list[str] = []
    """The names of the variables the caller has set. Those the build reads as provider keys are given to the server
    with a word that is no key, so its providers are listed and nothing it sends could be billed."""
    server: list[str] | None = None
    proxy: list[str] | None = None


class Difference(Record):
    """A fact the run's server and a default installation don't share."""

    name: str
    run: str
    default: str

    def __str__(self) -> str:
        return f"{self.name}: {_shown(self.run)} (default installation: {_shown(self.default)})"


def _shown(value: str) -> str:
    line = " ".join(value.split())
    return line if len(line) <= SHOWN_CHARS else f"{line[:SHOWN_CHARS]}... ({len(value)} characters)"


def providers_line(facts: Facts) -> str:
    """The providers a server can pick from, per method, and the provider keys that aren't set."""
    methods = [
        f"{name.removeprefix(PROVIDERS)}: {value}" for name, value in facts.items() if name.startswith(PROVIDERS)
    ]
    return f"{'; '.join(methods) or NONE}; keys not set: {facts.get(KEYS_NOT_SET, NONE)}"


def differences(run: Facts, default: Facts) -> list[Difference]:
    """Every fact the two differ in, by name. A tool only one of them has is one difference, not one per detail."""
    found = {
        name: Difference(name=name, run=run.get(name, NONE), default=default.get(name, NONE))
        for name in sorted(run.keys() | default.keys())
        if run.get(name, NONE) != default.get(name, NONE)
    }
    return [found[name] for name in found if not any(name.startswith(f"{other}.") for other in found)]
