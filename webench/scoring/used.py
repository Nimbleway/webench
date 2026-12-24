"""Which vendors an agent's answer was written from: the ones that served its web calls."""

from webench.models import Response

METHODS = ("search", "extract", "answer", "research", "browse")  # WebRouter's tools: an attempt id starts with one


def served_vendor(served_by: str) -> str:
    """The vendor in a web call's ``served_by``. WebRouter names an attempt ``<method>:<provider>[:<mode>]``, and a
    call with no attempts by its bare provider; a vendor config's name is ``<vendor>.<tool>@<tier>``."""
    method, colon, rest = served_by.partition(":")
    if colon and method in METHODS:
        return rest.partition(":")[0]
    return served_by.partition(".")[0]


def served_mode(served_by: str) -> str | None:
    """The mode in a WebRouter attempt id (``pro`` in ``research:parallel:pro``); None when it names none."""
    method, _, rest = served_by.partition(":")
    return rest.partition(":")[2] or None if method in METHODS else None


def vendors_used(response: Response) -> tuple[str, ...]:
    """The vendor behind each web call that succeeded, in order, each once. A failed call gave the answer nothing."""
    served = [
        served_vendor(step.served_by)
        for step in response.steps
        if step.kind == "web_call" and step.error is None and step.served_by
    ]
    return tuple(dict.fromkeys(served))
