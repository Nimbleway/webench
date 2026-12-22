"""Key values kept out of every message, record and traceback: replacing them. Which env values count is
``vendors.keys.secret_values``.

The one copy of the rule: the API, the CLI's v3 path, the tools' error messages and the run's records all redact
through here.
"""

from collections.abc import Callable, Iterable

MASK = "***"


def redact(text: str, secrets: Iterable[str]) -> str:
    """``text`` with every secret replaced by ``***``, longest first, so a key that contains a shorter one is masked
    whole rather than leaving its remainder."""
    for value in sorted({secret for secret in secrets if secret}, key=len, reverse=True):
        text = text.replace(value, MASK)
    return text


def redactor(secrets: Iterable[str]) -> Callable[[str], str]:
    """``redact`` bound to ``secrets``."""
    held = tuple(secrets)
    return lambda text: redact(text, held)
