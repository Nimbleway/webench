"""What a row or a settings file that doesn't fit its model is said to be wrong in."""

import re

from pydantic import ValidationError


def invalid_fields(error: ValidationError, *, show_keys: bool = False) -> str:
    """Each field that failed and why, without its value: pydantic's own message quotes the row, and a question may be
    closed. A key that is no plain name may be a question itself: ``show_keys`` only where none can be."""
    failed = []
    for field in error.errors(include_input=False):
        keys = map(str, field["loc"])
        shown = [key if show_keys or re.fullmatch(r"\w+", key, re.ASCII) else "(a key)" for key in keys]
        failed.append(f"{'.'.join(shown)}: {field['msg']}" if shown else field["msg"])
    return "; ".join(failed)
