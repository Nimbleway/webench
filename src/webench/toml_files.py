"""Settings files: a TOML file read into its model, every way it can't be used reported through the caller's error."""

import tomllib
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ValidationError


def load_toml_model[M: BaseModel](
    path: Path, model: type[M], error: Callable[[str], Exception], *, data: bytes | None = None
) -> M:
    """``model`` from the TOML file at ``path``, or from ``data`` when the caller has read its bytes already (to hash
    the bytes it parses). Raises ``error(reason)`` when the file doesn't exist, isn't UTF-8 or TOML, or doesn't fit
    ``model``; the reason names each bad key by its dotted path. ``error`` adds the path and what to do next."""
    if data is None:
        if not path.is_file():
            raise error("doesn't exist")
        data = path.read_bytes()
    try:
        parsed = tomllib.loads(data.decode("utf-8"))
    except UnicodeDecodeError as e:
        raise error(f"not UTF-8 (byte {e.start})") from e
    except tomllib.TOMLDecodeError as e:
        raise error(f"not valid TOML ({e})") from e
    try:
        return model.model_validate(parsed)
    except ValidationError as e:
        problems = "; ".join(
            f"{'.'.join(map(str, problem['loc']))}: {problem['msg']}" if problem["loc"] else problem["msg"]
            for problem in e.errors()
        )
        raise error(problems) from e
