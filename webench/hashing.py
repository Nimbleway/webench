"""The hashes webench keys its records on: one per vendor config or agent config, and one per run folder.

- A **vendor config's hash** covers its vendor, tool, tier and exact params, plus the answer writer when it
  writes the config's response (``VendorConfig.uses_answer_writer``). Its
  name and ``timeout_s`` aren't hashed: renaming keeps its responses, a new param doesn't.
- An **agent config's hash** covers every field but its name: the model, side, budget, token prices, WebRouter build,
  router and release, limits, prompt and loop version. Each one changes what the agent answers or what it's held to.
- A **validation folder's hash** covers the suite's file sha256s, the agent's prompt and loop version, and the
  pinned packages of every worker environment.
- The **run hash** covers the suite's file sha256s (not their paths), the ids file's sha256 and the answer writer.
  Vendor configs, ``--limit``, ``--ids`` and the split are filters on the plan, so they never change it.

A vendor config and the answer writer list their hashed fields here, so a new optional field changes no existing
hash. An agent config lists the fields it leaves out instead: a field added to it is hashed unless named there.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from webench.errors import PinnedFileChanged

if TYPE_CHECKING:
    from webench.config import VendorConfig
    from webench.datasets import Suite
    from webench.models import AgentConfig, AnswerWriterConfig

HASH_SCHEME = 1  # in every hashed body, so a later scheme can't collide with an old folder
HASH_HEX_CHARS = 16
ANSWER_WRITER_FIELDS = ("vendor", "model", "prompt_sha256", "temperature", "max_tokens", "results_chars")
AGENT_CONFIG_NOT_HASHED = frozenset({"name"})  # a label: renaming an agent config keeps its answers
# Fields added after agent configs were first hashed, with the value every config had before them. A field holding
# that value is left out of the hash, so answers stored before it existed stay its config's.
AGENT_CONFIG_HASHED_UNLESS: Mapping[str, object] = MappingProxyType(
    {"arm": "webrouter", "search_fee_usd": 0.0, "harness": None}
)


def _integral_floats_as_ints(obj: Any) -> Any:
    """``temperature = 0`` and ``0.0`` hash the same."""
    if isinstance(obj, float) and obj.is_integer():
        return int(obj)
    if isinstance(obj, dict):
        return {key: _integral_floats_as_ints(value) for key, value in obj.items()}
    if isinstance(obj, list | tuple):
        return [_integral_floats_as_ints(value) for value in obj]
    return obj


def canonical_json(obj: Any) -> bytes:
    """Sorted keys, no spaces, UTF-8, integral floats as ints; NaN is refused (ValueError)."""
    text = json.dumps(
        _integral_floats_as_ints(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return text.encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    """The sha256 of a file's bytes, as manifests and configs pin it."""
    return sha256_hex(path.read_bytes())


def pinned_bytes(data: bytes, *, sha256: str, where: str, pinned_by: str) -> bytes:
    """``data`` (read from ``where``), once it matches the ``sha256`` that ``pinned_by`` (who pins it, for the
    message) pins. PinnedFileChanged when it doesn't: the file changed since it was pinned."""
    if (actual := sha256_hex(data)) != sha256:
        raise PinnedFileChanged(f"{where}: sha256 is {actual}, but {pinned_by} pins {sha256}")
    return data


def pinned_file(path: Path, *, sha256: str, pinned_by: str) -> bytes:
    """The file's bytes, once they match the ``sha256`` that ``pinned_by`` pins (``pinned_bytes``)."""
    return pinned_bytes(path.read_bytes(), sha256=sha256, where=str(path), pinned_by=pinned_by)


def _short_hash(body: dict[str, Any]) -> str:
    return sha256_hex(canonical_json({"v": HASH_SCHEME, **body}))[:HASH_HEX_CHARS]


def _answer_writer_body(answer_writer: "AnswerWriterConfig") -> dict[str, Any]:
    """``ANSWER_WRITER_FIELDS``, plus how it reads results unless that is ``page_starts``, the only way there was
    before the setting: answers stored then keep their hash."""
    body = answer_writer.model_dump(include=set(ANSWER_WRITER_FIELDS))
    if answer_writer.results_as != "page_starts":
        body |= answer_writer.model_dump(include={"results_as", "server_reply_sha256"})
    return body


def vendor_config_hash(config: "VendorConfig", answer_writer: "AnswerWriterConfig") -> str:
    """Hash vendor, tool, tier, params, the Firecrawl search API version and the answer writer when used."""
    adapter = {"search_api": "v2"} if (config.vendor, config.tool) == ("firecrawl", "search") else {}
    return _short_hash(
        {
            **adapter,
            "vendor": config.vendor,
            "tool": config.tool,
            "tier": config.tier,
            "params": config.params,
            "answer_writer": _answer_writer_body(answer_writer) if config.uses_answer_writer else None,
        }
    )


def agent_config_hash(config: "AgentConfig") -> str:
    """16 hex chars over every field of the agent config except ``AGENT_CONFIG_NOT_HASHED``, and those of
    ``AGENT_CONFIG_HASHED_UNLESS`` that hold their value from before they existed. The body sits under its
    own key, so no agent config can share a hash with a vendor config."""
    body = config.model_dump(exclude=set(AGENT_CONFIG_NOT_HASHED))
    for name, before in AGENT_CONFIG_HASHED_UNLESS.items():
        if body[name] == before:
            del body[name]
    return _short_hash({"agent_config": body})


def validation_run_hash(suite: "Suite", prompt_sha256: str, loop: str, requirements: Sequence[str]) -> str:
    """16 hex chars over the suite's file digests in stage selection order, its ids file, the agent's prompt and loop
    version, and the pinned worker packages.
    The agent configs are filters on the plan, as vendor configs are for a run."""
    # Isolate multi-file runs from older folders whose hash could represent any order.
    files_key = "validation_ordered" if len(suite.files) > 1 else "validation"
    return _short_hash(
        {
            files_key: [file.sha256 for file in suite.files],
            "ids": suite.ids_file.sha256 if suite.ids_file else None,
            "prompt_sha256": prompt_sha256,
            "loop": loop,
            "requirements": list(requirements),
        }
    )


def run_hash(suite: "Suite", answer_writer: "AnswerWriterConfig") -> str:
    """16 hex chars over the suite's file sha256s (sorted), the ids file's sha256 and the answer writer."""
    return _short_hash(
        {
            "suite": sorted(file.sha256 for file in suite.files),
            "ids": suite.ids_file.sha256 if suite.ids_file else None,
            "answer_writer": _answer_writer_body(answer_writer),
        }
    )
