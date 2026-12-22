"""The code-computed half of schema_compliance: which fields an output schema expects, and how many of them an
answer populates.

Counts the schema's required fields the answer populates: a top-level array of strings, scalars next to an array,
arrays of objects nested inside rows, the JSON prefix of a judge-formatted answer ("{...}\n\nSources: ...") and the
``content`` of an answer envelope (``{"content": {...}, "citations": [...]}``). Only a real value populates a field:
null, an empty string, list or object, and a placeholder (``PLACEHOLDERS``: "N/A", "-", "unknown" ...) do not. A null
the schema permits is no violation, so it is counted apart from the missing fields ("allowed nulls"). An empty
optional field costs nothing. schema_compliance stays LLM-judged (value quality, e.g. a URL field holding
"company_name: https://...", or text in a numeric field, needs judgement: the schemas rarely declare formats); the judge
gets this exact field check (``scoring.schema_field_check``) beside its prompt. ``is_empty_answer`` reads the same
notion of populated for a whole answer: one with nothing populated is not fact-checked.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, TypeGuard

if TYPE_CHECKING:
    from web_evals.scoring.judge_version import SchemaFieldCheckText


def _expected_fields(
    schema: Mapping[str, Any] | None, *, depth: int = 0, max_depth: int = 2, prefix: str = ""
) -> list[str]:
    if not schema:
        return []
    node: Mapping[str, Any] = schema
    if node.get("type") == "array":
        items = node.get("items")
        node = items if isinstance(items, Mapping) else {}
    fields: list[str] = []
    props = node.get("properties")
    if not isinstance(props, Mapping):
        return fields
    for name, prop in props.items():
        path = f"{prefix}.{name}" if prefix else str(name)
        if not isinstance(prop, Mapping):
            fields.append(path)
            continue
        if prop.get("type") == "array" and isinstance(prop.get("items"), Mapping):
            item_fields = _expected_fields(prop["items"], depth=depth + 1, max_depth=max_depth, prefix=path)
            if item_fields:
                fields.extend(item_fields)
            else:
                fields.append(path)
            continue
        if prop.get("properties") and depth < max_depth:
            fields.extend(_expected_fields(prop, depth=depth + 1, max_depth=max_depth, prefix=path))
        else:
            fields.append(path)
    return fields


# Values that stand where the data should be but say nothing: an answer's way of leaving a field empty. The v1.0
# schema_compliance prompt names "-" and "N/A"; these are the ones agents write. Compared stripped and lowercased.
PLACEHOLDERS = frozenset({"-", "--", "–", "—", "n/a", "unknown", "null", "tbd"})  # not "none": it can be the answer


def _is_populated(value: Any) -> bool:
    """Whether ``value`` holds a real value: not null, an empty or blank string, a placeholder (``PLACEHOLDERS``),
    or an empty list or object. ``0`` and ``false`` are real values."""
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip()) and value.strip().lower() not in PLACEHOLDERS
    return not (isinstance(value, (list, dict)) and len(value) == 0)


def _has_populated_leaf(value: Any) -> bool:
    """Whether any leaf of a JSON value is populated (``_is_populated``)."""
    if isinstance(value, Mapping):
        return any(_has_populated_leaf(v) for v in value.values())
    if isinstance(value, list):
        return any(_has_populated_leaf(v) for v in value)
    return _is_populated(value)


def is_empty_answer(answer: str) -> bool:
    """Whether ``answer`` (as the agent gave it, without its citations) says nothing to check: empty, whitespace, or
    JSON with no populated leaf (every value null, empty or a placeholder: ``{"name": null, "items": []}``). Text
    around the JSON makes it an answer: only the whole answer parsed as JSON counts."""
    text = answer.strip()
    if not text:
        return True
    try:
        return not _has_populated_leaf(json.loads(text))
    except (json.JSONDecodeError, RecursionError):  # nested past what Python decodes: an answer, not JSON
        return False


_SCHEMA_MAX_DEPTH = 4


def _parse_answer_json(answer: str) -> Any:
    """The answer's JSON value (object or array), ignoring text after it; None if not JSON."""
    text = answer.strip()
    if not text or text[0] not in "{[":
        return None
    try:
        value, _end = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, (Mapping, list)) else None


def _counted_properties(node: Mapping[str, Any]) -> list[tuple[str, Mapping[str, Any]]]:
    """Properties that count: the ``required`` ones when declared (none for ``required: []``), else all of them."""
    props = node.get("properties")
    if not isinstance(props, Mapping):
        return []
    required = node.get("required")
    names = [n for n in props if n in required] if isinstance(required, list) else list(props)
    return [(str(n), props[n] if isinstance(props[n], Mapping) else {}) for n in names]


def _leaf_count(node: Mapping[str, Any], depth: int) -> int:
    """Slots an empty value of ``node`` would have left unfilled (at least 1)."""
    if depth < _SCHEMA_MAX_DEPTH:
        if node.get("type") == "array" and isinstance(node.get("items"), Mapping):
            items = node["items"]
            if _counted_properties(items):
                return _leaf_count(items, depth + 1)
        elif _counted_properties(node):
            return sum(_leaf_count(p, depth + 1) for _, p in _counted_properties(node)) or 1
    return 1


def _allows_null(node: Mapping[str, Any]) -> bool:
    t = node.get("type")
    return t == "null" or (isinstance(t, list) and "null" in t)


@dataclass(frozen=True)
class _Slots:
    """Field-slots counted: ``populated`` of ``total``; of the rest, ``nulls`` are nulls the schema permits (no
    violation, but no data) and ``missing`` are absent, empty or placeholder values. The same unpopulated slots are
    also split by whether the field is in its record at all: ``absent`` (not there) and ``empty`` (there, but null,
    empty or a placeholder). ``records`` is each array's path and how many records it held. Paths repeat once per
    record."""

    populated: int = 0
    total: int = 0
    missing: tuple[str, ...] = ()
    nulls: tuple[str, ...] = ()
    absent: tuple[str, ...] = ()
    empty: tuple[str, ...] = ()
    records: tuple[tuple[str, int], ...] = ()

    def __add__(self, other: _Slots) -> _Slots:
        return _Slots(
            self.populated + other.populated,
            self.total + other.total,
            self.missing + other.missing,
            self.nulls + other.nulls,
            self.absent + other.absent,
            self.empty + other.empty,
            self.records + other.records,
        )


def _slot(node: Mapping[str, Any], value: Any, path: str) -> _Slots:
    """One field-slot whose field is present: populated, a null ``node`` permits, or missing."""
    path = path or "(root)"
    if _is_populated(value):
        return _Slots(1, 1)
    if value is None and _allows_null(node):
        return _Slots(0, 1, nulls=(path,), empty=(path,))
    return _Slots(0, 1, missing=(path,), empty=(path,))


def _array_slots(node: Mapping[str, Any], value: Any, path: str, depth: int) -> _Slots:
    """The field-slots of ``value`` against array schema ``node``: one per field of each record, or one for an
    array of scalars."""
    items: Mapping[str, Any] = node["items"] if isinstance(node.get("items"), Mapping) else {}
    if value is None and _allows_null(node):
        return _slot(node, value, path)
    unfilled = path or "(root)"
    if not isinstance(value, list) or not value:
        return _Slots(0, _leaf_count(node, depth), missing=(unfilled,), empty=(unfilled,))
    if not _counted_properties(items):  # array of scalars: one slot, filled by any populated element
        if any(_is_populated(v) for v in value):
            return _Slots(1, 1)
        return _Slots(0, 1, missing=(unfilled,), empty=(unfilled,))
    slots = _Slots(records=((path, len(value)),))
    for row in value:
        slots += _schema_slots(items, row if isinstance(row, Mapping) else {}, path, depth + 1)
    return slots


def _schema_slots(node: Mapping[str, Any], value: Any, path: str, depth: int) -> _Slots:
    """The field-slots of ``value`` against schema ``node``."""
    if depth >= _SCHEMA_MAX_DEPTH:
        return _slot(node, value, path)
    if node.get("type") == "array":
        return _array_slots(node, value, path, depth)
    counted = _counted_properties(node)
    if not counted:
        if isinstance(node.get("properties"), Mapping) and node.get("required") == []:
            return _Slots()  # every field optional: nothing to fill
        return _slot(node, value, path)
    if value is None and _allows_null(node):
        return _slot(node, value, path)
    obj = value if isinstance(value, Mapping) else {}
    slots = _Slots()
    for name, prop in counted:
        child = f"{path}.{name}" if path else name
        nested = prop.get("type") == "array" or bool(_counted_properties(prop))
        if name not in obj:
            leaves = _leaf_count(prop, depth + 1) if nested else 1
            slots += _Slots(0, leaves, missing=(child,), absent=(child,))
        elif nested:
            slots += _schema_slots(prop, obj.get(name), child, depth + 1)
        else:
            slots += _slot(prop, obj.get(name), child)
    return slots


def schema_declared(output_schema: Mapping[str, Any] | None) -> TypeGuard[Mapping[str, Any]]:
    return isinstance(output_schema, Mapping) and (
        (isinstance(output_schema.get("properties"), Mapping) and bool(output_schema["properties"]))
        or output_schema.get("type") == "array"
    )


def root_schema(schema: Mapping[str, Any] | None, _depth: int = 0) -> Mapping[str, Any] | None:
    """The schema an answer's root follows: a local ``$ref`` resolved (``#/$defs/...``), and of ``anyOf`` /
    ``oneOf`` / ``allOf`` the first branch that declares fields (what pydantic emits for a RootModel)."""
    node = schema
    if _depth > 8:  # a branch that refers back to itself: never a loop
        return node
    for _ in range(8):  # a ref chain, never a loop
        if not isinstance(node, Mapping) or schema_declared(node):
            return node
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith("#/") and isinstance(schema, Mapping):
            target: Any = schema
            for part in ref[2:].split("/"):
                target = target.get(part) if isinstance(target, Mapping) else None
            node = target
            continue
        branches = [b for key in ("allOf", "anyOf", "oneOf") for b in node.get(key) or [] if isinstance(b, Mapping)]
        resolved = [
            root_schema({**schema, **b}, _depth + 1) if "$ref" in b and isinstance(schema, Mapping) else b
            for b in branches
        ]
        declared = [b for b in resolved if schema_declared(b)]
        return declared[0] if declared else node
    return node


def _schema_type_name(node: Mapping[str, Any]) -> str:
    t = node.get("type")
    return "/".join(map(str, t)) if isinstance(t, list) else str(t or "value")


def expected_fields_text(output_schema: Mapping[str, Any]) -> str:
    """Expected-fields line of the schema_compliance prompt, for a declared schema (``schema_declared``).

    A declared schema without named fields (e.g. ``{"type": "array", "items": {"type": "string"}}``)
    is described by its root shape, e.g. ``(root): array of string``.
    """
    fields = _expected_fields(output_schema)
    if fields:
        return ", ".join(fields)
    if output_schema.get("type") == "array":
        items = output_schema.get("items")
        if isinstance(items, Mapping) and items.get("type"):
            return f"(root): array of {_schema_type_name(items)}"
        return "(root): array"
    return f"(root): {_schema_type_name(output_schema)}"


def _unwrap_envelope(value: Any, output_schema: Mapping[str, Any]) -> Any:
    """``value["content"]`` when ``value`` is an answer envelope (``{"content": {...}, "citations": [...], ...}``, as
    agents store their answers) that holds none of the schema's top-level fields itself; ``value`` otherwise. Only
    the field check reads the content: the judge reads the answer as given."""
    if not isinstance(value, Mapping) or not isinstance(value.get("content"), (Mapping, list)):
        return value
    props = output_schema.get("properties")
    if isinstance(props, Mapping) and set(props) & set(value):
        return value
    return value["content"]


_MAX_NAMES = 12  # fields named per list; the counts already say how many slots are short


def _counted_names(paths: tuple[str, ...], records: tuple[tuple[str, int], ...]) -> str:
    """Each field once, in order of first appearance, with "k of n records" when it is a field of an array's
    records (``paths`` repeats a path once per record it is short in). A field of a single object gets no count."""
    totals: dict[str, int] = {}
    for array, n in records:
        totals[array] = totals.get(array, 0) + n
    counts: dict[str, int] = {}
    for path in paths:
        counts[path] = counts.get(path, 0) + 1
    names = []
    for path, k in list(counts.items())[:_MAX_NAMES]:
        arrays = [a for a in totals if path.startswith(f"{a}.") or (a == "" and path != "(root)")]
        if arrays:
            n = totals[max(arrays, key=len)]
            names.append(f"{path} ({k} of {n} record{'' if n == 1 else 's'})")
        else:
            names.append(path)
    return ", ".join(names)


def schema_field_check(answer: str, output_schema: Mapping[str, Any], texts: SchemaFieldCheckText) -> str | None:
    """The field check the schema_compliance prompt gets, for a declared schema, in the wording of ``texts`` (the
    version's ``scoring.schema_field_check``). None when the answer is not JSON (the judge then reads it as is)."""
    value = _parse_answer_json(answer)
    if value is None:
        return None
    value = _unwrap_envelope(value, output_schema)
    if isinstance(value, list) and output_schema.get("type") != "array":
        # An object schema answered with [ {...} ] is scored on that object.
        value = value[0] if value and isinstance(value[0], Mapping) else {}
    slots = _schema_slots(output_schema, value, "", 0)
    text = texts.summary.format(filled=slots.populated, total=slots.total)
    if texts.empty:
        if slots.absent:
            text += texts.missing.format(missing=_counted_names(slots.absent, slots.records))
        if slots.empty:
            text += texts.empty.format(empty=_counted_names(slots.empty, slots.records))
        return text
    if nulls := list(dict.fromkeys(slots.nulls)):
        text += texts.allowed_nulls.format(count=len(slots.nulls), fields=", ".join(nulls[:12]))
    if missing := list(dict.fromkeys(slots.missing)):
        text += texts.missing.format(missing=", ".join(missing[:12]))
    return text
