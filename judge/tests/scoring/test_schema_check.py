"""schema_compliance: the code-computed field check the judge reads, and how the dimension is scored."""

from __future__ import annotations

import json

import pytest

from fakes import V1, RecordingJudge
from web_evals.scoring import replies, schema_check, scorer
from web_evals.scoring.judge_version import SchemaFieldCheckText
from web_evals.types import Dimension

COMPANIES = {
    "type": "object",
    "properties": {
        "companies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "website": {"type": "string"}},
                "required": ["name", "website"],
            },
        }
    },
    "required": ["companies"],
}
STRINGS = {"type": "array", "items": {"type": "string"}}


# The one-list wording (no ``empty`` text): a version file without the absent/empty split renders this way. Most
# tests below pin the counting itself, so they read it; the split is pinned by the tests at the end of this file.
ONE_LIST = SchemaFieldCheckText(
    summary="Deterministic schema check: {filled}/{total} required field-slots populated.",
    missing=" Missing/empty: {missing}.",
    block=V1.scoring.schema_field_check.block,
)


def check(answer: str, schema: dict) -> str | None:
    return schema_check.schema_field_check(answer, schema, ONE_LIST)


def check_v1(answer: str, schema: dict) -> str | None:
    return schema_check.schema_field_check(answer, schema, V1.scoring.schema_field_check)


def _full(text: str | None, slots: int) -> bool:
    """Whether the field check found every one of ``slots`` required field-slots populated."""
    return text == f"Deterministic schema check: {slots}/{slots} required field-slots populated."


def test_top_level_array_of_strings() -> None:
    schema = {"type": "object", "properties": {"answer": {"type": "array", "items": {"type": "string"}}}}
    assert _full(check(json.dumps({"answer": ["Acme", "Globex"]}), schema), 1)


def test_scalar_next_to_array_counted_once() -> None:
    schema = {
        "type": "object",
        "properties": {"total": {"type": "integer"}, **COMPANIES["properties"]},
        "required": ["total", "companies"],
    }
    answer = json.dumps(
        {"total": 2, "companies": [{"name": "A", "website": "a.com"}, {"name": "B", "website": "b.com"}]}
    )
    assert _full(check(answer, schema), 5)


def test_nested_arrays_of_objects_are_checked() -> None:
    schema = {
        "type": "array",
        "items": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "executives": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"person": {"type": "string"}, "title": {"type": "string"}},
                    },
                },
            },
        },
    }
    full = json.dumps([{"name": "A", "executives": [{"person": "Ada", "title": "CEO"}]}])
    hollow = json.dumps([{"name": "A", "executives": [{"person": "", "title": ""}]}])
    assert _full(check(full, schema), 3)
    assert check(hollow, schema) == (
        "Deterministic schema check: 1/3 required field-slots populated. "
        "Missing/empty: executives.person, executives.title."
    )


def test_empty_optional_field_costs_nothing() -> None:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "candidates": {"type": "array", "items": {"type": "string"}}},
        "required": ["name"],
    }
    assert _full(check(json.dumps({"name": "Acme", "candidates": []}), schema), 1)


def test_missing_required_field_still_costs() -> None:
    answer = json.dumps({"companies": [{"name": "A", "website": ""}, {"name": "B", "website": "b.com"}]})
    text = check(answer, COMPANIES)
    assert text == "Deterministic schema check: 3/4 required field-slots populated. Missing/empty: companies.website."


@pytest.mark.parametrize(
    ("answer", "schema", "facts"),
    [
        (
            json.dumps({"companies": [{"name": "A", "website": "a.com"}]}),
            COMPANIES,
            "2/2 required field-slots populated.",
        ),
        (
            json.dumps({"name": "A", "hq": "NYC"}),
            {"type": "object", "properties": {"name": {}, "hq": {}}},
            "2/2 required field-slots populated.",
        ),
        (json.dumps({"companies": []}), COMPANIES, "0/2 required field-slots populated. Missing/empty: companies."),
        ("[]", STRINGS, "0/1 required field-slots populated. Missing/empty: (root)."),
        ('["a"]', STRINGS, "1/1 required field-slots populated."),
    ],
    ids=["array-of-objects", "flat-full", "empty-array", "empty-strings", "strings"],
)
def test_field_check_counts(answer: str, schema: dict, facts: str) -> None:
    assert check(answer, schema) == f"Deterministic schema check: {facts}"


def test_reads_json_before_the_sources_block() -> None:
    answer = json.dumps({"companies": [{"name": "A", "website": "a.com"}]}) + "\n\nSources:\n[1] A — https://a.com"
    assert _full(check(answer, COMPANIES), 2)


def test_prose_answer_has_no_field_check() -> None:
    assert check("Acme's website is acme.com", COMPANIES) is None


def _score(answer: str, schema: dict | None) -> tuple[dict, list[str]]:
    """The schema_compliance entry and the schema_compliance prompts sent."""
    judge = RecordingJudge(schema_compliance=replies.DimensionGrade(score=6.0, text="judged"))
    blob = scorer.score_answer(
        question="q",
        answer=answer,
        output_schema=schema,
        grade=judge,
        version_file=V1,
    )
    return blob["schema_compliance"], [p for d, p in judge.prompts.items() if d == "schema_compliance"]


def test_judged_with_the_exact_field_check() -> None:
    answer = json.dumps({"companies": [{"name": "A", "website": ""}]}) + "\n\nSources:\n[1] A — https://a.com"
    grade, prompts = _score(answer, COMPANIES)
    assert grade.score == 6.0 and len(prompts) == 1
    assert "Field check (computed by code" in prompts[0]
    assert "1/2 required field-slots populated" in prompts[0] and "companies.website" in prompts[0]


def test_prose_answer_is_judged_without_a_field_check() -> None:
    grade, prompts = _score("Acme's website is acme.com", COMPANIES)
    assert grade.score == 6.0 and "Field check" not in prompts[0]
    assert "<expected_fields>\ncompanies.name, companies.website\n</expected_fields>" in prompts[0]


def test_no_schema_is_not_applicable_without_a_judge_call() -> None:
    grade, prompts = _score("[]", None)
    assert grade == scorer.not_applicable_entry() and prompts == []


@pytest.mark.parametrize(
    ("answer", "facts"),
    [
        ("[]", "0/1 required field-slots populated"),
        (json.dumps(["a", "b"]), "1/1 required field-slots populated"),
        (
            json.dumps(["N/A"]),
            "0/1 required field-slots populated. Empty/null/placeholder (compliant, no data): (root).",
        ),
    ],
)
def test_array_of_strings_is_judged_with_root_shape_and_field_check(answer: str, facts: str) -> None:
    grade, prompts = _score(answer, STRINGS)
    assert grade == Dimension(score=6.0, text="judged", status="scored")
    assert len(prompts) == 1
    assert "<expected_fields>\n(root): array of string\n</expected_fields>" in prompts[0]
    assert "Field check (computed by code" in prompts[0] and facts in prompts[0]


def test_placeholder_values_populate_nothing_and_are_judged() -> None:
    judge = RecordingJudge(schema_compliance=replies.DimensionGrade(score=2.0, text="placeholder values"))
    blob = scorer.score_answer(
        question="q",
        answer=json.dumps(["N/A", "unknown"]),
        output_schema=STRINGS,
        grade=judge,
        version_file=V1,
    )
    assert blob["schema_compliance"].score == 2.0 and blob["schema_compliance"].text == "placeholder values"
    prompt = judge.prompts["schema_compliance"]
    assert (
        '"unknown"' in prompt
        and "0/1 required field-slots populated. Empty/null/placeholder (compliant, no data): (root)." in prompt
    )


@pytest.mark.parametrize(
    ("schema", "text"),
    [
        (STRINGS, "(root): array of string"),
        ({"type": "array", "items": {"type": ["number", "null"]}}, "(root): array of number/null"),
        ({"type": "array"}, "(root): array"),
        ({"type": "object", "properties": {"name": {"type": "string"}}}, "name"),
    ],
)
def test_expected_fields_text_describes_a_declared_schema(schema: dict, text: str) -> None:
    assert schema_check.expected_fields_text(schema) == text


@pytest.mark.parametrize("schema", [None, {}, {"type": "object", "properties": {}}])
def test_a_schema_without_fields_is_not_declared(schema: dict | None) -> None:
    assert not schema_check.schema_declared(schema)


ALLOWED_NULLS = " Allowed nulls (the schema permits null: not a violation, but no data):"


def test_a_null_the_schema_permits_is_no_violation_but_populates_nothing() -> None:
    schema = {"type": "object", "properties": {"name": {}, "phone": {"type": ["string", "null"]}},
              "required": ["name", "phone"]}  # fmt: skip
    assert check('{"name": "A", "phone": null}', schema) == (
        f"Deterministic schema check: 1/2 required field-slots populated.{ALLOWED_NULLS} 1 (phone)."
    )


NULLABLE = {"type": ["string", "null"]}


def test_an_all_null_answer_populates_nothing() -> None:
    names = [f"f{i}" for i in range(20)]
    schema = {"type": "object", "properties": dict.fromkeys(names, NULLABLE), "required": names}
    text = check(json.dumps(dict.fromkeys(names)), schema)
    assert text == (
        f"Deterministic schema check: 0/20 required field-slots populated.{ALLOWED_NULLS} 20 "
        "(f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11)."
    )


def test_a_null_and_a_placeholder_are_both_unpopulated_but_only_the_placeholder_is_missing() -> None:
    schema = {"type": "object", "properties": dict.fromkeys(["name", "hq", "phone", "ceo"], NULLABLE)}
    answer = {"name": "Acme", "hq": "Paris", "phone": None, "ceo": "N/A"}
    assert check(json.dumps(answer), schema) == (
        f"Deterministic schema check: 2/4 required field-slots populated.{ALLOWED_NULLS} 1 (phone). Missing/empty: ceo."
    )


def test_a_null_the_schema_does_not_permit_is_missing() -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "hq": {"type": "string"}}}
    assert check('{"name": "Acme", "hq": null}', schema) == (
        "Deterministic schema check: 1/2 required field-slots populated. Missing/empty: hq."
    )


def test_nulls_in_rows_are_counted_per_row() -> None:
    schema = {"type": "array", "items": {"type": "object", "properties": {"name": NULLABLE, "site": NULLABLE}}}
    answer = [{"name": "A", "site": None}, {"name": None, "site": None}]
    assert check(json.dumps(answer), schema) == (
        f"Deterministic schema check: 1/4 required field-slots populated.{ALLOWED_NULLS} 3 (site, name)."
    )


@pytest.mark.parametrize("placeholder", ["N/A", "n/a", " - ", "—", "unknown", "TBD", "null"])
def test_a_placeholder_populates_nothing(placeholder: str) -> None:
    schema = {"type": "object", "properties": {"ceo": {"type": "string"}}}
    assert check(json.dumps({"ceo": placeholder}), schema) == (
        "Deterministic schema check: 0/1 required field-slots populated. Missing/empty: ceo."
    )


@pytest.mark.parametrize("value", [0, False, "0", "Nonesuch Ltd", "-5"])
def test_a_real_value_populates_its_field(value: object) -> None:
    schema = {"type": "object", "properties": {"v": {}}}
    assert _full(check(json.dumps({"v": value}), schema), 1)


@pytest.mark.parametrize(
    ("answer", "empty"),
    [
        ("", True),
        (" \n\t", True),
        ("null", True),
        ("{}", True),
        ("[]", True),
        ('""', True),
        ('{"a": null, "b": "", "c": [], "d": {}, "e": "N/A", "f": [{"g": null}]}', True),
        ('  [{"a": null}]  ', True),
        ('{"a": 0}', False),
        ('{"a": false}', False),
        ('{"a": null, "b": "x"}', False),
        ('{"a": null}\n\nNo data found for Acme.', False),
        ("N/A", False),
        ("I could not find it.", False),
    ],
)
def test_an_empty_answer_has_no_populated_value(answer: str, empty: bool) -> None:
    assert schema_check.is_empty_answer(answer) is empty


def test_json_nested_past_what_python_decodes_is_an_answer_not_an_error() -> None:
    deep = "[" * 200_000 + "]" * 200_000
    with pytest.raises(RecursionError):
        json.loads(deep)  # the case this pins: Python can't decode it
    assert schema_check.is_empty_answer(deep) is False


def test_an_empty_required_list_asks_for_nothing() -> None:
    schema = {"type": "object", "properties": {"a": {}, "b": {}}, "required": []}
    assert check("{}", schema) == "Deterministic schema check: 0/0 required field-slots populated."


def test_a_ref_rooted_schema_is_scored_like_the_same_schema_inlined() -> None:
    ref_rooted = {"$ref": "#/$defs/Company", "$defs": {"Company": COMPANIES}}
    any_of = {"anyOf": [{"$ref": "#/$defs/Company"}, {"type": "null"}], "$defs": {"Company": COMPANIES}}
    answer = '{"companies": [{"name": "A", "website": ""}]}'
    inlined = _score(answer, COMPANIES)
    assert _score(answer, ref_rooted) == inlined
    assert _score(answer, any_of) == inlined
    assert inlined[0].status == "scored"


ROW = {"companies": [{"name": "A", "website": "a.com"}]}


@pytest.mark.parametrize(
    ("answer", "schema", "slots"),
    [
        ({"content": ROW, "citations": [{"url": "https://a.com"}]}, COMPANIES, 2),
        ({"content": ["a", "b"], "citations": []}, STRINGS, 1),
    ],
    ids=["object-content", "array-content"],
)
def test_an_answer_envelope_is_checked_on_its_content(answer: dict, schema: dict, slots: int) -> None:
    assert _full(check(json.dumps(answer), schema), slots)


def test_an_object_holding_a_schema_field_itself_is_not_unwrapped() -> None:
    assert check(json.dumps({"companies": None, "content": ROW}), COMPANIES) == (
        "Deterministic schema check: 0/2 required field-slots populated. Missing/empty: companies."
    )
    assert _full(check(json.dumps({"content": ROW}), COMPANIES), 2)


def test_a_plain_answer_is_checked_as_is() -> None:
    assert _full(check(json.dumps(ROW), COMPANIES), 2)
    assert check(json.dumps({**ROW, "content": {"companies": []}}), COMPANIES) == check(json.dumps(ROW), COMPANIES)


def test_a_content_field_of_the_schemas_own_is_not_unwrapped() -> None:
    schema = {
        "type": "object",
        "properties": {"title": {"type": "string"}, "content": {"type": "object"}},
        "required": ["title", "content"],
    }
    answer = {"title": "", "content": {"title": "inner", "content": {"x": 1}}}
    assert check(json.dumps(answer), schema) == (
        "Deterministic schema check: 1/2 required field-slots populated. Missing/empty: title."
    )


def test_the_judge_reads_an_envelope_answer_as_given() -> None:
    judge = RecordingJudge()
    answer = json.dumps({"content": ROW, "citations": []})
    scorer.score_answer(question="Q?", answer=answer, output_schema=COMPANIES, grade=judge, version_file=V1)
    prompt = judge.prompts["schema_compliance"]
    assert '"content"' in prompt and "2/2 required field-slots populated" in prompt


def test_none_is_an_answer_not_a_placeholder() -> None:
    # "Which countries ban X?" can be answered "none": a value, not a missing one.
    assert schema_check._is_populated("none") and schema_check._is_populated("None")


# v1.0 splits the unpopulated fields: absent from their record (a violation) apart from present but null, empty or a
# placeholder (compliant, no data), each with "k of n records" for a field of an array's records.
ABSENT = " Absent (violation): "
EMPTY = " Empty/null/placeholder (compliant, no data): "
PEOPLE = {
    "type": "object",
    "properties": {
        "companies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"name": {"type": "string"}, "ceo": NULLABLE, "hq": {"type": "string"}},
                "required": ["name", "ceo", "hq"],
            },
        }
    },
    "required": ["companies"],
}


def test_an_absent_field_is_listed_apart_from_an_empty_one() -> None:
    schema = {"type": "object", "properties": dict.fromkeys(["name", "hq", "ceo"], {"type": "string"})}
    assert check_v1(json.dumps({"name": "Acme", "hq": ""}), schema) == (
        f"Deterministic schema check: 1/3 required field-slots populated.{ABSENT}ceo.{EMPTY}hq."
    )


def test_a_null_and_a_placeholder_are_both_empty_not_absent() -> None:
    schema = {"type": "object", "properties": dict.fromkeys(["phone", "ceo"], NULLABLE)}
    assert check_v1(json.dumps({"phone": None, "ceo": "N/A"}), schema) == (
        f"Deterministic schema check: 0/2 required field-slots populated.{EMPTY}phone, ceo."
    )


def test_a_field_can_be_absent_in_one_record_and_empty_in_another() -> None:
    answer = {
        "companies": [
            {"name": "A", "hq": "X"},
            {"name": "B", "ceo": None, "hq": "N/A"},
            {"name": "C", "ceo": "Z", "hq": "Y"},
        ]
    }
    assert check_v1(json.dumps(answer), PEOPLE) == (
        f"Deterministic schema check: 6/9 required field-slots populated.{ABSENT}companies.ceo (1 of 3 records)."
        f"{EMPTY}companies.ceo (1 of 3 records), companies.hq (1 of 3 records)."
    )


def test_counts_are_per_field_across_an_arrays_records() -> None:
    answer = {"companies": [{"name": "A", "ceo": None, "hq": ""}, {"name": "B", "ceo": None, "hq": "Y"}]}
    assert check_v1(json.dumps(answer), PEOPLE) == (
        f"Deterministic schema check: 3/6 required field-slots populated."
        f"{EMPTY}companies.ceo (2 of 2 records), companies.hq (1 of 2 records)."
    )


def test_a_root_array_counts_its_records() -> None:
    schema = {"type": "array", "items": {"type": "object", "properties": {"name": NULLABLE}}}
    assert check_v1(json.dumps([{"name": "A"}, {"name": None}, {}]), schema) == (
        f"Deterministic schema check: 1/3 required field-slots populated.{ABSENT}name (1 of 3 records)."
        f"{EMPTY}name (1 of 3 records)."
    )


def test_a_single_object_gets_no_counts() -> None:
    schema = {"type": "object", "properties": {"name": {"type": "string"}, "hq": NULLABLE, "ceo": {"type": "string"}}}
    text = check_v1(json.dumps({"name": "Acme", "hq": None}), schema)
    assert text == f"Deterministic schema check: 1/3 required field-slots populated.{ABSENT}ceo.{EMPTY}hq."
    assert "record" not in text


def test_each_list_names_at_most_twelve_fields() -> None:
    names = [f"f{i}" for i in range(15)]
    schema = {"type": "object", "properties": dict.fromkeys(names, {"type": "string"}), "required": names}
    text = check_v1("{}", schema)
    assert text is not None and text.endswith(f"{ABSENT}" + ", ".join(names[:12]) + ".")


def test_without_the_split_wording_one_list_renders_as_before() -> None:
    answer = {"companies": [{"name": "A", "hq": "X"}, {"name": "B", "ceo": None, "hq": "N/A"}]}
    assert check(json.dumps(answer), PEOPLE) == (
        "Deterministic schema check: 3/6 required field-slots populated."
        f"{ALLOWED_NULLS} 1 (companies.ceo). Missing/empty: companies.ceo, companies.hq."
    )


def test_a_schema_whose_branch_refers_to_itself_does_not_recurse_forever() -> None:
    schema = {"$defs": {"X": {"anyOf": [{"$ref": "#/$defs/X"}]}}, "$ref": "#/$defs/X"}
    schema_check.root_schema(schema)  # returns, no RecursionError


def test_json_nested_past_what_python_decodes_is_an_answer() -> None:
    assert schema_check.is_empty_answer("[" * 100_000 + "]" * 100_000) is False
