"""Untrusted text (the question, the answer, the schema, tool results and the reports built from them) made safe to
put inside the prompts' data tags."""

import re

# The tags the prompts put untrusted text in. Any of them inside the text itself is neutralised, so the text can't
# close its tag and pass for the instructions around it.
DATA_TAGS = (
    "question", "answer", "expected_fields", "fact_check_report", "field_check", "output_schema", "requirements",
    "requirements_and_coverage", "tool_result",
)  # fmt: skip
_DATA_TAG = re.compile(rf"<(\s*/?\s*(?:{'|'.join(DATA_TAGS)})\b)", re.IGNORECASE)


def quote(text: str) -> str:
    """``text`` safe inside one of the prompts' data tags: each ``<`` that opens or closes one becomes ``&lt;``."""
    return _DATA_TAG.sub(r"&lt;\1", str(text))
