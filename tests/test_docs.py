"""The public docs: commands parse, links resolve, and private names stay out."""

import re
from pathlib import Path

from pydantic import ValidationError

from webench.cli.settings import Webench

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PRIVATE = re.compile(r"/Users/|AGENTS-\d+|s3://[A-Za-z0-9]")
LINK = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
COMMAND = re.compile(r"`([^`\n]+)`")
PLACEHOLDERS = (
    ("<tool>", "search"),
    ("<suite>", "v2-search"),
    ("<folder>", "runs/example"),
    ("--repeat-sample N", "--repeat-sample 2"),
    ("--seed S", "--seed 0"),
)


def _pages() -> list[Path]:
    return sorted(DOCS.glob("*.md"))


def _commands() -> list[str]:
    found = []
    for page in _pages():
        for raw in COMMAND.findall(page.read_text()):
            if "webench" not in raw:
                continue
            text = raw.removeprefix("uv run ").removeprefix("webench ").strip()
            for old, new in PLACEHOLDERS:
                text = text.replace(old, new)
            if "--" not in text and text != "datasets":
                continue
            found.append(text)
    return found


def test_documented_commands_parse() -> None:
    assert _commands()
    for command in _commands():
        try:
            Webench(_cli_parse_args=command.split())
        except ValidationError as error:
            raise AssertionError(f"{command}: {error}") from error


def test_doc_links_resolve() -> None:
    for page in _pages():
        for target in LINK.findall(page.read_text()):
            if target.startswith(("http://", "https://", "#")):
                continue
            path = (page.parent / target.split("#", 1)[0]).resolve()
            assert path.is_file() or path.is_dir(), f"{page.name} links to {target}"


def test_public_docs_name_no_private_path_or_ticket() -> None:
    for page in _pages():
        assert PRIVATE.search(page.read_text()) is None, page.name


def test_methodology_records_a_dated_changelog_and_how_chart_questions_are_picked() -> None:
    text = (ROOT / "docs" / "methodology.md").read_text()
    assert re.search(r"^## Changelog$", text, re.M)
    assert re.search(r"\d{4}-\d{2}-\d{2}", text.split("## Changelog", 1)[1])
    assert "top150" in text


def test_public_audit_skill_links_only_references_in_the_repo() -> None:
    skill = ROOT / ".agents" / "skills" / "audit-public-changes"
    pages = [skill / "SKILL.md", *sorted((skill / "references").glob("*.md"))]
    assert "name: audit-public-changes" in pages[0].read_text()
    named = {name for page in pages for name in re.findall(r"references/([A-Za-z0-9_.-]+\.md)", page.read_text())}
    missing = sorted(name for name in named if not (skill / "references" / name).is_file())
    assert missing == []


def test_owned_questions_stay_out_of_the_public_tree() -> None:
    attrs = (ROOT / ".gitattributes").read_text()
    assert "data_sets/webrouter-v1/ export-ignore" in attrs
    docs = "\n".join(page.read_text() for page in _pages())
    assert "test_owned" not in docs
