#!/usr/bin/env bash
# Check one uv project the same way CI does: ./scripts/check.sh <folder>
# <folder> is relative to the repo root (cli, judge, ...) or an absolute path.
#
# Every folder with a pyproject.toml is a project. What runs follows from what the project configures:
#   - uv sync --locked (the lockfile must match pyproject.toml)
#   - ruff check, and ruff format --check, when pyproject.toml has [tool.ruff] / [tool.ruff.format]
#   - mypy, when it has [tool.mypy]: its own `files` if set, else src/ and tests/
#   - pytest on tests/ and any tests_*/ folder, when there are tests
#   - without [tool.ruff]: compile every .py file, so a syntax error in a file no test imports still fails
#   - bash -n on every .sh file
# No step needs a key or the network beyond installing packages.
set -euo pipefail
shopt -s nullglob

project="${1:?usage: scripts/check.sh <project folder>}"
case "$project" in
  /*) cd "$project" ;;
  *) cd "$(dirname "$0")/../$project" ;;
esac
name="$(basename "$PWD")"
config=pyproject.toml
has() { grep -q "^\[$1\]" "$config"; }
step() { echo "::group::$name: $*"; "$@"; echo "::endgroup::"; }

step uv sync --locked --quiet

if has "tool.ruff"; then
  step uv run --quiet ruff check .
  if has "tool.ruff.format"; then step uv run --quiet ruff format --check .; fi
fi

if has "tool.mypy"; then
  if sed -n '/^\[tool.mypy\]/,/^\[/p' "$config" | grep -q "^files *="; then
    step uv run --quiet mypy
  elif [ -d tests ]; then
    step uv run --quiet mypy src tests
  else
    step uv run --quiet mypy src
  fi
fi

test_dirs=()
for d in tests tests_*/; do [ -d "$d" ] && test_dirs+=("${d%/}"); done
if [ "${#test_dirs[@]}" -gt 0 ]; then
  step uv run --quiet pytest -q "${test_dirs[@]}"
fi
if ! has "tool.ruff"; then  # without ruff, nothing else reads the files tests don't import
  step uv run --quiet python -m compileall -q -x '/\.venv/' .
fi

for s in *.sh scripts/*.sh; do bash -n "$s"; done
echo "$name: ok"
