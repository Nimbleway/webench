#!/usr/bin/env bash
# The pre-commit ruff hook: ./scripts/pre_commit_ruff.sh <file>...  (paths relative to the repo root)
# Each file belongs to the nearest folder at or above it that has a pyproject.toml, the repo root `.` included. Each
# such project's own locked ruff runs on its files under check.sh's rules (check when pyproject.toml has [tool.ruff],
# format when it also has [tool.ruff.format]), fixing instead of only reporting. A stale uv.lock fails, as in
# check.sh. `uv run` only adds what is missing, so extras a developer installed stay.
set -euo pipefail

cd "$(dirname "$0")/.."

project_of() {  # project_of <file>: its project folder, `.` for the repo root
  local dir
  dir="$(dirname "$1")"
  while [ "$dir" != "." ] && [ ! -f "$dir/pyproject.toml" ]; do dir="$(dirname "$dir")"; done
  echo "$dir"
}

pairs="$(for f in "$@"; do printf '%s\t%s\n' "$(project_of "$f")" "$f"; done)"
status=0
while IFS= read -r -u 3 project; do
  config="$project/pyproject.toml"
  [ -f "$config" ] && grep -q '^\[tool\.ruff\]' "$config" || continue
  files=()
  while IFS=$'\t' read -r owner f; do
    if [ "$owner" = "$project" ]; then files+=("${f#"$project"/}"); fi
  done <<< "$pairs"
  uv run --locked --quiet --directory "$project" ruff check --fix --force-exclude "${files[@]}" || status=1
  if grep -q '^\[tool\.ruff\.format\]' "$config"; then
    uv run --locked --quiet --directory "$project" ruff format --force-exclude "${files[@]}" || status=1
  fi
done 3< <(cut -f1 <<< "$pairs" | sort -u)
exit "$status"
