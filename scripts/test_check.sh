#!/usr/bin/env bash
# Tests for scripts/check.sh and scripts/pre_commit_ruff.sh: builds small throwaway uv projects and checks what passes
# and what fails.
#   ./scripts/test_check.sh
set -uo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

# project <name> <pyproject extra>: a minimal locked uv project in $work/<name>.
project() {
  local dir="$work/$1"
  mkdir -p "$dir"
  cat > "$dir/pyproject.toml" <<EOF
[project]
name = "$1"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = []
$2
EOF
  (cd "$dir" && uv lock --quiet)
}

expect() {  # expect pass|fail <name> <description>
  local want="$1" name="$2" what="$3" got
  if "$here/check.sh" "$work/$name" > "$work/$name.log" 2>&1; then got=pass; else got=fail; fi
  if [ "$got" = "$want" ]; then
    echo "ok   $what"
  else
    echo "FAIL $what (wanted $want, got $got)"; sed 's/^/     | /' "$work/$name.log"; failures=$((failures + 1))
  fi
}

# No tests, no shell scripts: compiles the code and passes (the empty-glob case).
project plain ""
echo "x = 1" > "$work/plain/mod.py"
expect pass plain "a project with no tests and no .sh files passes"

# No tests: a syntax error still fails.
project broken ""
echo "def f(:" > "$work/broken/mod.py"
expect fail broken "a syntax error fails a project with no tests"

# Tests that pass don't hide a syntax error in a file they don't import (a project without ruff).
project tested $'[dependency-groups]\ndev = ["pytest>=8"]'
mkdir -p "$work/tested/tests"
echo "def test_ok(): pass" > "$work/tested/tests/test_a.py"
echo "def f(:" > "$work/tested/untested_script.py"
expect fail tested "a syntax error in an untested file fails, even when the tests pass"

# A broken shell script fails.
project shell ""
printf 'if then\n' > "$work/shell/run.sh"
expect fail shell "a .sh file with a syntax error fails"

# Tests in tests_*/ folders run too, not only tests/.
project extra $'[dependency-groups]\ndev = ["pytest>=8"]'
mkdir -p "$work/extra/tests" "$work/extra/tests_runner"
echo "def test_ok(): pass" > "$work/extra/tests/test_a.py"
echo "def test_bad(): assert False" > "$work/extra/tests_runner/test_b.py"
expect fail extra "a failing test in tests_runner/ fails the project"

# A lockfile that doesn't match pyproject.toml fails.
project stale ""
echo "x = 1" > "$work/stale/mod.py"
sed -i.bak 's/dependencies = \[\]/dependencies = ["idna"]/' "$work/stale/pyproject.toml"
expect fail stale "a stale lockfile fails"

# mypy runs on its configured `files`, not on tests/.
project typed $'[dependency-groups]\ndev = ["pytest>=8", "mypy>=1.13"]\n[tool.mypy]\nstrict = true\nfiles = ["src"]'
mkdir -p "$work/typed/src" "$work/typed/tests"
printf 'def f(x: int) -> int:\n    return x\n' > "$work/typed/src/m.py"
printf 'def test_untyped():\n    assert 1\n' > "$work/typed/tests/test_m.py"
expect pass typed "mypy checks only its configured files"

# hook_repo <name>: a throwaway repo whose root is a ruff project, with the ruff hook in scripts/.
hook_repo() {
  project "$1" $'[dependency-groups]\ndev = ["ruff>=0.8"]\n[tool.ruff]'
  mkdir -p "$work/$1/scripts" "$work/$1/src/pkg"
  cp "$here/pre_commit_ruff.sh" "$work/$1/scripts/"
}

expect_hook() {  # expect_hook pass|fail <name> <description> <file>...: fail = non-zero exit or a file rewritten
  local want="$1" name="$2" what="$3" got=pass before
  shift 3
  before="$(cd "$work/$name" && cat "$@" | cksum)"
  if ! (cd "$work/$name" && ./scripts/pre_commit_ruff.sh "$@") > "$work/$name.log" 2>&1; then got=fail; fi
  if [ "$(cd "$work/$name" && cat "$@" | cksum)" != "$before" ]; then got=fail; fi
  if [ "$got" = "$want" ]; then
    echo "ok   $what"
  else
    echo "FAIL $what (wanted $want, got $got)"; sed 's/^/     | /' "$work/$name.log"; failures=$((failures + 1))
  fi
}

# The ruff hook maps src/ files to the root project (the nearest pyproject.toml), not to a folder named src.
hook_repo hook_src
printf 'import os\n' > "$work/hook_src/src/pkg/mod.py"
expect_hook fail hook_src "the ruff hook fails an unused import under src/" src/pkg/mod.py

# A file at the repo root is checked too.
hook_repo hook_root
printf 'import os\n' > "$work/hook_root/tool.py"
expect_hook fail hook_root "the ruff hook checks a file at the repo root" tool.py

# Clean files pass.
hook_repo hook_clean
printf 'x = 1\n' > "$work/hook_clean/src/pkg/mod.py"
printf 'y = 2\n' > "$work/hook_clean/tool.py"
expect_hook pass hook_clean "the ruff hook passes clean files" src/pkg/mod.py tool.py

if [ "$failures" -gt 0 ]; then echo "$failures failed"; exit 1; fi
echo "all passed"
