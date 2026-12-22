#!/usr/bin/env bash
# A small round with webench: check the setup, answer a few research prompts, judge them, write the board.
#
#   ./scripts/webench_example.sh <suite> [prompts] [run options]     # prompts default: 3
#   ./scripts/webench_example.sh path/to/dataset 3 --vendor-configs parallel.research@low,nimble.research@low
#
# Needs: vendor keys (~/.config/webrouter/*.env or the repo's .env) and the judge's keys (see .env.example).
# It spends real money: every research vendor config on each prompt (a high tier can take minutes). The run needs
# the key of each config it selects, and stops before any call when one is missing: pass --vendor-configs to run
# only the vendors you have keys for.
set -euo pipefail
cd "$(dirname "$0")/.."

suite="${1:?usage: $0 <suite or dataset folder> [prompts] [run options]}"
prompts="${2:-3}"
name="example-$(basename "$suite")-$(date -u +%Y%m%dT%H%M%SZ)"
options=("${@:3}")  # passed to both `webench run` lines
webench() { uv run --quiet webench "$@"; }

# 1. See what the run would do and cost, without a billed call. Its first line is the run's folder.
plan="$(webench run research --suite "$suite" --limit "$prompts" --name "$name" ${options[@]+"${options[@]}"} --dry-run)" \
  || echo "the dry run found problems below"
echo "$plan"
run_dir="$(head -n1 <<<"$plan")"
# With --dry-run in the options, stop here: the steps below call vendors and the judge, and write the board.
for option in ${options[@]+"${options[@]}"}; do
  [[ "$option" == --dry-run ]] && exit 0
done

# 2. Answer. Re-running this line resumes the same run.
webench run research --suite "$suite" --limit "$prompts" --name "$name" ${options[@]+"${options[@]}"}

# 3. Score every ok response not scored yet, then 4. write and print the board.
webench judge --run "$run_dir" || echo "some responses could not be scored; the first reason is above"
webench board --run "$run_dir"
