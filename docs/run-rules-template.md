# Run rules

Rules for one study, written before any answer exists. Do not edit a rule after the first billed call. A later
change is a dated addendum at the bottom, with the reason.

## Comparison

What comparison this run answers, in one sentence. Name the configs, the suite, and the judge version.

## Suite and split

- Which suite (`webench datasets` lists them), and which split.
- What is excluded, and why. A question is not kept or dropped because of its own score.

## Arms

The vendor configs, the agent arms if this is an agent run, and the budget for each. Fixed here, not chosen after
seeing scores.

## Stages

A failed gate stops the next stage. Fill the sizes before the run. `webench check --run <folder>` is the health
gate; its thresholds are `release.toml`.

| Stage | Size | Gate |
|---|---|---|
| dry run | the suite, no billed call | `webench run <tool> --suite <suite> --dry-run` exits 0 (all checks `ok`, including the judge's). `<tool>` is `search` or `research`. |
| probe |  | answered and judged shares pass `webench check --run <folder> --stage probe` |
| full |  | `webench check --run <folder>` with the default thresholds |

Quality differences are reported. They are not a gate unless this table says so.

## Report

What `webench board` must show: quality with its 95% interval (the normal approximation, not the bootstrap used
for differences), cost per answered question for a vendor config, median latency, and the tiers.

Say which command writes each of those (`docs/methodology.md`).

## Addenda

**YYYY-MM-DD.** What changed, and why. The rules above stay as they were.
