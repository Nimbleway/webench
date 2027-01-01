# OKR3 Router 1 Tool Choice

Date: 2027-01-01
Branch: `tsunade-data-generator-experiments`
PR: https://github.com/Nimbleway/webench/pull/81

## Goal

Prove whether Router 1 chooses the right primitive better than an assistant choosing tools itself.
This is a classification test, not an answer-quality test:

- Truth labels: frozen offline labels from paired primitive answers.
- Assistant side: first MCP tool choice extracted from an agent run.
- Router side: Candidate 5 `tool_table.json` and `stage2.json`.
- Metrics: accuracy, precision, recall, macro F1 and bottlenecks.

## Current Best Dataset

Use v2, not the earlier 19-row smoke:

- Suite: `/private/tmp/okr3-mixed-webench-suite-v2`
- Questions: `/private/tmp/okr3-mixed-webench-suite-v2/questions-exa.jsonl`
- SHA256: `81f40b22c5bd777ea95c7907ff73349da3e1e80d352508f13d30d0ef15c74c5a`
- Size: 34 questions
- Mix: 20 Search, 14 Research
- Source: `search_deep` plus two `research_deep` builds

Why this set is better:

- Search side passed the deep-source generator.
- Research side passed `question-generation fit`, so both model families estimated 3+ required pages.
- Prior Research pages were excluded before the top-up build.
- Overlap drops removed repeated Federal Register documents inside the merged set.

## Answer Collection State

Paired Exa primitive answers are already collected:

- Run: `runs/v3/okr3-mixed-webench-suite-v2-6f6a1ffe-okr3_mixed_v2_exa_pair`
- Search arm: 34/34 ok
- Research arm: 34/34 ok
- Judge dry-run: 68 answers to score

WebRouter MCP method-choice smoke is already collected:

- Run: `runs/agent/okr3-mixed-webench-suite-v2-a49464e5-gpt-6.2-astra.codex.webrouter-mcp-okr3-webrouter-mixed-v2-method`
- Answers: 34/34 ok
- Extracted choices: 34/34
- Output: `/private/tmp/okr3-webrouter-mixed-v2-method-choices.jsonl`

## Provisional Finding

Do not claim this as OKR3 yet. These labels are generated labels, not frozen judged labels.

On generated labels only:

- Assistant chose `research` for all 34 rows.
- Assistant macro F1: 0.292
- Candidate 5 table macro F1: 0.454
- Candidate 5 two-stage macro F1: 0.363

Useful interpretation:

- Assistant over-researches on this set.
- Candidate 5 table has signal, but misses both ways.
- Two-stage likely has a too-conservative research threshold.

## Bottlenecks To Retrain

`webench router tool-choice` now reports these directly:

- `research_precision`: add simple-search negatives that must not escalate.
- `research_recall`: add/upweight hard research positives.
- `stage2_threshold_too_conservative`: sweep the search-vs-research threshold on frozen labels before retraining.

It also reports a paired delta against the assistant baseline:

- `beats_assistant`: the Router 1 policy clears the assistant on macro F1.
- `no_clear_difference`: the observed lift is not strong enough; use the bottlenecks as retraining targets.
- `worse_than_assistant`: read the bottlenecks before any larger OKR run.

Current generated-label smoke, not claimable:

- `table` vs assistant: `+0.162` macro F1, CI `[-0.047, +0.311]`, no clear difference.
- `two_stage` vs assistant: `+0.071` macro F1, CI `[-0.126, +0.229]`, no clear difference.

If final frozen labels show the same pattern, do not say "we lost." The next training move is:

1. Freeze the false negatives where truth is `research` but Router 1 chose `search`.
2. Freeze the false positives where truth is `search` but Router 1 chose `research`.
3. Split those rows by generator source and feature pattern.
4. Sweep the Stage 2 threshold before retraining; only retrain if the sweep cannot recover both research recall and search precision.
5. Add new generator recipes from the failing slice: hard research positives and simple-search negatives.

## Blockers

Two keys are still missing from this shell:

- `VALAR_API_KEY`: needed to judge the 68 paired answers and freeze labels.
- `NIMBLE_API_KEY`: needed to run the competitor MCP assistant-choice baseline.

Do not publish a win/loss until both are done.

## Continue Command

Run this whenever a missing key lands:

```sh
/private/tmp/okr3_continue_after_keys.sh
```

The script is staged, so it can make partial progress:

1. With `VALAR_API_KEY`, it judges paired Exa Search/Research answers.
2. It freezes labels with `webench router freeze-labels`.
3. It audits labels with `question-generation audit-labels`.
4. With `NIMBLE_API_KEY`, it runs the Nimble MCP competitor baseline.
5. It extracts assistant choices.
6. It runs `webench router tool-choice`.
7. It prints the final precision/recall/F1 and bottleneck summary.
