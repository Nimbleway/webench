---
name: explain-benchmark
description: Explain why one benchmark arm beat or lost to another - which tools, providers and effort levels it chose, where its web and model cost went, what polling, paging and extra model turns added, and matched examples of the largest gains and losses. Use after any run that compares arms (webench check --rules, a harness, vendor or validation run, or another benchmark's saved traces), or when asked "why did it win or lose", "where does the cost come from", or "what is the router doing differently". Reads saved runs only; it never needs a new paid evaluation.
---

# Explain a benchmark result

Turn saved runs into a report that separates what was measured, what is exact arithmetic, and what is only a
hypothesis. `docs/explain.md` has the input format and the arithmetic.

## 1. Get the numbers

webench run folders, the reference first:

```sh
uv run webench explain --run runs/agent/<reference> --run runs/agent/<later>
```

Look for one first. `webench board` and `webench validate` already write `explain.md`, in the run folder and in
`stages/<stage>/`. `webench check --rules` writes `explain-vs-<first>.md` for each pair, in the later run's folder.

Any other benchmark: write a small adapter that turns its traces into `manifest.json` and `answers.jsonl`, then

```sh
uv run webench explain --input <folder> --verify <folder>/reference.jsonl
```

Try it on the invented example:

```sh
uv run webench explain --input .agents/skills/explain-benchmark/examples/synthetic \
  --verify .agents/skills/explain-benchmark/examples/synthetic/reference.jsonl --out runs/explain-example
```

Its report is [examples/synthetic/explain.md](examples/synthetic/explain.md).

An adapter:

- keeps the benchmark's own pairing, failed-answer score, seed, resamples and percentile rule in `methodology`;
- names `varies` on a contrast only when one thing differs between the arms, and lists the rest in `also_differs`;
- leaves out what a trace doesn't say. Never fill an effort level, a retry count or a cost with a guess;
- marks status checks `poll` and further pages of a result `page`, so they aren't counted as new work;
- puts a job's cost on the call that started it, once;
- gives each call's `start_s`, `issued_s`, `result_tokens` and `markup_tokens` when the trace has them, for the tables of
  waiting and of new tokens;
- leaves out a cost it doesn't know, and marks a $0 that must stay as `zero_cost: "free"` or `"unknown"`;
- numbers reruns with `repeat`, and only independent ones: a cached answer isn't a rerun;
- lists every exclusion with its count and reason, and every price with its source and date.

## 2. Verify it before reading it

Take totals from the benchmark's original report, or from its own script, into `reference.jsonl` and pass `--verify`.
When one differs, find out why (rerun questions, prices settled later, another percentile rule) before using the
report. Don't widen `tolerance` to make it pass.

## 3. Write it up

Follow [references/report-template.md](references/report-template.md). Rules:

- **Report quality, total cost and time each on its own.** Any one of them can be the win. Say what it cost on the
  others. A cheaper arm of similar quality is a useful result.
- **Name the evidence for each claim:** *measured* (sections 1 and 2), *exact* (3 and 4), or *hypothesis* (5 and 6).
- **An association isn't a cause.** "Answers that used provider X scored higher" may only mean X got the easier
  questions. Compare the reference arm's score on the same questions first, then name the controlled run that would
  settle it: same questions, one choice changed.
- **Check what a verdict rests on.** Name the setup when leaving it out changes the verdict. Never present the score of the
  pairs both arms finished as the result.
- **Keep bounds as bounds.** "Most saved" is the most that running calls side by side could save. The gain from choosing
  per question limits choosing between these two arms, not a better answer.
- **Repeat a price warning.** When calls were logged at $0 with an unknown price, call the cost a lower bound.
- **"No clear difference" isn't "the same".** Claim equal quality only with a margin set before the run.
- **Never call these numbers SHAP values.** The splits add up, but nothing here computes SHAP.
- **State what is missing.** Say it when most calls have no effort level, instead of dropping the column.

## 4. Keep private data private

Traces, questions, answers and customer results stay in the gitignored `runs/` or outside the repo. Commit only generic
code and invented examples. The Markdown names question ids, setups, arms and trace labels: read it before sharing.
