# Limitations

Read this before quoting a number from a webench run.

## The judge

The judge is an LLM ([web-evals](../judge/)). It checks claims on the live web, and it can still be wrong.
`uv run webench judge --run <folder> --repeat-sample N --seed S` scores a sample of answers again.
`uv run webench board --run <folder>` then writes `judge_noise.json`. Per tool, the per-answer SD is the sample SD
of the pass differences over √2, for repeated test-split answers only. Each pass is (mean − 1) / 9 over that tool's
fixed dimensions: extract uses factual accuracy, coverage and hallucination. Search adds sources cited. Research
adds result quality. The `judge-check` reports count a gap past noise above 1.96 × √2 × SD. Board `quality` is the
mean / 10 over every scored dimension except `schema_compliance`, so do not compare a board gap with this SD.

## The answer writer

Search answers, and the research answers of `exa.research@*.reader`, are written by one model from the results
(`[answer_writer]` in `vendor_configs.toml`). Unless its `temperature` is 0, it samples, so the same results can give
a different answer and a different score. A repeat pass judges the same answer again: it measures the judge's noise,
not the writer's. Scores from runs with another writer setting are not comparable.

## This run, not every deployment

Latency is the call's elapsed time as WebRouter reports it, else measured locally, from the machine that ran them.
It compares the configs in the run. It is not a promise about another region, another day, or a hosted product.

How a vendor config's cost is recorded is in [Methodology](methodology.md). For those configs, cost and latency are
over answered questions, so a `vendor_error` is left out of both. `cost_source` and `measured_cost_share` show how
much of that cost was measured. A negotiated rate changes the cost axis only. An agent config's cost is per asked
question, failed answers included. Its latency is over answered questions, per answer, summed over its steps.

## Coverage

The headline `quality` and `tier` count a `vendor_error` as 0, so a config that fails most questions ranks low there.
`quality_scored` and `tier_both_scored` use scored answers only, and that view is the one a failing config can flatter.
`uv run webench check --run <folder>` reports the answered and judged shares; read those before reading the quality.

`source_feed` names each question's feed. `data_sets/webrouter-v2/README.md` describes them. A lead that exists in
only one feed is a lead on that feed.

## The site

webench.net's current scores were not produced by this repo. Do not quote a number from this repo as the site's
number, or the other way around.
