# Explaining a benchmark result

`webench explain` says where one arm's gains and losses against another come from: which tools, providers and effort
levels it chose, how often, and how those choices relate to quality, total cost and response time. It reads saved
runs. It calls no vendor, model or judge.

It borrows one idea from SHAP: split a difference into parts that add up to it. It doesn't compute SHAP values, and its
output must not be called that.

## Running it

- `uv run webench explain --run runs/agent/ref --run runs/agent/later` explains webench run folders of one suite. The
  first is the reference. It also takes a vendor run folder (`runs/v3/`) or a validation stage's folder, which hold
  several arms: pass `--reference` to name the reference arm. Without it, a vendor run compares each vendor's higher
  tiers with its lowest.
- `uv run webench explain --input results/my-benchmark` explains any benchmark written in the input format below.
- `--verify <file>` compares the report with totals from the benchmark's own report, and exits 1 when one differs.
- `uv run webench board --run runs/v3/<folder>` and every judged `webench validate` stage write it without being asked.
  A board compares each vendor's higher tiers with its lowest, on the board's questions. A stage compares the candidate,
  and the agent alone, with the base. With nothing to compare, the command says so and finishes.
- `uv run webench check --rules harness-health --run runs/agent/ref --run runs/agent/later` writes the same report for
  each pair as `explain-vs-<first>.md` and `.json`, in the later run's folder. The verdicts print first; a report that
  can't be made or written is named after them and doesn't change the exit code.

A worked example with invented data is in
[the explain-benchmark skill](../.agents/skills/explain-benchmark/examples/synthetic/).

## What each kind of statement means

| Section | Kind | What it supports |
|---|---|---|
| 1. Results | measured difference on the same questions | "This arm scored higher, cost less or answered faster here." When the contrast names the one thing that varies, the difference is that thing's effect. Otherwise it belongs to the whole arm |
| 1. Without each setup | the same differences, with one setup left out in turn | "The gain in quality rests on one setup." A verdict that changes is marked |
| 1. Answers finished | measured share, and a descriptive score | "This arm finished more answers." The score of the pairs both arms finished only describes them: they are selected |
| 1. Rerun noise and room to improve | estimates from repeats | "Choosing the better arm per question could add about 1 point." Not how good a better answer could be |
| 2. What a changed condition did | measured difference of differences | "The longer deadline closed the gap." Only the condition changed |
| 3. What each arm ran | counts | Calls, failures, retries, polling, paging and model turns, as the traces have them |
| 3. Time on the web | measured seconds, and an upper bound | "Calls waited 3 s for each other." What running them side by side would save is a bound, not a measurement |
| 3. New tokens | counts | Search text, page text, paging, polling and markup that web results added to the context |
| 4. Where the cost and time differences come from | exact accounting | "Search cost fell by $0.02 and model cost rose by $0.05"; "page reads took 10 s more." The parts add up to the change |
| 5. What goes with better or worse answers | observation | "The gap is largest where it ran research." Not that research caused it: an arm picks its tools after seeing the question |
| 6. Bottlenecks to test next | measured losses | Only measures with a worse verdict, and the next one-change test that could explain them |
| 7. Matched examples | illustration | What the largest gains and losses looked like |
| 8. Record | provenance | How it counts, versions, prices, exclusions, and what the traces don't say |

A table with no data for it is left out: no start times means no time table. The report's last section lists what the
traces didn't record, and the contrasts and shifts that had no question to compare.

Each verdict (`better`, `worse`, `no clear difference`) reads one 95% interval. None is adjusted for the number of
measures, so a benchmark's own pre-registered test decides its claims. "No clear difference" isn't proof of no
difference.

## The arithmetic

- **Total cost change** = web cost change + model cost change, over the pairs whose costs are all known.
- **Web cost change** is split by kind of call (tool or method, provider, effort). Web cost that no call accounts for
  has its own row.
- **Volume and price:** a cost is units per answer times cost per unit. With units `n` and unit cost `c`, the part from
  volume is `(n1 - n0) * (c1 + c0) / 2` and the part from price `(c1 - c0) * (n1 + n0) / 2`. They add up exactly.
- **Response time change** is split by kind of work (method, paging, polling), in all and within each setup, over the
  pairs whose every call has a start and a duration. A second when several kinds ran is shared equally among them. The
  seconds when no call ran are the agent's own. It says which work the time went to, not what would be saved without it.
- **The quality gap** is split over groups that don't overlap (what the later arm ran, question type, setup). A
  group's share is its summed difference over all pairs, so the shares add up to the gap.
- The report checks these sums and prints any that fail. `webench explain` then exits 1.

### Time on the web

By arm and setup, per answer, over the answers whose every call has a start and a duration. Refused calls never ran and
take no time.

- **Web work** (measured): the calls' own seconds, added up.
- **On the clock** (measured): seconds during which at least one call ran. Below web work, calls overlapped.
- **Waited to start** (measured): `start_s - issued_s`, added up over calls. Shown only when every call has both. It holds
  any delay before the start, not only waiting for another call.
- **Most saved** (upper bound for the groups found): how much sooner each group of calls issued together would have ended
  had they all started with the first, each taking as long as it did. Real calls may slow each other down, and an answer
  may not end sooner by as much.
- **Issued together** means issued before the first of the group returned. Without issue times it is a guess: calls that
  overlap, or start within 0.25 s of the last one's end. A fast agent step can join two groups, and a slow queue can split
  one, so the figure is then an estimate and not a strict bound.

### New tokens

webench's harness runs log each call's start and the size of its result, so their reports have the time and token tables,
but not when the agent issued a call. Runs from before that have neither.
Tokens are the logged characters divided by 4.

Each result's tokens count once, when they arrive, and not again each time the model rereads the context. So they don't
add up to `tokens`, which counts every turn. A working call is search text when its method (or tool, with no method) is
`search`, and page text when it is `extract` or `browse`. Pages and polls have their own columns by `role`, and the rest,
failed calls included, is "other". Markup is taken out of the other columns. When a page's markup wasn't counted, no
markup figure is shown and it stays where it is.

### Repeats

When questions were asked in two repeats or more, on the headline score and over the questions scored on both sides in at
least two of them:

- **An arm against itself:** the SD of one answer's score between repeats of the same question and setup, pooled.
- **True gap variance:** the covariance, over questions and setups, of the gaps from different repeats. Each repeat's noise
  is independent, so what they share is the true gap. This needs independent repeats: a cached answer or a copied score
  makes noise look true. It can fall below 0 by chance.
- **Choosing per question:** what is gained over always using one arm by taking the other where it won. The choice is made
  on one repeat and scored on another, so luck in the first isn't counted as a gain. One repeat is a noisy guide, so a
  perfect choice gains at least this on average, and at most the "at most" figure, which picks and scores on the same
  repeat.
- This limits **choosing between these two arms**. It says nothing of what a better answer than either could reach.

## The input format

A folder with two files. [explain.schema.json](explain.schema.json) is their JSON Schema, generated from
`webench/explain/models.py`; a test fails when the two differ. To regenerate it:

```sh
uv run python -m webench.explain.models > docs/explain.schema.json
```

`manifest.json` says what was compared and how the benchmark counts:

| Field | What it holds |
|---|---|
| `benchmark`, `dataset` | names for the title |
| `arms` | each arm's name and what it is |
| `metrics` | the quality scores, the headline first. None may take the name of one of the report's own measures. `failed_score` is what a failed answer counts (`null` leaves it out), and `unscored` says whether an unjudged one is left out or counts 0 |
| `contrasts` | pairs of arms. `varies` names the one thing that differs, only when a single thing does; `also_differs` lists the rest |
| `shifts` | optional: a contrast under two conditions, such as two deadlines |
| `methodology` | the bootstrap's `seed` and `resamples`, the `percentiles` rule, `min_pairs`, and notes |
| `versions`, `pricing`, `exclusions`, `limits` | what the report records: versions, how each cost was priced and when, what was left out and why, and known caveats |

`answers.jsonl` holds one answer per line: `question_id`, `arm`, `setup` (the agent and model), `condition` (what the arms
were held to), `repeat`, `status` (`ok`, `failed`, `timeout`), `scores`, `web_cost_usd`, `model_cost_usd`, `latency_s`,
`model_turns`, `tokens`, `budget_usd`, `deadline_s`, `error` (why it failed, shown beside a matched example) and
`calls`. Each call has its `tool`, `method`, `provider`, `effort`,
`role` (`work`, `poll` or `page`), `status` (`ok`, `error`, `refused`), `cost_usd`, `latency_s` and `provider_retries`.

These call fields are optional. Each fills a table of its own:

| Field | What it holds |
|---|---|
| `start_s` | when the call started running, in seconds from the answer's start. With `latency_s`, it gives the time on the clock |
| `issued_s` | when the agent issued it, on the same clock, never after `start_s` |
| `result_tokens` | tokens its result added to the model's context |
| `markup_tokens` | of those, link and image markup inside the text (URLs, brackets, image tags) |
| `zero_cost` | only with `cost_usd` 0: `free`, or `unknown` when the call was logged at $0 because its price wasn't known |

**Free or unknown:** a `cost_usd` of 0 says the call was free. When the price isn't known, leave `cost_usd` out. Use
`zero_cost: "unknown"` when the benchmark's own totals already count the call as $0 and this report must match them: the
numbers stay, and the report opens with a warning that the arm's cost is a lower bound. Working calls at $0 with no
`zero_cost` are listed with what the traces don't say.

Leave a value out, or `null`, when the trace doesn't have it. The report lists it as missing. A guess or a 0 would be
counted as a fact.

`--verify` takes a JSONL of reference totals: `subject` (an arm, a contrast or a shift), `condition` (for a shift,
`<from> -> <to>`), `measure`, `value`, and optionally `low`, `high` and `tolerance`. Measures are the metric names,
`total_cost_usd`, `web_cost_usd`, `model_cost_usd`, `latency_s`, and for an arm also `latency_p50_s`, `latency_p90_s` and
`web_calls`.

## Keeping a benchmark's methodology

- **Pairing:** answers pair by setup, condition, question and repeat. An answer without a partner is counted and left
  out of the differences. An arm's own totals cover all its answers.
- **Aggregation:** every pair counts once, across setups.
- **Intervals:** a seeded percentile bootstrap that draws questions. All of one question's pairs are drawn together, so
  several models answering one question don't count as independent evidence.
- **Percentiles:** `nearest_rank` (webench's own), `floor_rank` or `count_rank`, because reports differ in this and a p90
  can move by seconds.

webench's run folders use its own rules: quality is 0-1, a failed answer counts 0 and an unjudged one is left out. A
vendor run counts the questions its board counts, the `test` split, and lists the others as left out. Each contrast names
the recorded settings that differ between its arms, the answer writer included where it writes the answers: one makes it
a controlled comparison. A validation folder that holds two candidates names each by its release or build. A web call the
harness's proxy never sent, over the budget or to a tool it doesn't offer, counts as `refused`.

## Limits

- webench's folders record effort levels, provider retries and the CLI's model turns only for runs made since this
  report was added, and only where the proxy or CLI states them. Older runs show them as missing.
- Seconds spent polling or paging are the calls' own. Calls made at once overlap.
- webench's folders record when a call started and the size of its result only for harness runs made since those were
  logged. They record no repeats, so that table needs the input format. They do record a stand-in price: an answered
  call at a stand-in price of $0 is marked `unknown`.
- A job's status call carries what the job cost beyond the price at its start. The report names that row
  `(poll: the job's settled cost)`; it isn't the price of asking.
- A model's built-in searches (the native arm) run inside its turns. They count as web calls of unknown cost, because
  their fees and time are already in the model's.
- Group comparisons in section 5 are often small. A group under `min_pairs` questions gets no interval.
