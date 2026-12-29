# The run report

`webench release run` ends every finished run by writing `run_report.json` at the root of its `--out` folder, right after
`release_result.json`, and `webench release report` writes both again once the half and full stages have run. It says how the run ended and where each step's full record is. It copies no number a step's
own file holds: a reader opens that file. Every path in it is relative to the run folder.

The fields are defined by `RunReport` in `webench/api/run_report.py`. The JSON Schema in
[run-report.schema.json](run-report.schema.json) is generated from it, and a test fails when the two differ. To
regenerate it:

```sh
uv run python -m webench.api.run_report > docs/run-report.schema.json
```

## When it is written

| The run | `run_report.json` |
|---|---|
| passed, failed its gate, or stopped early (`incomplete`) | written, after `release_result.json` |
| unchanged: the candidate matches the baseline | written, with no validation stage |
| ran again on a folder whose result is finished and about the candidate and the pilot there and today's released tables | written again from the files on disk |
| stopped by an error | none: the last report is removed |
| refused before it asked a question | the last report is left as it was |
| a file the report points to is missing | none: the run stops with an error rather than write a partial report |
| `release report` refused: the candidate there isn't the one the result is about, or a file of it is missing or changed | the last report is left as it was |

## Fields

| Field | What it holds | Filled by |
|---|---|---|
| `schema_version` | `2`. A reader refuses a version it doesn't know | the report |
| `baseline` | the released version the candidate is compared with | the record step |
| `inputs` | path to `release_run.json`: training date and the sha256 of every input | the record step |
| `result` | path to `release_result.json`: the verdict, its counts and the notes of every stage's gate | the gate |
| `candidate` | path to `candidate/candidate.json`: each router file built, its sha256, replaced or kept | the build: tool table, depth model, provider table |
| `router_eval` | path to `candidate/router_eval.json`: accuracy and macro F1 per evaluation set, for the tool table and the depth model | the router eval |
| `boards` | sha256 of each judged board the provider table is trained on | the record step, from the boards given |
| `benchmark` | the benchmark the boards came from (`release run --benchmark`); `null` when boards were given or there are none | the benchmark |
| `benchmark.result` | path to `benchmark/benchmark_result.json`: `complete`, and where each tool's board was | the benchmark |
| `benchmark.location` | where the benchmark folder was uploaded (its `--results`), `null` when it wasn't; each board is under it at the path `benchmark_result.json` names | the benchmark |
| `benchmark.cost` | path to `benchmark/cost.json`: per tool, each vendor config's, the answer writer's and the judge's estimate and spend, calls of unknown cost counted apart | the benchmark |
| `validation[]` | one entry per validation stage, in stage order (pilot, half, full); empty for an unchanged run | validation |
| `validation[].stage` | `pilot`, `half` or `full`, each a stage that wrote its `outcome.json` | validation |
| `validation[].arms` | the arms asked: `base`, `candidate` and `alone` | validation |
| `validation[].report` | path to the stage's `report.json`: per model, each arm's scores (`base`, `candidate`, `alone`) and the lift between them | validation |
| `validation[].gate` | path to the stage's `gate.json`: the thresholds, what passed, each limit's verdict, and notes on what wasn't checked | the gate |
| `validation[].outcome` | path to the stage's `outcome.json`: how far it got, its cap, its estimate and its spend; null in a report from before stages wrote one | validation |
| `gate.result` | `passed`, `gate_failed`, `incomplete` or `unchanged` | the gate |
| `gate.failures` | the gate's reasons, for `gate_failed` | the gate |
| `gate.stopped` | why answering stopped early, for `incomplete` | validation |
| `gate.unchanged_against` | for `unchanged`: the baseline version the candidate matches | the build |
| `cost[]` | per step (`benchmark` and `benchmark_judge` when there is a benchmark, then `build`, `router_eval`, `pilot`, `half`, `full`): `estimate_usd` and `actual_usd`. The benchmark's answers (vendor and answer writer) and its judging are estimated before its first call and spent over every attempt; a run that reuses a benchmark reports that benchmark's costs again, under the same `benchmark.location`. Build and router eval call no paid service, so both are 0. A stage's estimate is its budget bound plus judging; its actual is what it spent on answers and judging of its own questions, over every attempt, from its `outcome.json` | each step |

## Reading it

Read it with `read_run_report` from `webench.api.run_report`. A report with another `schema_version`, a missing or an
extra field, or text that isn't JSON is refused with the file's path in the message. A change that breaks a reader
raises `schema_version`: version 2 added `benchmark` and the benchmark's cost steps.
