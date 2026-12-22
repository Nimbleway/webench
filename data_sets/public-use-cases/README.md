# public-use-cases

Nimble's bottom-up use-case benchmark: jobs that finance and go-to-market teams hand to a web research agent, each
with a fixed output schema. 50 research questions: 8 finance jobs and 2 GTM jobs, 5 inputs each. All are in the
`test` split.

## Origin

[Nimbleway/Public-benchmarks](https://github.com/Nimbleway/Public-benchmarks) at commit `7181eed`:
`Finance-Use-Case-Benchmark/usecase_bench/tasks.json` and `GTM-Use-Case-Benchmark/usecase_bench/tasks.json`.
[`convert.py`](convert.py) rebuilds `use_cases.questions.jsonl` from a checkout of that commit.

## Questions

`query` holds the job's instructions, `Task: <input>`, and the job's JSON output schema in one text: what the judge
reads. `{today}` in the instructions stays in the file: webench sets it to the day each call is made (the call's
`started_at`, UTC), as the old benchmark set it to each provider's run day, and the judge reads the question as of that
same day. A rerun on another day asks as of that day; unlike the old runner's `BENCH_TODAY`, there's no way to pin
the date. The judge's fact-check vendor is picked from the undated question, so every answer to a job shares one. The GTM signal-tracking inputs ask for changes since 2026-09-21.

The parts are kept apart too, so each vendor the old benchmark called is sent them as it was there
([`src/webench/vendors/research_request.py`](../../src/webench/vendors/research_request.py)):

- **Nimble:** the task as the input, the instructions as the run's `skill`, the schema as its `output_schema`, and
  the job's `use_case` (`dataset_building` for deal sourcing, on an agent of its own).
- **Parallel:** the instructions, the task and "Return JSON matching the output schema." as the input, and the schema
  in Parallel's strict form (every property required, no extra keys) as the run's output schema.
- **Every other vendor:** `query`, with `{today}` set the same way.

## Tiers

The old benchmark ran each job at one price-matched tier (`tier_hint`). The suite's `[tier_hint]` table names the
configs that stand for each tier, from the old `TIERS` table:

| tier | Nimble | Parallel |
|---|---|---|
| medium | `nimble.research@medium` ($0.10) | `parallel.research@high`, the `pro` processor ($0.10) |
| high | `nimble.research@high` ($0.50) | `parallel.research@high.ultra2x` ($0.60) |

`webench run research --suite public-use-cases --tier-hint` asks each question only of its tier's configs: 35 high
calls and 15 medium calls per vendor, in a folder of its own (`public-use-cases-<hash>-tier-hint` unless `--name`d), so
it never shares one with a run of every config (a `--name` of the other kind's folder is refused). It selects only the
table's configs, so a missing Nimble or Parallel key stops it rather than running nothing. Without the flag every config answers every question, except
`parallel.research@high.ultra2x`: it's opt-in (`opt_in = true`), so it runs only when named in `--vendor-configs` or
asked by the table, and never joins other suites' runs by default. Research jobs these configs run wait up to
3600 s, the old benchmark's limit.

| Field | What it is |
|---|---|
| `id` | `uc:<job id>:<input number>`, 1-5 |
| `tool` | `research` |
| `query` | instructions + task + output schema |
| `instructions` | the job's instructions, `{today}` left for the run to set |
| `task` | the input on its own |
| `output_schema` | the job's JSON schema; the judge scores `schema_compliance` against it |
| `use_case` | Nimble's use case for the job: `research`, or `dataset_building` for deal sourcing |
| `exa_data_sources` | the data sources the old benchmark gave Exa Agent for the job (not sent yet: no Exa config) |
| `category` | the job id |
| `use_case_vertical` | `finance` or `gtm` |
| `tier_hint` | the tier the old benchmark ran the job at (`medium` or `high`); see Tiers |

| Job | What the agent does |
|---|---|
| `fin_due_diligence` | first-pass due diligence memo on a private company |
| `fin_credit_risk` | credit and counterparty risk of a listed company |
| `fin_kyc_screening` | KYC screen of a company in one jurisdiction |
| `fin_deal_sourcing_mapping` | a list of companies that fit a sourcing thesis |
| `fin_hf_company_research` | company research for a hedge fund |
| `fin_grounded_answer` | a cited answer to a question about earnings, guidance or policy |
| `fin_adverse_media` | adverse media and enforcement actions against a company |
| `fin_thesis_test` | evidence for and against an investment thesis |
| `gtm_meeting_prep_research` | account research before a sales meeting |
| `gtm_signal_tracking` | what changed at a company since a date |

## Labels

[`labels.toml`](labels.toml) tags questions with any number of labels: `finance`, `gtm`, `hedge_funds`, and one per
job (`due_diligence`, `kyc`, ...). `webench run research --suite public-use-cases --labels finance` runs only those.
Labels are not pinned with the questions: retag them with a PR to `labels.toml`.

## Reference answers

None here. The old benchmark built answer keys for 8 of the 10 jobs; webench scores with the web-evals judge, which
checks the answer against the web and has no reference-answer input.

## Caveats

- Webench scores differently from the old benchmark (web-evals' sampled fact checks and 1-10 dimensions, not per-fact
  F1 against a pooled truth set and answer keys): its numbers replace the published ones, they don't continue them.
- Exa Agent, Firecrawl Agent and GPT-6.1 Sol, which the old benchmark also ran, aren't webench vendors yet.
- Nimble wrote the jobs, inputs and instructions from its own use-case catalog.
- 5 inputs per job: small differences between providers are within run-to-run noise.
- The questions name public companies only.
- Run differently from the old runner (`run.py`): no per-provider USD spend cap; concurrency is
  `vendor_configs.toml`'s (12 each, not 6); a job the vendor failed or timed out stays `vendor_error` until
  `run --retry-failed`, while one that failed on our side (`our_error`, such as rate limits that outlasted the retries)
  is retried on a plain resume (the old runner re-submitted anything not completed on every start); and a job that
  failed before returning an answer records no cost, where the old one charged its list price (a job that returned an
  empty answer keeps the cost the vendor's result carried).

## License

Apache-2.0, as in the source repo: the jobs come from its `usecase_bench/tasks.json`, which is code there. The source's
CC BY 4.0 covers its annotations in `results/`, which aren't copied here. `labels.toml` is this repo's own.
