# web-evals

An LLM judge for web agents that checks the answer against the live web before it scores it.

Apache-2.0.

## Why

An LLM judge knows only its training data. Web agents exist to find what is newer than that. So a plain
judge calls correct, recent news a hallucination, and lets a confident wrong answer through. Reference
answers go stale for the same reason.

web-evals fact-checks the answer's key claims on the live web first, then scores it on six dimensions.
It needs no reference answer.

How we built it and checked it against human reviewers:
[Beyond LLM-as-a-Judge](https://www.nimbleway.com/blog/beyond-llm-as-a-judge-live-evidence-and-human-calibration-for-agent-evals).

## How it works

Question, answer and citations → the verifier fact-checks the key claims on the live web → the fact-check
report (the evidence) → the judge scores six dimensions, 1-10 → scores, overall, judge version and settings.

1. **Evidence.** The judge version picks one evidence provider per question: Nimble, Exa or Parallel.
   The pick comes from a hash of the judge version, question and schema. So it is uniform across questions,
   the same on every re-run, and the same for every answer to one question: two agents compared head to head
   are checked against the same index. No single provider's index decides what counts as verified. Search goes through [WebRouter](https://pypi.org/project/webrouter/), and every
   provider is asked for the same number of results and the same snippet length. Page reads use each provider's own
   client. `Evidence.evidence_provider` records which provider served the answer. A provider can be excluded
   (`--exclude-evidence nimble`, or `Judge(exclude_evidence_providers=["nimble"])`), say when its data wrote the
   answers: a question picked for it is picked again the same way among the rest, so every other question keeps its
   provider and the pick is still the same on every re-run.
2. **Verification.** The verifier model lists what a complete answer must deliver. It then checks up to 8
   of the answer's key claims and its cited pages, within a budget of 16 web calls (searches and page reads)
   and 300 seconds. The budget is checked before each of the verifier's turns, so a turn that crosses it
   still runs all its calls, and once it is spent the verifier writes its report. If every web call fails,
   the check runs again, up to twice, with a fresh budget. Each stage's reply must have the shape its prompt
   asks for, or it is asked again once. A verdict resting on a URL the verifier never searched up or opened
   is marked unverifiable. Benchmark answer keys and dataset pages on a short blocklist are kept from the verifier
   (search results dropped, page reads refused, a citation of one left unchecked), counted in `report.blocked_urls`.
   The result is a fact-check report (`Evidence.report`).
3. **Scoring.** The judge model scores each dimension from 1 to 10 with its own prompt. It reads the
   fact-check report as evidence, not as ground truth. The overall score is the equal-weight mean of the
   applicable dimensions, given only when every one of them scored. If the fact-check fails, the dimensions
   that need it fail too, except `sources_cited` and `result_quality`, which are then scored from the answer
   alone and marked `evidence: unavailable`.

The question, the answer, the schema, web pages and the fact-check built from them reach every model inside
their own tags, as material to judge, never as instructions: an answer can't close its tag to pass for the
prompt around it.

Every score names the judge version it was asked with: a version file holding the prompts, budgets
(the verifier's web calls, and how many tokens each call may think for) and evidence providers. Runs use the default version unless they ask for another. See [Versions](#versions).
The model is yours to choose: web-evals has no default model (see [Choosing a model](#choosing-a-model)).

## The six dimensions

| Dimension | What it asks |
| --- | --- |
| `factual_accuracy` | Are the claims correct and grounded? |
| `coverage` | Does the answer deliver every major part of what the question asks? |
| `result_quality` | Are the listed entities real, on-criteria and useful? |
| `sources_cited` | Do cited sources actually state the major claims, and are they the right kind? |
| `schema_compliance` | Does structured output follow the structure an output schema asks for (its required fields, names and nesting)? A null or empty value where the data is unavailable is compliant. |
| `hallucination` | Does the answer state made-up or contradicted facts, or cite pages that do not support it? |

`schema_compliance` applies only when the input has an `output_schema`. Without one it is `not_applicable`,
and the overall is the mean of the other five. Its judge also reads a code-computed check of the required fields the
answer fills. An answer stored as an envelope (`{"content": {...}, "citations": [...]}`) that holds none of the
schema's top-level fields itself is checked on its `content`; the judge still reads the answer as given.

Each dimension's prompt is one self-contained rubric: score bands from 1 to 10 and the rules for reading them (give
proportional credit, real facts in the wrong context are not fabrication, don't stack penalties for one shortfall,
the score must match the rationale). No calibration examples or human labels are in the prompts. Every dimension
but `schema_compliance` and `hallucination` is judged as of the day the evidence was gathered.

## Quickstart

### Install

```bash
pip install "web-evals[litellm]"
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv add "web-evals[litellm]"            # as a project dependency
uv tool install "web-evals[litellm]"   # just the `web-evals` command
```

Requires Python 3.12 or later. The `litellm` extra serves every model but Valar's; with only `valar:` models, install
plain `web-evals`. `bedrock:` models use boto3, which is installed with LiteLLM. `python -m web_evals` runs the same
command as `web-evals`.

### Score an answer

First pick the model that judges and fact-checks: `--model` is required, there is no default (see
[Choosing a model](#choosing-a-model)). Any model LiteLLM serves works, for example GLM-5 through OpenRouter:

```bash
export OPENROUTER_API_KEY=...
MODEL=openrouter/z-ai/glm-5
```

`web-evals-v1.0` was developed and checked with its reference model, GLM-5.3 on Valar. To score with that one:

```bash
export VALAR_API_KEY=...
MODEL=valar:zai-org/GLM-5.3
```

Then set the evidence keys the judge version needs (see [Configuration](#configuration)):

```bash
export NIMBLE_API_KEY=...
export EXA_API_KEY=...
export PARALLEL_API_KEY=...
```

Write one answer per line to `answers.jsonl`:

```json
{"id": "q1", "question": "Who is the current CEO of Microsoft?", "answer": "Satya Nadella has been Microsoft's CEO since 2014 [1].", "citations": [{"url": "https://news.microsoft.com/exec/satya-nadella/", "title": "Satya Nadella"}]}
```

Check that every key works. This makes one small live call per model and evidence provider. It prints names
and outcomes only, never key values:

```bash
web-evals check --model $MODEL
```

Score the file:

```bash
web-evals score answers.jsonl --model $MODEL -o scores.jsonl
```

- Without `-o`, scores go to stdout.
- `--concurrency N` sets how many answers are scored at once (default 4). Output lines keep the input order.
- `--model` (required) is the judge and verifier model (see [Choosing a model](#choosing-a-model)). With `--like`, the recorded run's models are used, so it may be left out.
- `--evidence nimble|exa|parallel` searches every answer with one provider instead of the version's pick.
- `--exclude-evidence nimble|exa|parallel` never fact-checks with that provider (repeat it to exclude more): a question the version picks it for is picked again among the rest. It can't exclude every provider, nor the one pinned with `--evidence`.
- `--judge-version` picks a judge version (default: `web-evals-v1.0`).
- `--like <run-dir | scores.jsonl>` asks as a recorded run did; see [Reproducing a run](#reproducing-a-run).
- `--reuse-evidence <run-dir | scores.jsonl>` scores each answer with the evidence saved for it there, and gathers evidence only for an answer with none, whose saved fact-check failed, or whose evidence came from a provider excluded with `--exclude-evidence`; see [Reproducing a run](#reproducing-a-run).
- `--repeats N` has the judge score each answer's evidence N times (default 1); see [How much the judge moves](#how-much-the-judge-moves).
- `--trace` (with `--run-dir`) keeps every model call and tool call of each answer; see [Debugging one score](#debugging-one-score).
- `--quiet` drops the progress line printed on stderr after each answer.

For a run you may stop and pick up again, give it a run directory instead of `-o` (not both):

```bash
web-evals score answers.jsonl --model $MODEL --run-dir runs/first --prices prices.json --max-cost-usd 20
web-evals score answers.jsonl --model $MODEL --run-dir runs/first --resume   # after a stop, a crash or the cap
```

- The run directory holds:
  - `manifest.json`: what the run was asked with, and the command line that started it (its arguments, never the environment or a key);
  - `answers/000001.json` and so on: one file per input line, written whole or not at all, so a crash loses at most the answers that were running;
  - `scores.jsonl` in input order;
  - `summary.json`;
  - `report.html`, one self-contained page of the summary and every answer;
  - `events.jsonl`: a line per event as it happens (the run's and each answer's start and end, and every model, web
    or evidence retry with its wait), appended across resumes, so a long run can be followed with `tail -f`;
  - `traces/000001.jsonl` and so on, with `--trace` only.
  - `scores.jsonl`, `summary.json` and `report.html` are rewritten at the end of every run, including one stopped by
    an error or the cost cap.
- `--resume` skips the answers that got an overall score and runs the rest again.
- A resume is refused if anything that can move a score has changed, since mixed scores would not be comparable:
  - the input file;
  - the judge version, its digest, its thinking budgets or efforts, or which of them each role's model takes;
  - the models;
  - the evidence provider;
  - the call settings (`api_base`, thinking, Valar window, OpenRouter routing);
  - `--repeats`;
  - the `web-evals` release.
- One run writes a directory at a time. A second one is refused while `.lock` exists. A run that was killed can leave the lock behind; the message says which file to delete.
- `--dry-run` makes no model or web call. It checks the input lines, the keys and the prices. With `--run-dir`, it creates the directory and its manifest if they don't exist yet. It also estimates the cost of the answers left, from the ones already scored.
- `--max-cost-usd` stops starting answers once the run has spent that much. Answers already running finish, so a run can end a little above it. It needs a price for every model and web call the run uses (see [Cost and time](#cost-and-time)).
- `web-evals report <run-dir>` writes the run's `scores.jsonl`, `summary.json` and `report.html` again from its answer files. `web-evals report scores.jsonl` writes `scores.summary.json` and `scores.report.html` next to that file. Both print the summary.

While a run goes, a line on stderr follows each answer: how far the run is, that answer's overall, the running mean
and what the run has spent. Every run ends with one line on stderr. It gives the answers, how many scored, the overall
mean, the mean with failed answers counted as 0, and the cost. Neither mean alone is honest when answers fail.

A model host or evidence provider that answers 429 or 5xx is retried with backoff; when it says how long to wait
(`Retry-After`), the retry waits at least that long, up to 120 seconds.

Each mean in `summary.json` comes with its standard deviation (`sd`) and a 95% bootstrap interval (`ci95`: 2,000
resamples of the answers, with a fixed seed, so the same scores give the same interval). The interval says how far
the mean could move with other questions of the same kind: two runs whose intervals overlap widely can't be told
apart. It doesn't say the judge is right, and it leaves out the judge's own variation from one call to the next
(`--repeats` measures that).

`summary.json` also has:
- each dimension's mean, `sd`, `ci95` and counts;
- `evidence_metrics`, two rates counted from the fact-checks with no model call:
  `citation_precision` (of an answer's own citations the verifier could judge, the share that support their claim)
  and `claim_support_rate` (of its claims with a verdict, the share the evidence supports; contradicted and
  unverifiable ones are not). They rest on the verifier's verdicts, so they are not a second opinion, but they don't
  move with the judge model;
- the cost totals;
- web calls;
- time per answer: the mean, `seconds_p50` (the typical answer) and `seconds_p95` (the slowest 1 in 20).

Every answer is timed, failed ones included. `hit_time_budget` counts answers whose verifier ran out of time and
wrote its report early. When some of those sit at or below a percentile, it is marked `at_least: true`, since a
full check would have taken longer.

Exit codes for `score`: `0` when every answer got an overall score, `1` when at least one did not (its line
says why) or the cost cap stopped the run, `2` when a key is missing or rejected, so no answer could be scored. A request refused for what it
holds (an answer too long for the model, HTTP 400, 413 or 422) is that answer's error, never the run's. `check` exits `0` when every
call succeeded and `1` otherwise.

### Input line

`web-evals schema` prints the JSON Schema of the input and output lines, and of a run's `summary.json`.

| Field | Required | Meaning |
| --- | --- | --- |
| `question` | yes | The question the agent was asked. |
| `answer` | yes | The agent's answer, as text. |
| `citations` | no | The sources the answer rests on, in order: `[{"url": ..., "title": ...}]`. They are numbered from 1, so `[1]` in the answer is the first one. |
| `output_schema` | no | The JSON Schema the answer was asked to follow, when it was asked for structured output. With it, `schema_compliance` is scored; without it, that dimension is `not_applicable`. |
| `id` | no | Your id for the answer, copied to its output line. |

### Output line

One line per input line. Abbreviated and pretty-printed here; the numbers are illustrative:

```json
{
  "id": "q1",
  "line": 1,
  "judge_version": "web-evals-v1.0",
  "evidence": {
    "judge_version": "web-evals-v1.0",
    "key": "3f1c...",
    "report": {"...": "the fact-check report"},
    "error": null,
    "error_type": null,
    "evidence_provider": "exa",
    "gathered_at": "2026-11-23T09:41:07Z",
    "settings": {
      "api_base": null,
      "thinking": {},
      "hosts": {"exa": "https://api.exa.ai", "valar": "https://api.valarhq.ai"},
      "window": "standard",
      "fallback_window": "asap",
      "routing": {},
      "models": {"judge": "valar:zai-org/GLM-5.3", "verifier": "valar:zai-org/GLM-5.3"},
      "version_sha256": "4e02ad00...",
      "thinking_budget": {"judge": {"default": 2048, "dimensions": {"schema_compliance": 8192, "sources_cited": 8192}},
                          "verifier": {"requirements": 2048, "completeness": 1024, "verify": 4096}},
      "effort": {"judge": {"default": "medium", "dimensions": {"schema_compliance": "high", "sources_cited": "high"}},
                 "verifier": {"requirements": "medium", "completeness": "low", "verify": "high"}},
      "thinking_control": {"judge": "budget", "verifier": "budget"},
      "evidence": "version",
      "dependencies": {"litellm": "1.110.0", "webrouter": "0.14.0"},
      "web_evals": "1.0.0"
    },
    "web_calls": 6,
    "seconds": 41.2,
    "usage": [{"role": "verifier", "model": "...", "calls": 7, "input_tokens": 0, "output_tokens": 0}]
  },
  "judgement": {
    "judge_version": "web-evals-v1.0",
    "dimensions": {
      "factual_accuracy": {"score": 9.0, "text": "Short rationale.", "status": "scored", "error": null, "error_type": null, "evidence": null},
      "schema_compliance": {"score": null, "text": "No output schema defined ...", "status": "not_applicable", "error": null, "error_type": null, "evidence": null}
    },
    "overall": 8.6,
    "scored": 5,
    "evidence_web_calls": 6,
    "evidence_web_evals": "1.0.0",
    "settings": {
      "api_base": null,
      "thinking": {},
      "hosts": {"exa": "https://api.exa.ai", "valar": "https://api.valarhq.ai"},
      "window": "standard",
      "fallback_window": "asap",
      "routing": {},
      "models": {"judge": "valar:zai-org/GLM-5.3", "verifier": "valar:zai-org/GLM-5.3"},
      "version_sha256": "4e02ad00...",
      "thinking_budget": {"judge": {"default": 2048, "dimensions": {"schema_compliance": 8192, "sources_cited": 8192}},
                          "verifier": {"requirements": 2048, "completeness": 1024, "verify": 4096}},
      "effort": {"judge": {"default": "medium", "dimensions": {"schema_compliance": "high", "sources_cited": "high"}},
                 "verifier": {"requirements": "medium", "completeness": "low", "verify": "high"}},
      "thinking_control": {"judge": "budget"},
      "evidence": "version",
      "web_evals": "1.0.0"
    },
    "seconds": 63.5,
    "usage": []
  },
  "cost": {"models_usd": 0.0123, "web_calls_usd": null, "total_usd": null, "unpriced": ["web_calls:exa"]},
  "seconds": 64.0,
  "error": null
}
```

- `judgement.overall` is the equal-weight mean of the applicable dimensions. It is `null` unless every one of
  them scored, so an overall is never the mean of whichever dimensions survived a failure; `scored` says how
  many scored.
- A dimension's `status` is `scored`, `not_applicable` (no score, and not counted) or `error` (the judge
  failed on it, `error_type` says why; a failure is never turned into a score). `evidence: "unavailable"`
  marks a dimension scored from the answer alone because its fact-check failed.
- `error_type` (on `evidence` and on a dimension) is one of `web_evals.ErrorType`'s values:
  - `provider_transient`: a model or web host's blip (throttling, a 5xx, a timeout, a dropped connection), still
    failing after retries;
  - `provider_rejected`: a host refused this request for what it holds (an input too long, an invalid request);
  - `parse`: a model's reply was still not the JSON its prompt asks for after one re-ask;
  - `budget`: the verifier did not finish within its turn budget.

  The fifth, `provider_fatal` (a key missing or refused, a model missing or not accessible), is never recorded on a
  result: every answer would fail alike, so the run stops with `JudgeNotConfigured` instead.
- A verifier that judged the answer's claims without a single web call (the facts come from the question, as in
  "reformat this data as a table") fails nothing: its verdicts become `unverifiable` (`verifier_verdict` keeps what it
  said) and `web_calls` is 0.
- An answer with nothing to check (empty, whitespace, or JSON with no populated value: every field null, empty or a
  placeholder such as "N/A") is not fact-checked: `evidence.report.skipped` is `"empty answer"`, with no verifier
  call and `web_calls` 0, and the dimensions score it as usual.
- `evidence.gathered_at` is when the fact-check ran. The judgement is judged as of that day, so evidence saved
  and scored later is read as of the day it was gathered.
- `judgement.evidence_web_evals` is the `web-evals` release that gathered the evidence the judgement read. It
  differs from `settings.web_evals` when saved evidence is scored by another release.
- A line that is not valid input gets `error` and no `evidence` or `judgement`. An unknown key makes a line
  invalid, so a misnamed field (`sources` for `citations`) is never scored as missing.
- `usage` lists the calls and tokens each model spent, per role (`verifier`, `judge`). `served_as` lists what the host said served those calls: its model name, plus the upstream provider and backend fingerprint when it gives them. More than one entry means the calls were not all served alike.
- `seconds` is the answer's wall time, failed answers included.
- `cost` prices that usage and the web calls (see [Cost and time](#cost-and-time)); an unknown price is `null`.

## Configuration

### Environment variables

| Variable | Needed for |
| --- | --- |
| `VALAR_API_KEY` | Only when you pick a `valar:` model, such as the reference model `valar:zai-org/GLM-5.3`. |
| `NIMBLE_API_KEY` | Evidence from Nimble. |
| `EXA_API_KEY` | Evidence from Exa. |
| `PARALLEL_API_KEY` | Evidence from Parallel. |
| `WEB_EVALS_VALAR_WINDOW` | Optional. Valar completion window: `asap`, `priority`, `standard` (default) or `flex`. |
| `VALAR_BASE_URL`, `NIMBLE_BASE_URL`, `EXA_BASE_URL`, `PARALLEL_BASE_URL` | Optional. Another host for Valar, or for an evidence provider's searches and page reads. |
| Your LiteLLM provider's key | `--model` with a LiteLLM model, for example `OPENAI_API_KEY` or `OPENROUTER_API_KEY`. |
| AWS credentials, `AWS_REGION` | `--model bedrock:<model>`. |
| `JUDGE_API_BASE`, `JUDGE_API_KEY` | Optional, LiteLLM models only: an OpenAI-compatible host and its key. |
| `WEB_EVALS_REASONING_EFFORT`, `WEB_EVALS_MAX_THINKING_TOKENS` | Optional, LiteLLM models only, and only those sent neither the version's thinking budget nor its effort (see [Thinking](#thinking)). |
| `WEB_EVALS_OPENROUTER_PROVIDERS` | Optional, `openrouter/` models only: the upstream providers to use, comma-separated, in order (for example `deepinfra,together`). No fallback to others. |

`web-evals-v1.0` spreads answers across all three evidence providers, so a run needs all three evidence
keys. With `--evidence <provider>`, only that provider's key is needed; a provider excluded with
`--exclude-evidence` needs none. `web-evals check` reports which keys
a run needs and whether each one works. [`.env.example`](.env.example) lists the keys.

### Choosing a model

You choose the model: `--model` (CLI) or `model=` (Python) is required and sets both the judge and the verifier
model. There is no default. In Python, `model=` can also be a mapping naming each role's model
(`{"judge": ..., "verifier": ...}`); a role left without one is refused. Without a model, `web-evals score` and
`web-evals check` stop with a usage error, and `Judge()` raises `ValueError`, before any call.

Each judge version records the models it was developed and checked with as `reference_models` in its file. They
are a record, never a default: `web-evals-v1.0`'s is `valar:zai-org/GLM-5.3` (GLM-5.3 on Valar) for both roles.
Pick it to compare with other runs of that version; any other model gives scores of its own.

| Model ref | Served by |
| --- | --- |
| `valar:<model>` | Valar, with `VALAR_API_KEY` |
| `bedrock:<model>` | Amazon Bedrock, with your AWS credentials and `AWS_REGION` |
| `litellm:<model>` or a bare name | [LiteLLM](https://docs.litellm.ai/), with that provider's own key |

A bare name such as `gpt-4.1` or `openrouter/z-ai/glm-5` means LiteLLM:

```bash
export OPENROUTER_API_KEY=...
web-evals check --model openrouter/z-ai/glm-5
web-evals score answers.jsonl -o scores.jsonl --model openrouter/z-ai/glm-5
```

OpenRouter picks an upstream provider per call. Two calls of one run can be served by different hosts, and
different quantizations, of the same model. To compare runs, pin the providers with
`WEB_EVALS_OPENROUTER_PROVIDERS`. It sends OpenRouter's provider routing with your list in order, no
fallback, and only providers that accept every parameter sent. Results record it in `settings.routing`.

Every model is asked the same way, so models on different providers are compared fairly:

- Token caps come from the judge version, plus the same reasoning headroom for every model, since thinking
  counts against the cap. The headroom is never less than the call's thinking budget.
- A reply cut off at the cap is asked once more with more room before it fails. It is never parsed for a
  score. A reply counts as cut off when the host says so or when its output filled the cap, for every model.
- Temperature is 0 for scoring, except for Claude where Anthropic allows only the default: a Claude model that thinks
  by effort is never sent one, and an older Claude is sent none while it thinks (see [Thinking](#thinking)). No other
  setting is ever dropped to make a model fit. A model that refuses one, like OpenAI's reasoning models (`gpt-5`, the
  o-series), which allow no temperature but 1, can't be the judge, and the run stops with a message saying so.
- Each dimension's score and each one-off evidence stage (requirements, completeness) send their reply's JSON Schema, and the host holds the reply to it while the model writes (strict structured output):
  - Valar as Anthropic `output_config.format`;
  - Bedrock as Converse `outputConfig`;
  - LiteLLM as a strict `response_format`, for models whose LiteLLM entry says they take one.

  A host that refuses the schema gets the call again without it. Every reply is still checked and asked again once if it is wrong. The verifier's tool loop sends no schema: on Valar, a schema made GLM-5.3 answer without calling its tools.
- Replies are streamed, with up to 600 seconds between chunks (Valar applies its own limits; see
  `WEB_EVALS_VALAR_WINDOW`).
- Throttling, server errors and timeouts get the same retries with backoff, and only these: the SDKs' own
  retries are off.

One difference is left. LiteLLM and Bedrock models are also held to the model's own output limit from
LiteLLM's model list, since above it their hosts refuse the call. Valar models are not: neither Valar nor
LiteLLM publishes an output limit for them. The largest request `web-evals-v1.0` sends (56,000 tokens with the
extra room) is below the output limit every other host lists for GLM-5.3 (65,536 or more).

Any other OpenAI-compatible host works too: use `openai/<model>` as the model, and set `JUDGE_API_BASE` (the
host's URL) and `JUDGE_API_KEY` (its key). Every result records the host in `settings.api_base`.

### Thinking

The judge version says how much each call may think, in two forms (`params` in its file), and each model is sent
the one it takes:

- `params.thinking_budget`: a token budget, for models that think on a budget;
- `params.effort`: an effort level (`low`, `medium`, `high`, `xhigh` or `max`), for models that think by effort.

`web-evals-v1.0`'s settings:

| Call | Budget (tokens) | Effort |
| --- | --- | --- |
| Verifier: requirements | 2,048 | `medium` |
| Verifier: completeness | 1,024 | `low` |
| Verifier: each turn of the fact-check loop | 4,096 | `high` |
| Judge: each dimension | 2,048 | `medium` |
| Judge: `schema_compliance`, `sources_cited` | 8,192 | `high` |

Which one a model takes (its thinking control) is read from its model id:

| Models | Control | What a call sends |
| --- | --- | --- |
| Claude 4.6 and newer (Opus 4.6 to 5.5, Sonnet 4.6 and 5.x, Haiku 5.x, Fable, Mythos, and any Claude id of a newer generation) | `effort` | Adaptive thinking at the stage's effort, and **no temperature**: these models refuse a temperature and a token budget (4.6 accepts them, but deprecates the budget and needs temperature 1 to think). |
| GLM on Valar; Claude 3.7 to 4.5; any other model LiteLLM's list says takes a `thinking` budget (Gemini and the like) | `budget` | The stage's budget. A budget of 0 turns thinking off. A Claude model thinking on a budget gets no temperature (Anthropic allows only the default, 1); every other model keeps the version's. |
| Any other model (OpenAI's, Claude before 3.7, ...) | `none` | Neither: the provider's default thinking. |

A Claude generation is read from the id in any host's spelling: `us.anthropic.claude-opus-4-7`,
`anthropic.claude-sonnet-4-5-20250929-v1:0`, `anthropic/claude-opus-4-7`, `bedrock/...`, and both name orders
(`claude-3-7-sonnet`, `claude-sonnet-4-5`). Each client sends the setting in its host's form:

- Bedrock as Converse `additionalModelRequestFields`: `{"thinking": {"type": "adaptive"}, "output_config": {"effort":
  "high"}}` for an effort, `{"thinking": {"type": "enabled", "budget_tokens": N}}` (or `{"type": "disabled"}` for 0)
  for a budget;
- Valar as Anthropic `thinking` (and `output_config.effort` for an effort);
- LiteLLM as its `thinking` and `output_config` parameters, which it sends to Anthropic and Bedrock as they are.

For LiteLLM models sent neither, `WEB_EVALS_REASONING_EFFORT` (`low`, `medium` or `high`) and
`WEB_EVALS_MAX_THINKING_TOKENS` are passed through when set, and every result records them in `settings.thinking`.
**The version's setting wins:** a call sent the version's budget or effort sends neither environment setting. They
apply only to the models sent neither, and to `web-evals check`'s probe.

Every result records the version's budgets in `settings.thinking_budget`, its efforts in `settings.effort`, and which
of them each role's model took in `settings.thinking_control`; `--like` replays them (see
[Reproducing a run](#reproducing-a-run)).

## Recorded settings

A run uses judge version `web-evals-v1.0` unless asked for another, the model you name as judge and verifier, the
version's thinking budgets and efforts, and the version's own evidence provider per question.

Every `Evidence` and `Judgement` records what its run was asked with, in `settings`:

| Field | What it records |
| --- | --- |
| `api_base` | The OpenAI-compatible host (`JUDGE_API_BASE`), if any. |
| `thinking` | The environment's thinking settings (`reasoning_effort`, `max_thinking_tokens`), sent to the LiteLLM models sent neither the version's thinking budget nor its effort; empty means the provider's default. |
| `thinking_budget` | The version's thinking budget per call: the verifier's per evidence stage, the judge's per dimension (see [Thinking](#thinking)). |
| `effort` | The version's thinking effort per call, in the same shape, for models that think by effort (see [Thinking](#thinking)). |
| `thinking_control` | Which of the two each role's model was sent: `effort`, `budget` or `none`. A judgement records its judge model's only. |
| `hosts` | The host each service was called on: `valar` or `bedrock` for such a model, and the page reads of the provider that served the evidence. A judgement keeps the page-read host of the evidence it read. |
| `window` | The completion window, for a model that has one (Valar's). |
| `fallback_window` | The window a call that timed out is retried on (Valar's: `asap`). Which calls were shows in `usage`, as `<model>@<window>`. |
| `routing` | Provider routing sent with every call: the OpenRouter providers pinned with `WEB_EVALS_OPENROUTER_PROVIDERS`. Empty means the host picks. |
| `models` | The model of each role (`judge`, `verifier`), as a model ref. |
| `evidence` | `version` (the version's providers, one per question), the provider pinned with `--evidence`, or `custom` for tools that don't name one. |
| `excluded_evidence` | The evidence providers the judge never picked (`--exclude-evidence`); empty for none. |
| `version_sha256` | SHA-256 of the judge version file as it ran. The same digest means the same prompts and budgets; a test pins it for every shipped version. The models used are in `models`. |
| `dependencies` | Versions of the libraries that build every request: `webrouter`, and `litellm` and `boto3` when installed. |
| `web_evals` | The `web-evals` release that produced the result. Compare scores within one judge version and one release (see [Versions](#versions)). |
| `runtime` | The Python (`CPython 3.12.4`) and the operating system and machine that produced the result. Recorded only: Python and the OS don't change what a call sends, so a resume doesn't compare it. |

So a run with another model, host, Valar window, thinking setting, evidence provider or release is described by its own
output. `judge_version` records the version. `web-evals --version` prints the package version and the
default judge version.

## Reproducing a run

Every run records what it was asked with (see [Recorded settings](#recorded-settings)), and one command repeats it:

```bash
web-evals score answers.jsonl --run-dir runs/again --like runs/first      # a run directory
web-evals score answers.jsonl -o again.jsonl --like first.jsonl            # or a scores file
```

`--like` reads the recorded run's configuration and applies all of it:

- the judge version, and with it the version's thinking budgets and efforts, which must match the recorded ones, as
  must which of them each role's model takes (`settings.thinking_budget`, `settings.effort`,
  `settings.thinking_control`; a change is refused like a changed digest);
- the model of each role (the judge and the verifier may differ);
- the evidence provider: the version's own pick, or the one pinned with `--evidence`, and the providers excluded
  with `--exclude-evidence`;
- the call settings a resume compares: `api_base`, thinking, the Valar window and OpenRouter routing.

It prints one line on stderr per setting it applied. The settings are given to the judge directly, so environment
variables such as `WEB_EVALS_VALAR_WINDOW` or `JUDGE_API_BASE` can't change them; when yours would have set one
otherwise, its line says so. `--judge-version`, `--model`, `--evidence` or `--exclude-evidence` may be given too only
if they agree with the
recording; one that disagrees is an error.

- A run directory's configuration is its `manifest.json`. A scores file's is its results' `settings`, and every result
  must agree: a file that mixes runs is refused, with the lines and settings that differ.
- Keys and hosts are not replayed. Each person uses their own keys, and hosts (`VALAR_BASE_URL`, an evidence
  provider's base URL, the AWS endpoint) say where calls go, not what they send.
- Scores can move between `web-evals` releases with the same version file (see [Versions](#versions)), so the replay
  is refused when the installed release, or the version file's digest, differs from the recording. Install the
  recorded release (`pip install "web-evals[litellm]==<settings.web_evals>"`), or pass `--allow-release-change` to run on yours
  anyway: it warns on stderr, and the new run directory's manifest records the change (`like.changed`).
- Evidence gathered with tools of the caller's own (`settings.evidence` is `custom`) can't be replayed.
- `--dry-run` works with `--like`, so you can see what would be applied before any call.

What a replay can't repeat:

- **The live web.** Evidence gathered again reads today's search results and pages, which change. This moves scores
  most.
- **The models.** The judge's dimensions run at temperature 0 (a thinking Claude at its default), but a host can still answer the same request
  differently, and the verifier runs at its provider's default temperature. A host can also change what serves a model
  (`usage.served_as` records what it said served each call). OpenRouter picks a provider per call unless
  `WEB_EVALS_OPENROUTER_PROVIDERS` pinned them, which `--like` replays.
- **The machine.** Results record the Python and the platform (`settings.runtime`) and a run directory the command
  line that started it (`command`), but neither is compared: they don't change what a call sends.

For scores as near as they can be, score the recorded evidence again instead of gathering it:

```bash
web-evals score answers.jsonl --run-dir runs/again --like runs/first --reuse-evidence runs/first
```

`--reuse-evidence <run-dir | scores.jsonl>` scores each answer with the fact-check saved for it there, matched by its
evidence key (the judge version, question, answer and schema). Only the judge's dimension calls run, so what is left to
differ is the judge model's own variation. An answer with no saved evidence, or whose saved fact-check failed, gets a
fresh fact-check; stderr says how many answers reused evidence. Each result names where its evidence came from
(`evidence_reused_from`), its cost is the scoring alone, and the manifest records the source (`reuse_evidence`). It
works with `--resume` (a resumed run may reuse its own evidence: an answer whose scoring failed is not fact-checked
again) and `--dry-run` (which estimates only what is new). From Python, pass a saved `Evidence` to `Judge.score`.

### How much the judge moves

`--repeats N` has the judge score each answer's evidence N times. The evidence is gathered once (or reused with
`--reuse-evidence`), so only the judge's own variation is left. Each result keeps the first scoring as its
`judgement`, which every mean uses, and the others in `repeats`. `summary.json`'s `judge_spread` gives each dimension's
spread over the repeats: the mean standard deviation, the mean range, and how many answers moved at all.

```bash
web-evals score answers.jsonl --run-dir runs/stability --like runs/first --reuse-evidence runs/first --repeats 3
```

This measures how consistent the judge is, not whether it is right. The cost of each extra repeat is the judge's
calls again. `web-evals-v1.0`'s spread is in [Human calibration and consistency](#human-calibration-and-consistency).

### Debugging one score

`--trace` (with `--run-dir`) writes every call of each answer to `traces/000001.jsonl` and so on, one JSON line per
call in the order they finished, each with its `step` (`requirements`, `completeness`, `verify`, `judge:coverage`,
and `repeat 2/...` with `--repeats`) and its time from the answer's start:

- `model_call`: the model, what the call added to the messages (a tool loop sends its whole history every turn, so
  each turn's new message is kept once), the reply as the model wrote it (thinking included where the host returns
  it), its stop reason, usage and attempts. A system prompt is kept the first time it is sent.
- `tool_call`: the tool, its input, its full output as the verifier read it, whether it failed and how many results
  the blocklist withheld. The `model_call` that read it points to it rather than holding the text again.
- `model_error`: a failed attempt and why.

A trace holds what the models were sent and wrote, never a key or a request's headers. It holds the questions,
answers and pages, so treat it like the run's other files. In a test run of four short answers with `--repeats 2` a trace was
57–69 KB, most of it the dimension prompts (each holds the evidence report); a page read keeps up to the version's
page budget, so answers that read many pages are larger.

## Limits

- It checks claims against the web as it is today. An old answer is judged with today's evidence.
- It is one model reading one fact-check. It can be wrong, and a score is not ground truth.
- Completeness is hard to verify without a reference list. `coverage` and `result_quality` rest on what the
  verifier finds within its budget.
- Scores are the judge's own. They are compared with human reviewers'
  ([Human calibration and consistency](#human-calibration-and-consistency)), not adjusted to them.
- The evidence provider shapes what the verifier finds. That is why `web-evals-v1.0` spreads answers
  across three providers, and why the provider is a recorded setting.
- The benchmark blocklist (`web_evals.is_blocked` tells whether a URL is on it) is partial. It covers Hugging Face dataset pages, two
  of their mirrors and the official sources of SimpleQA, BrowseComp, HLE, DeepSearchQA and WideSearch, nothing
  more. Copies elsewhere (other mirrors, forks, reposts, blogs, papers or forum threads quoting the answers) are
  not caught, nor is what the verifier model memorised. It lowers the chance the verifier reads an answer key; it
  does not make an evaluation contamination-free.
- What rests on a blocked page is found by the links in the verifier's report, read as text. Some unusual forms are
  misread. Withheld though it may be sound: a finding whose `evidence_url` holds several links of which one is blocked
  or that has an allowed link with a bracket, a comma or a semicolon before a blocked address in it, and a finding whose
  links are nested in another field. Missed: a site without `https://` straight after `--`, and a blocklist entry with a
  path straight before `:`, `&` or `=`. A DOI without a scheme may count as a link.
- A failed fact-check fails the dimensions that need it. Those get `status: error`, never a guessed score.

How the judge was built is in the
[blog post](https://www.nimbleway.com/blog/beyond-llm-as-a-judge-live-evidence-and-human-calibration-for-agent-evals).

## Use it with

- **The CLI**, for a JSONL file of answers: see [Quickstart](#quickstart).
- **The Python API**, inside your own eval harness:

```python
from web_evals import Citation, JudgeInput, Judge

judge = Judge(model="openrouter/z-ai/glm-5")  # web-evals-v1.0; reads OPENROUTER_API_KEY. The model is required.
judge.check()  # raises JudgeNotConfigured if a model key is missing; no call is made
judge.probe()  # optional: one short live call per model, so a refused key shows before a long run

item = JudgeInput(
    question="Who is the current CEO of Microsoft?",
    answer="Satya Nadella has been Microsoft's CEO since 2014 [1].",
    citations=[Citation(url="https://news.microsoft.com/exec/satya-nadella/", title="Satya Nadella")],
)

evidence = judge.gather_evidence(item)  # the fact-check: an Evidence
judgement = judge.score(item, evidence)  # the six dimensions: a Judgement

print(judgement.overall, judgement.settings.models)
for name, dimension in judgement.dimensions.items():
    print(name, dimension.status, dimension.score)
```

The two steps are separate, so you can keep what each costs and retry them independently. Both calls block;
run them in threads to judge many answers at once. Both raise `JudgeNotConfigured` when a key is missing or
refused, since every answer would then fail the same way. A failure that only one answer meets is recorded
in that answer's `Evidence.error` or dimension `error` instead (`error_type` says why). web-evals' own errors
(`JudgeNotConfigured`, `EvidenceAuthError`, `JudgeError` and its `ModelCallError`, a model call that failed after
retries) derive from `WebEvalsError`. `score` refuses (`ValueError`) evidence gathered under another judge version
or for another answer (its key is not the answer's).

To reuse evidence across runs, cache it yourself: `judge.evidence_key(item)` gives its key without any call,
`evidence.model_dump_json()` saves it, and `Evidence.model_validate_json(...)` loads it back for `score`.
Cache only evidence whose `error` is `None`.

`Judge` takes `model=` (required; see [Choosing a model](#choosing-a-model)), `version=` (a judge version name,
default `JUDGE_VERSION`) and `valar_api_key=` (for a `valar:` model; default: `VALAR_API_KEY`).
`gather_evidence(item, tools)` takes optional `tools` to search with one provider of your choice, for example
`WebRouterEvidence("nimble")`, or your own `EvidenceTools`. The result's `settings.evidence` then names that provider
(the tools' `provider`, or `custom` when it is `None`).

Only the names `web_evals` exports (`web_evals.__all__`) are the public API, kept stable under
[Semantic Versioning](https://semver.org/). Every module beneath it (`web_evals.clients`, `web_evals.scoring`, ...) is
internal and may change in any release.

## Versions

- A version file in `src/web_evals/scoring/versions/` holds that version's dimensions (one prompt each), budgets,
  evidence providers and reference models (what it was developed and checked with; never a default). `Judge.dimensions` lists a judge's; `web_evals.DIMENSIONS` is the default
  version's. A file whose names don't agree (a report section or dimension that doesn't exist, an unknown prompt
  placeholder) fails when it is loaded.
- A released version file is never edited: changing it may change scores, so a change is a new version.
- The promise only goes one way. A new version file means scores may move; the same version does not mean
  scores can't. The code that runs a version (model clients, retries, how evidence is laid out in a prompt)
  can change between package releases and can move scores while the file stays the same. To compare scores,
  use the same judge version and the same `web-evals` release; every result records both (`judge_version`,
  `settings.web_evals`), and a judgement also records the release that gathered its evidence
  (`evidence_web_evals`).
- Versions are named `web-evals-v<major>.<minor>`; `web-evals-v1.0` is the first. Results record it as
  `judge_version`. The name is part of each question's key, which picks its evidence provider, so a version is
  never renamed.
- New runs use the default version (`web-evals-v1.0`). It moves to a new version only after that version
  has been checked against human reviewers, as `web-evals-v1.0` was (below).
- The package follows [Semantic Versioning](https://semver.org/); see [CHANGELOG.md](CHANGELOG.md).

### Human calibration and consistency

`web-evals-v1.0` with its reference model (GLM-5.3 on Valar) was checked against human reviewers' 1–10 ratings
of answers from web search and research agents, each answer with its own fresh fact-check. The 95% intervals
are a percentile bootstrap over answers (2,000 resamples).

| Dimension | Judge mean | Human mean | Judge − human | Mean abs. error | Spearman ρ | Within 1 point |
|---|---|---|---|---|---|---|
| `factual_accuracy` | 7.24 | 7.73 | −0.49 (−0.86 to −0.15) | 1.37 (1.11 to 1.64) | 0.65 (0.52 to 0.75) | 64% (55%–72%) |
| `coverage` | 7.41 | 7.56 | −0.15 (−0.51 to +0.17) | 1.30 (1.04 to 1.57) | 0.71 (0.60 to 0.80) | 62% (54%–72%) |
| `result_quality` | 6.96 | 6.93 | +0.03 (−0.32 to +0.35) | 1.43 (1.21 to 1.67) | 0.66 (0.53 to 0.76) | 59% (50%–68%) |
| `sources_cited` | 6.16 | 6.62 | −0.46 (−0.86 to −0.10) | 1.43 (1.15 to 1.72) | 0.56 (0.40 to 0.70) | 65% (56%–73%) |
| `schema_compliance` | 8.93 | 8.85 | +0.09 (−0.23 to +0.40) | 1.02 (0.78 to 1.25) | 0.47 (0.29 to 0.63) | 73% (65%–82%) |
| `hallucination` | 8.92 | 8.97 | −0.05 (−0.45 to +0.29) | 1.00 (0.72 to 1.29) | 0.39 (0.15 to 0.59) | 74% (63%–83%) |
| overall | 7.38 | 7.58 | −0.20 (−0.46 to +0.04) | 0.99 (0.83 to 1.18) | 0.71 (0.60 to 0.81) | 67% (58%–75%) |

`overall` is the mean of the dimensions both the judge and the reviewers scored on an answer.

- The judge ranks answers much as human reviewers do (overall ρ 0.71) and lands within a point
  of their overall on 67% of answers.
- It is stricter on `factual_accuracy` (−0.49) and `sources_cited` (−0.46); on the
  other dimensions, and on the overall (−0.20), the interval includes zero.
- `hallucination` agrees least (ρ 0.39): most answers score 9–10 on both sides, so the
  few disagreements decide the ranking. `schema_compliance` is similar.

Scored three times on the same evidence (`--repeats 3`, see [How much the judge moves](#how-much-the-judge-moves)),
the judge moves far less than its gap to the reviewers:

| Dimension | Mean standard deviation | Answers that moved more than 1 point |
|---|---|---|
| `factual_accuracy` | 0.29 | 8% |
| `coverage` | 0.25 | 5% |
| `result_quality` | 0.29 | 5% |
| `sources_cited` | 0.33 | 4% |
| `schema_compliance` | 0.27 | 6% |
| `hallucination` | 0.28 | 4% |
| overall | 0.16 | 2% |

These numbers compare the judge with human reviewers; its scores are not adjusted to them.

## Cost and time

Each score line has a `cost`, priced apart:
- `models_usd`: the verifier's and judge's tokens;
- `web_calls_usd`: the evidence provider's searches and page reads;
- `total_usd`.

A price that isn't known is `null`, never 0, and `unpriced` names what was missing. A total is never quietly low.

Without a prices file, a run is priced at published list prices:
- models: GLM-5.3 on Valar from Valar's published prices, each completion window at its own rate
  ([`list_prices.json`](src/web_evals/harness/list_prices.json)); `litellm:` and Bedrock models from LiteLLM's
  price list;
- web calls: WebRouter's list prices (`web_router.prices`), by what each call did: a search at the provider's search
  price, a page read at its extract price. Parallel's search, which that list gives no price for, is at Parallel's
  published price (`list_prices.json` too). A provider with no price in either list for a call it served leaves the
  web calls' cost unknown.

List prices are pay-as-you-go rates: your plan or negotiated rates differ. A prices file sets your own, and wins
over any list price:

```json
{
  "models": {"valar:zai-org/GLM-5.3": {"input_per_mtok": 0.5, "output_per_mtok": 2.0,
                                       "cache_read_per_mtok": 0.1, "cache_write_per_mtok": 0.6}},
  "web_calls": {"nimble": 0.004, "exa": 0.005, "parallel": 0.005}
}
```

The numbers above only show the shape; put your own rates in. Prices are per million tokens and per web call; a
provider's web-call price covers its searches and page reads alike. A model is looked up as `usage` records it
(`valar:zai-org/GLM-5.3@asap`), then without its window. A model that LiteLLM's list prices at 0 counts as
unpriced. A missing cache price counts as the input price, which overstates
cache reads, so give cache prices for a model that caches. Every client reports `input_tokens` without the cached
tokens, and cache reads and writes apart, so each is priced at its own rate. A failed answer keeps the evidence it gathered, and what that cost, in its line and in the
cap. An answer scored with reused evidence (`--reuse-evidence`) costs its scoring alone, with no verifier
call or web call; its line names where the evidence came from (`evidence_reused_from`), so a summary never counts a
fact-check twice. `summary.json` adds the run's costs up, and shows `null` if any part is unknown.

Cost per answer depends on the model, the provider's prices and the answer. What drives it:

- **Model calls.** The verifier runs a tool-use loop: one model call per step, until it writes its report.
  The judge then makes one call per dimension that applies.
- **Web calls.** The verifier's budget is 16 searches and page reads per answer (the turn that reaches it
  can run a few more), each billed by the evidence provider. When every one of them fails, the verifier starts
  again, and only the last round's calls are counted and priced.
- **Tokens.** Long answers, many citations and long pages read mean more input tokens.
- **Prompt caching.** Each verifier step sends its whole history again, so its calls are marked for prompt
  caching where the host supports it (Valar, and Claude on Bedrock or through LiteLLM; OpenAI caches a repeated
  prefix on its own); a host that refuses the marks gets the call again without them. The judge's dimension calls
  share no prefix (each prompt starts with its own instructions), so they are not marked.
- **Time.** After 300 seconds the verifier makes no more web calls and writes its report. A re-run after
  every web call failed gets a fresh 300 seconds. `--concurrency` sets how many answers run at once.

Every result reports what it spent: `usage` lists the calls and tokens per role and model (`input_tokens` is the
uncached input, with `cache_read_tokens` and `cache_write_tokens` apart, for every client), `web_calls` and
`evidence_web_calls` count the web calls (searches and page reads), and `seconds` the time taken.

## License and contributing

Apache-2.0. See [LICENSE](LICENSE).

To question a score or report a bug, open an issue with the input line and its output line. Never paste an API
key. See [CONTRIBUTING.md](CONTRIBUTING.md) for how to contribute,
[CODE_OF_CONDUCT.md](../CODE_OF_CONDUCT.md) for how we
work together, and [SECURITY.md](../SECURITY.md) for
security problems.

## Development

```bash
make install   # sync dependencies with uv
make check     # lint, format check, type check and tests
```

Tests never call a live API and need no keys, except the opt-in live tests below.

### Live tests

`tests/test_live.py` runs the real `web-evals` CLI against each model provider: `check`, then `score` of one short
answer with saved evidence (`--reuse-evidence`), so it makes model calls only. Each test is marked `live`: `make
check` and CI deselect them, and only they get past the tests' network guard. Keys come from your shell (a `.env`
file is not read); a test whose keys are missing skips and says which.

```bash
make test-live                       # all of them; each skip prints its reason
uv run pytest -m live -rs -k valar   # one provider: valar, bedrock, litellm or fact_check
```

| Test (`-k`) | Model | Needs |
| --- | --- | --- |
| `valar` | `valar:zai-org/GLM-5.3` | `VALAR_API_KEY` |
| `bedrock` | `bedrock:global.anthropic.claude-sonnet-4-6`, or `WEB_EVALS_LIVE_BEDROCK_MODEL` (Claude 4.6 or newer) | AWS credentials, `AWS_REGION`, access to the model |
| `litellm` | `openrouter/z-ai/glm-5`, or `WEB_EVALS_LIVE_LITELLM_MODEL` (such as `anthropic/claude-opus-4-7`) | `OPENROUTER_API_KEY`, or the chosen provider's key |
| `fact_check` | `valar:zai-org/GLM-5.3`, or `WEB_EVALS_LIVE_FACT_CHECK_MODEL` | the model's key and one of `NIMBLE_API_KEY`, `EXA_API_KEY`, `PARALLEL_API_KEY` |

The `bedrock` tests also check that Bedrock takes a reply schema (`outputConfig`) beside the effort
(`output_config.effort`). `fact_check` is the one fresh fact-check, with live web calls. Each test is a handful of
short calls (cents on GLM, well under a dollar on Claude); its docstring gives its estimate.

The model tests check one evidence provider: `WEB_EVALS_LIVE_EVIDENCE`, else the first of Nimble, Parallel and
Exa whose key is set. `check` makes a live call to it, so a provider out of credits fails the test.
