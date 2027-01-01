# Working in this repo (for coding agents)

WebBench: benchmarks of web search and research APIs at their effort tiers, scored by an LLM judge. One project at
the repo root: the package is `webench/`, the `webench` CLI is `webench/cli/`, tests are in `tests/`.

Run everything from the repo root:

```sh
uv run webench <command> [options]
```

## Before anything that spends money

Run the same command with `--dry-run` first:

```sh
uv run webench run research --suite <dataset folder> --limit 5 --dry-run
```

It makes no billed call. It prints the run's folder, what's already done there, and per vendor config the calls,
estimated cost (past runs' costs, else list prices) and time; then the answer writer's calls and the total; then the
checks: `vendor keys`, `answer writer`, `judge`, `judge keys`, `suite`, `run folder`. It exits 1 if a check fails.
What blocks what:

- `judge` or `judge keys` is `NO`: you can run, but not judge.
- `run --max-usd <usd>` stops starting vendor calls once the run's known spend (vendor and answer writer) reaches the
  cap; calls already in flight finish. It prints `stopped:` with the spend and any calls of unknown cost. The same
  command on the same folder asks the rest. A config WebRouter's price table doesn't price has its own `price_usd` in
  `vendor_configs.toml`, so a cap counts every call.
- Any other check is `NO`: `run` refuses to start.

## Settings

- **Keys:** `~/.config/webrouter/*.env` and the repo's `.env`, which wins on a clash. Vendor keys use webrouter's
  names; `.env.example` lists every name. **Never** print, log or commit a key value.
- **Vendor keys:** every vendor config a run selects needs its key. A missing one stops the run before any call
  (`VendorKeysMissing`, naming each config and its env name) and is the dry run's `vendor keys` `NO`. Nothing is
  skipped for a missing key: set it, or narrow the run with `--vendor-configs`.
- **Search:** needs `ANTHROPIC_API_KEY` for the answer writer (`[answer_writer]` in `vendor_configs.toml`). Its
  `results_as` says what the writer reads: `page_starts`, or `server_reply`, WebRouter's MCP server's own reply
  (`docs/methodology.md`).
  `exa.research@*.reader` is Exa's deep search through WebRouter with the answer writer writing from its results, so
  a research run with it needs the writer's key too.
- **WebRouter's own settings** (`WEB_ROUTER_*`) count from the shell only: a benchmark run doesn't apply one from
  an env file. With `server_reply`, a shell one that changes the server's reply changes the run's hash.
- **Judge:** web-evals (`judge/`). It needs `VALAR_API_KEY` and the keys of the vendors it checks facts on
  (`NIMBLE_API_KEY`, `EXA_API_KEY`, `PARALLEL_API_KEY`).

## The loop

```sh
uv run webench datasets                                                  # suites, splits, sha256
uv run webench run research --suite <dataset folder> --name try1 --limit 5    # every vendor config, opt-in ones aside
uv run webench run research --run runs/v3/<folder>                       # resume it
uv run webench run research --run runs/v3/<folder> --retry-failed        # also redo vendor_error calls
uv run webench judge --run runs/v3/<folder>                              # score what isn't scored yet
uv run webench judge --run runs/v3/<folder> --repeat-sample 100 --seed 0 # judge 100 scored answers again
uv run webench board --run runs/v3/<folder>                              # board.json and summary.md
uv run webench board --run runs/v3/<folder> --labels finance,gtm          # also board-<label>.json, summary-<label>.md
```

- **Measured costs:** some vendors report a call's cost only later. `uv run webench costs reconcile --run <folder>
  [--firecrawl-credits-used N]` replaces those estimates: Tavily research from its credits (read again by request
  id; needs `TAVILY_API_KEY`), Firecrawl agent jobs from credits attributable to the whole run, less its other Firecrawl costs.
  Firecrawl balances cover the entire team. Use the team balance delta only for an isolated run, or subtract
  unrelated usage first. Omit the total if attribution is unknown. A corrected total rebalances all eligible jobs.
  The CLI shows previous and new allocations when a whole-run correction changes earlier jobs. If separately measured
  costs exceed the supplied total beyond rounding tolerance, the command preserves prior allocations and exits 1.
  New runs log each Firecrawl call before its first submission attempt. When every call has one independently
  measured attempt, the supplied total must match. For older or interrupted runs, the CLI shows any excess over
  measured costs when there are no jobs left to allocate it to. A saved search costs the run once, including when
  a later measurement corrects its estimate.
  If the total covers measured costs but including estimates pushes other calls over the total, the command
  allocates zero residual credits to the eligible jobs and explains the adjustment. These rules can process saved research
  runs from adapters outside the default registry. Each measured response is appended with
  `cost_source` `reconciled` and the cost it replaced beside it; the old line stays, verdicts still count, and a
  second run with identical inputs changes nothing. Vendor configs with no such source are listed and left alone. `board.json` gives
  each config's `measured_cost_share`. Exits 1 for outstanding measurements or rejected corrections.

- **Run folders:** `runs/v3/<suite>-<hash>[-<name>]/`, gitignored: never commit run output. `run.json` records the
  suite, vendor configs, limit, ids and versions; `responses.jsonl` holds every call with its status (`ok`,
  `vendor_error`, `our_error`, `pending`); `verdicts/<scorer version>.jsonl` the scores.
- **Narrowing a run:** `--vendor-configs exa.search@high parallel.search@low` (spaces or commas), `--split pick|test`,
  `--labels finance,gtm` (prompts with any of those labels, from the suite's `labels.toml`), `--ids <csv>` (only
  those prompt ids), `--limit N` (the first N, after `--labels` and `--ids`), `--tier-hint` (each prompt only on the
  configs of its `tier_hint`, from the suite's `[tier_hint]` table).
- **Resuming:** `--run <folder>` continues with the settings in `run.json`. That includes `--tier-hint`: a folder
  made with it records the `[tier_hint]` table it asked by, and `--run` resumes by that table with or without the
  flag, whatever the suite's table says now. A `--tier-hint` run gets a folder of its own
  (`<suite>-<hash>-tier-hint` unless named), and a folder never changes kind: `--suite` without the flag never
  resumes it, nor the other way round; `--name` reaching a folder of the other kind, or `--run <folder> --tier-hint`
  on a folder made without it, is refused (`TierHintMismatch`): pick a new `--name`. A `--tier-hint` run selects
  only the configs its table names for the tiers it asks, and refuses a tier no selected config answers. `--labels`, `--ids` and `--limit` aren't recorded: pass them again. One writer per folder.
- **`run` exits 1** when a call ended `our_error` or `pending`, or never ran: resume it. **`judge` exits 1** when a
  response couldn't be scored and prints the first reason; usually a judge or evidence vendor is out of credit.
  Run again, `judge` takes the answers no attempt has tried first, then those that failed the fewest times.
- **Per-label boards:** `board --labels` slices the run's answers by the suite's labels file as it is now, so
  runs of different labels can share one folder. Each `summary-<label>.md` names the label's prompts that weren't run.
- **Tiers:** the board puts each scored vendor config of a tool in a statistical tier: tier 1 is the quality leader
  and every config it doesn't beat, then the rest again from their own leader (`report/tiers.py`). It beats a config
  when the 95% interval of its lead is above 0 (seeded paired bootstrap by prompt: p < 0.05 two-sided, 0.025 for the
  lead alone; under 2 shared prompts never beats). `tier` pairs by `all_asked` (a vendor error counts 0),
  `tier_both_scored` by scored prompts only; unscored configs have none and sort last. `summary.md` groups rows by
  `tier`: order inside a tier is not a rank. A resume with no pending calls preserves the board summary. After running more calls,
  run `board` again to refresh the tiers once the new answers are scored.
- **Judge noise:** `judge --repeat-sample N --seed S` draws N already-scored answers (spread over the vendor configs),
  fixes the sample in `repeat/sample-<scorer version>.json` before any verdict, and judges each again with fresh
  evidence into `repeat/verdicts/`, which no board counts. The same command resumes it; another N or seed on a fixed
  sample is refused (`RepeatSampleChanged`). `board` then writes `judge_noise.json` and a "Judge noise" section in
  `summary.md`: per tool, the per-answer SD (the SD of the pass differences over sqrt 2) and the mean absolute
  difference for repeated answers in the board's test split. With no such answers it removes any stale noise file.
  Each pass uses (mean − 1) / 9 over the scored dimensions listed for its tool in the report.
  `judge --dry-run` shows the answers a pass would judge and their estimated cost. Each priced verifier or judge
  usage row counts toward `--max-usd`, and so do a fact-check's web calls at list price, even when another cost is
  unknown. At the cap the judge finishes answers already in flight. The noise section survives a resume with no pending calls. After running
  more calls, `board` writes it back (`judge_noise.json` stays throughout).
- **Can the questions rank vendors?** `webench check --run <folder> --stage vendor-questions` holds a judged run's
  questions to two limits (`release.toml`, `[check.stages.vendor-questions]`), per tool and with each vendor at its
  lowest tier: a measured gap between two vendors may be off by at most `max_gap_margin` (half its 95% range, the
  middle pair's; under 30 shared questions it always fails), and at most `max_saturated_share` of the questions may be
  ones nearly every vendor answers fully. Neither limit reads who leads, so a set is never picked by its winner. A
  failure says what to change: about how many questions would do, or that they need to be harder. Set the limits before
  the questions are asked.
- **One scorer version per verdict file;** `board --scorer-version` picks one when a run has several.

## Checking the judge

`webench judge-check <check>` answers "can the judge be trusted?" with numbers. Each check writes
`<run>/checks/<check>.json` and `.md`, keeps what it makes under `<run>/checks/<check>/` (no board reads it), resumes
when run again, and takes `--dry-run` (calls and estimated cost, none made) and `--max-usd`. Where a check compares
scores it uses the repeat pass's per-answer SD (`judge --repeat-sample`): a gap counts past noise above
1.96 x sqrt 2 x SD. These counts use the repeat pass's per-tool dimensions and (mean − 1) / 9 on both sides.
Headline gains and planted drops still use board quality. Concurrent publications of a
check's JSON and Markdown reports take the same lock. The JSON appears last and marks the pair complete.
If publication is interrupted and the JSON is missing, rerun the check to publish from saved results.
Fixed check samples skip answers without an eligible first-pass score. If none remain, restore those verdicts or
move the named sample file aside before redrawing.

```sh
uv run webench judge-check pairwise --run runs/v3/<folder> [--model openai/gpt-6.1-sol] [--both-orders] [--seed 0]
uv run webench judge-check closed-book --suite <suite or dataset location> [--model anthropic/claude-opus-5-5] [--limit 50]
uv run webench judge-check planted-errors --run runs/v3/<folder> [--size 30] [--kinds number date name no_sources half control]
```

- **pairwise:** prompts with a vendor's low and high answers both scored; a model sees both side by side (A/B order
  from the seed; `--both-orders` asks the swap too and counts only picks both agree on) and picks. Refused
  (`ComparerWroteAnswer`) when its family wrote either answer: the run's answer writer writes every search answer.
  Saved picks resume only for the same model and prompt.
  The report sets its picks against the judge's own scores, each with a sign test.
- **closed-book:** the model answers with no web access into a run folder of its own
  (`runs/v3/closed-book-<suite>-<hash>`), the judge scores it; the share scored 0.8 or more per source (`source_feed`,
  else `source`, else category) is the memorisation rate.
- **planted-errors:** good answers (quality 0.8 or more) copied with one known error each, deterministic for the seed;
  number mutations preserve list markers and numeric citations. A copy's id pins the mutation, question and output
  schema. Don't edit saved prompts after first-pass judging: the original scores used for selection and comparison
  cannot verify those edits. The report gives each kind's mean drop and the share scored lower. The answers are picked
  for a good first score, so an unchanged copy judged again tends to score lower on average: add the kind `control` to
  measure that, and read the other kinds' drops against it.

## Datasets and results outside the repo

`webench.storage` reads a dataset from a local folder or `s3://<bucket>/<prefix>` (`fetch_dataset`) and uploads an
output folder to either (`upload_folder`: the old `index.json` removed first, the new one written last, symlinks
skipped; `names=` uploads only those files, and `complete=False`, for a command that failed, writes no index), and
reads such a folder back with `with fetch_folder(...) as folder:`. An S3 download is checked against its
`index.json` and removed at the end of that scope. Any other scheme (`s3:/`, `S3://`, `gs://`) and any `.`/`..` segment in an `s3://` location are refused. A
dataset folder holds `manifest.toml`: one `[[files]]` entry per file with `name`, `sha256`, `source`, `license`
(optional `split`, `tools`); only files it names are fetched or read, each checked by sha256. `s3://` needs the `s3`
extra (`uv sync --extra s3`) and AWS credentials from the standard chain. `--suite` takes such a dataset location in
`run`, `judge`, `board`, `agent`, `judge-check` and `validate` (`datasets.load_suite`): the suite is the manifest's files
that name `tools`, named for the location's last part, downloaded to `~/.cache/webench/datasets` and read from
there (`Suite.root`). `run.json` records the manifest's sha256 (`dataset_manifest_sha256`) and a resume of a changed
manifest raises `DatasetChanged`. It has no labels or `[tier_hint]`; its `manifest.toml` may carry the suite's `[pair_tools]` table (`DatasetManifest.pair_tools`). The V2 questions behind
webench.net are such a dataset (`v2-search`, `v2-research`), not files in this repo. No bucket, host or path is a default anywhere:
commands take them as inputs. `vendors.keys.require_keys` checks keys before a command spends anything and names every
missing one (a vendor's `VENDOR_KEYS` entry counts as set when any one of its groups is); no command calls it yet.

## Which questions may test what

A question can't confirm a choice it helped to make, and a closed question may not be asked, counted or tuned on.
`webench questions` keeps a register of every use, and compares a planned use with it. No key, no paid call.

```sh
uv run webench questions record --register <file> --use built --subject method_table.json --questions <source> ...
uv run webench questions record --register <file> --use closed --subject "final set" --questions <source> ...
uv run webench questions check --register <file> --questions <source> ... [--tests method_table.json stage2.json] [--out <json>]
uv run webench questions uses --register <file>
```

- **A source** is a run folder (the questions it has a response to), a `.jsonl` question file (rows with an `id` and a
  `query`; a job's `task` too, when it also has its `instructions`), or a suite or dataset location; `--split` and
  `--ids <csv>` narrow it. What a folder holds decides, never its name, so check a run folder before counting over it.
  A source with no question, or a run whose last response was cut short, is refused, and so is a flag with an empty
  value. So is a row with no id or no word in its query, and a file that isn't UTF-8. A question several sources hold
  counts once.
- **Uses:** `built` (they chose, fitted or tuned the subject), `tested`, `read`, `closed`. A subject is any name, such
  as a router file's; several are set apart by spaces, and a comma is part of the name. With no question behind it, say
  why: `--use built --subject stage2.json --none-because "..."`. `--tests` with a subject nothing built is refused: a
  mistyped name would pass every question.
- **Matches,** strongest first: `id`, `same wording` (but for case, spacing, ordinary punctuation and the `(Asked as of
  <date>.)` a run adds; a symbol with a meaning counts: C++ isn't C#, nor 5% 5), `close wording`, `source page`,
  `similar wording`. Two jobs are compared by their tasks alone, whatever their instructions say; a job whose row has
  no separate `task` and `instructions` is compared by its whole text, so give both fields where many jobs share their
  instructions. Every word counts, a rarer one more; Chinese, Japanese and Thai are compared by pairs of characters.
  Pages come from the row's `source_url`, `linked_urls`, `url`, `source_urls`, `sources` and `required_sources`; two
  addresses that differ in their query, or in the letter case of their path or query, are two pages; percent-encoding,
  a default port and tracking tags don't count. A link that holds another address names both pages. A page that more
  than 30 differently worded questions of the register name is a feed and doesn't count. How rare a word is also comes
  from the register alone, so a question gets the same verdict in any batch. Thresholds:
  `webench/questions/matching.py`; the `--out` report records them.
- **A question that differs from an earlier one only in a name or a period** (Q1, Q2) can count as `close wording`,
  most often in a register of a few questions. Read a refused question's `likeness` and `earlier_id` in `--out`.
- **Verdicts:** `invalid` is the same question (one of the first three), when it built what `--tests` names or is
  closed: `check` exits 1, leave it out. `weaker` shares only a page or a topic with one: report the result with and
  without it. `harmless` is every other earlier use. A register that is missing, empty or cut short exits 2, never 0.
  With no closed set in the register nothing counts as closed: `check` names the sets it compared with.
- **Keep the register outside this repo,** as a local file: an `s3://` one is refused, and so is a register to `record`
  to, or a `check --out` report (it names closed questions), inside this repo, where a bare file name can lead. It
  holds ids and hashes, no wording and no address, but someone who guesses words can test them against it: treat a
  register of closed questions like the questions.

### Is a question set ready?

`webench questions ready` holds a finished set to five checks, and exits 1 when one fails. No key, no paid call. It
shows ids only, so a closed set can be checked too.

```sh
uv run webench questions ready --questions <set.jsonl> --register <file> --limits <limits.toml> --use-on 2030-01-31 \
  [--tests method_table.json] [--out <json>]
```

| Check | Fails when |
|---|---|
| `overlap` | two questions of the set are the same one, or one matches an earlier use in a way `[overlap] refuse` names, whatever else they share. A question that is closed or built what `--tests` names always fails |
| `agreement` | nobody but the writer checked it, the checker didn't accept it, or question or answer changed since |
| `dates` | the answer was read too long ago, expires by the day of use, or is said to hold for ever though the question asks for something that moves ("latest", "price") |
| `difficulty` | too few are hard, or too many were found by nobody, which often means a wrong answer |
| `mix` | a share, a trait of the wording or the median length is too far from real use |

Each row needs, beside `id` and `query`: `written_by` (or `writer_model`), `checked_by`, `verdict` (`ok`, or why
not), `checked_sha256`, `found_share` (0 to 1: how much of the answer an independent helper found), `read_on`, and
`expires` (a day, or `never`) unless the question has a `reference_date`, which fixes its answer to that day. A field
left out fails its check. `question-generation` writes them all, `found_share` in its `hard` step. The checker writes
`checked_sha256` for what they read (`answer` is null in a set that holds none):

```python
hashlib.sha256(json.dumps([row["query"], row.get("answer")], ensure_ascii=False).encode()).hexdigest()
```

The limits, with made-up numbers. Take the shares from what your own users ask:

```toml
[overlap]
refuse = ["id", "same wording", "close wording", "source page"]

[dates]
oldest_days = 30

[difficulty]
hard_below = 0.8     # hard: the helper found less than this share of the answer
min_hard = 0.3       # of the questions
max_unfound = 0.2

[mix]
points = 0.05        # how far a share may be from real use's; missing it by one question is always fine
median_words = [8, 25]

[mix.shares]         # any field of a row
category = { travel = 0.5, shopping = 0.5 }

[mix.traits.quotes]  # any pattern of the question
pattern = '"'
share = 0.1
points = 0.1
```

Never pick single questions out for being easy or hard: that bends the set. Change the way they are made, or use one
rule for all of them that reads no benchmarked vendor's result, as `question-generation hard` does, and say so.

## Building the router

`webench router build` writes a file of WebRouter's data-driven router into a candidate folder, with no keys. What it builds
from (input files, excluded sources, versions, `min_count`) is in `release.toml`. Each target is named for the part of a
WebRouter plan its file decides:

| Target | File | Decides |
|---|---|---|
| `plan-tools` | `tool_table.json` | which tool a request needs: search, extract, research or browse |
| `plan-depth` | `stage2.json` | for search or research: one quick search, or multi-step research |
| `plan-providers` | `method_table.json` | which provider and tier runs that tool |

```sh
uv run webench router build plan-tools --datasets <folder or s3://bucket/prefix> --out <candidate folder> \
  [--datasets-manifest-sha256 <sha256>] [--results <folder or s3://bucket/prefix>] [--trained-at YYYY-MM-DD]
```

- **Datasets** go through `webench.storage.fetch_dataset`: the dataset's `manifest.toml` must pin every input
  `release.toml` names, and each is checked by sha256. An `s3://` dataset is downloaded to `--cache`
  (`.cache/datasets`, gitignored).
- **Candidate folder:** Each target writes its artifact and then updates `candidate.json` with the file’s
  version, `trained_at`, the sha256 of each input and of `release.toml` (of the bytes read) and of the dataset's
  manifest, the web_router version whose features it used, the git commit and whether a tracked file differed from it
  (untracked files don't count), and each artifact file's sha256. Each build command replaces only its own entry, and
  refuses (`CandidateFileChanged`) when another artifact's file changed since candidate.json recorded it.
  Builds write candidate schema 2. Validation reads schemas 1 and 2. Dataset-backed artifacts record the dataset
  manifest digest. Board-backed provider artifacts record their input digests directly and can omit the manifest digest.
- **`--results`** is checked before anything is built: `--out` itself or a folder inside it is refused. At the end it
  gets `candidate.json` and the files it lists, nothing else in `--out`: with `index.json` when the build succeeded,
  without one when it failed, so a failed build never looks finished.
- **Features** are web_router's own (`web_router.routing.data_driven.features`, the pinned version).
- **Never commit training data:** rows may name people, so a bad row is reported by file, line, field and error type
  only. CI guards the table's bytes with a small golden fixture (`tests/data/router/`); the parity test runs only with
  `WEBENCH_V1_DATASETS` pointing at the V1 inputs: the table must equal the shipped one byte for byte.

### Building plan-depth

`uv sync --extra train` installs the fitting libraries. `webench router build plan-depth` takes the same flags as
`plan-tools` and writes `stage2.json`. Its `[stage2]` settings name V1 inputs under `data/` and question runs under
`v2/<run>/kept.jsonl`, all pinned by one dataset manifest. Held-out run questions are used only for de-duplication.
The model uses WebRouter's features and word/pair splitter. Before writing, every training probability must match
WebRouter's loaded export within 1e-9. The candidate records the fitting library versions.

```sh
uv run --extra train webench router build plan-depth --datasets <dataset root> --out <candidate folder>
```

The normal release excludes the same licence-restricted sources as plan-tools. Historical parity is optional:
`WEBENCH_STAGE2_DATASETS=<root> uv run --with pandas --with pyarrow pytest tests/test_stage2_parity.py`.
The parity fit and its export self-check read historical `answer_type` and `constraints` values from
`feats.parquet`. The final comparison scores both models with WebRouter’s production features.
`WEBENCH_V1_DATASETS` points at the common dataset root containing `data/`.

### Provider tiers

```sh
uv run webench router build plan-providers --boards <search run folder> <research board.json> --out <candidate folder> \
  [--previous <method_table.json>] [--results <folder or s3://bucket/prefix>] [--release release.toml]
```

Board inputs can also be S3 JSON objects or run prefixes. A provider build requires schema 4 with `scope="full_split"`.
It counts all questions per tool in the reported split (`n_prompts`). Filtering by label or prompt ID produces
`scope="subset"`. Schemas 1–3 remain readable through `webench.report.parse_board`. Run `webench board`
on the original run folder to regenerate a full-split board for a provider build.
Each listed tier must match the current vendor config hash and have attempted at least 90% of the full split’s
questions for its tool, with at least 90% of its answers judged. Search and Research take the mean over
judged successes, the vendor's mean cost and its median latency. They also take `arrivals_s`: how many seconds
each question took, in rising order (`null` for one never answered). A method whose rows have them is ordered by the
quality that arrives within a call's time limit (`webrouter_data_driven.in_time`); a board written before the field
gives rows without it, ordered as before. A method's rows all have it or none do: regenerate older boards with
`webench board`. All boards must use the test split and one scorer,
and the boards that fill one tool's tiers must come from runs of the same suite and answer writer (one run hash).
A board records, per vendor config, how many questions went to the vendor as a job: instructions and a schema in
the vendor's own fields, as a job-shaped prompt is sent to Nimble and Parallel (`job_requests`). A tier with any is
refused, since a row runs on the question alone. A board written before the record is refused too. Regenerate it
with `webench board`, which needs no vendor call.

The builder emits the measured tiers in release order, followed by unchanged Extract and Browse rows from the
previous table (the installed WebRouter table by default). The candidate records the board digests in argument order,
the vendor settings and previous table digests, scorer, newest board date, and measured and carried row counts,
with the carried arms by name (`carried_arms`) and the WebRouter release they came from (`carried_from_version`: the
baseline's under `release run`, the installed one's by default, none for a `--previous` file).
Builds into the same candidate folder run one at a time. A build needs no vendor key: each backend is built with
placeholder credentials only to read its modes.

`tests/data/router/release_0_2_0/` holds full-split boards with release 0.2.0's 33 measured numbers. Built with the
installed table as the previous one, they give the shipped `method_table.json` exactly: all 47 rows, 14 carried.

With `WEBENCH_SITE_DATA` set to the frozen site JSON, the parity test compares the 46 historical rows
that can be reproduced for release 0.2.0. The site selected 100 questions per tool after scoring.
Its aggregates cannot supply a full-split release board.
Both Perplexity search tiers require a fast depth to send the measured page-token limit. Their modes are
`perplexity-fast+fast` (low) and `fast` (high). The pinned router lacks Jina, Oxylabs and Bright Data search
backends. Those measured rows remain in the table pending webrouter#460.

Three things the frozen 0.2.0 rows don't show:

- **Firecrawl.** The direct adapter calls v2 search (`POST /v2/search`, results under `data.web`), with the request
  and the result mapping of the pinned router's backend at its default mode. Firecrawl's v1 search answers HTTP 410
  from 2026-12-10 15:00 UTC. Release 0.2.0's `firecrawl.search@base` numbers were measured over v1 and have not been
  re-measured over v2. The v2 config hash keeps old answers out of a resumed run’s v2 metrics.
- **Brave.** `brave.search@base` is measured at `search_depth = "lite"` and ships with no mode, as 0.2.0 shipped it.
  Brave sends one request body either way, but the router's backend cuts a result to a snippet only at `lite`, so a
  routed result can be longer than the measured one. The pinned router offers no candidate for a mode whose body is
  its default's, so the row can't name `lite` yet. Exa deep uses the same full text as its default. The builder refuses unverified depth substitutions
  (`DEFAULT_DROPS_DEPTH` in `router/modes.py`).
- **Research request shape.** The frozen export records no request shape. Its historical row comparison uses the published quality, cost and latency.

### Comparing a depth model with the released one

`webench router compare-depth` compares a `plan-depth` folder with the released depth model on the answers each leads to,
both behind the released tool table. No keys, no paid call.

```sh
uv run --extra train webench router compare-depth --candidate <plan-depth folder> \
  --datasets <folder or s3://bucket/prefix> [--baseline <version>] [--results <folder or s3://bucket/prefix>]
```

- **The rule** (`[depth_check]` in `release.toml`): both models route the same questions, with browse held back as
  WebRouter does by default, and each takes the judged answer of the tool it picks. The new one passes when three paired
  95% intervals all hold: quality above `-max_quality_drop`, and cost and time below `max_cost_rise` and
  `max_latency_rise` of the released model's mean. A fail still exits 0: it is a report, and nothing is replaced. Set
  the limits before scoring a model, never after seeing one.
- **The versions:** the installed WebRouter's code routes for both models, so the baseline (the newest release on PyPI
  unless `--baseline` names one) and the WebRouter the model was trained with must both be the installed version. Any
  other is refused (`OtherWebRouterInstalled`): once PyPI has a newer release, update the `webrouter` pin first.
- **The answers** are the dataset's `[depth_check].pairs` files, pinned by its manifest. A row holds `prompt_id`, `query`,
  and for `search` and `research` the `quality` (0-1, the board's), `fully_correct`, `cost_usd` and `latency_s`, the fields
  `router e2e` scores. Keep one vendor, one judge version and questions neither model trained on.
- **What it is for:** a retrained model meant to route like the released one. Don't judge a deliberate change by it, such
  as sending fewer questions to research: it compares one search answer with one research answer, while an assistant can
  search again, so it can overstate what research is worth there. Test such a change with real assistants.
- **Its limits:** it holds for the vendor and the day the answers were saved, and a set reused for many models slowly
  stops being a fair test. Replace the answers now and then.
- **Label accuracy** (on `[depth_check].set`) is reported and decides nothing: the tool a question was written for isn't
  always the one that answers it better.
- It writes `depth_check.json` beside the model: the three comparisons, the label accuracy, the verdict, both models'
  sha256 and the release file's. `--results` uploads the folder to `<results>/<model sha256>`, so a model can be fetched
  by its sha256.
- `release run --depth-model <folder>` ships that exact file: see below.

### Evaluating a candidate

`webench router eval` scores a candidate's tool table, and its depth model when it has one, on labelled sets. No keys,
no paid call. It routes with WebRouter's own code reading the candidate's files: `table` is the row's most common tool,
`two_stage` the table with search against research re-decided by the depth model.

```sh
uv run --extra train webench router eval --candidate <folder> --datasets <folder or s3://bucket/prefix> \
  [--release <release.toml>] [--tool-table-release <table-build.toml>] [--stage2-release <depth-build.toml>] \
  [--eval-release <eval-settings.toml>] \
  [--sets <file in the dataset> ...] [--datasets-manifest-sha256 <sha256>]
```

- **Sets** (`[router_eval]` in `release.toml`, each file pinned by the dataset's manifest): `benchmark_test` (the
  benchmark slice's test rows), `benchmark_held_out_sources` (the same rows, each source's routed by a table rebuilt
  with the build's code without that source's rows, and a depth model refitted the same way), each set in
  `[router_eval.sets]`, and each `--sets` file. A set's rows are labelled by `vertical` or `tool`; a repeated question
  is scored once. A benchmark row from a source `release.toml` doesn't name is refused, as in the build.
- **Scores** per set and router: the confusion matrix; precision, recall and F1 per tool; macro F1 (over the tools
  the set holds) with a seeded bootstrap 95% interval using those same tools in every draw; ordinal scores on browse < extract < search < research
  (linear cost |Δrank|/3; soft: search↔research 0.25, other mistakes at least 0.5), quadratic-weighted kappa, and
  the shares routed below and above the right tool.
- When truth and predictions all have the same label, quadratic-weighted kappa is undefined. The report writes
  JSON `null` and the CLI prints `N/A`.
- Fresh builds write schema 2 for compatibility with existing validators. Recording an evaluation upgrades
  `candidate.json` to schema 3 and records the report digest under `evaluations`. Use the updated validator
  for an evaluated candidate. Rebuilding discards evaluations and writes schema 2 again.
- Each setting defaults to `--release`. When artifacts come from different builds, supply their original files
  with `--tool-table-release` and `--stage2-release`. Use `--eval-release` to supply `[router_eval]` separately,
  including when the build files predate that section.
- The report records candidate file and dataset manifest digests. `build_releases` gives the original digests
  recorded in the candidate. `refit_releases` gives the supplied release digest for each refitted artifact.
  `release_sha256` identifies the tool table's refit release and `eval_release_sha256` identifies the scoring release.
- A held-out score requires predictions for every benchmark test row. If holding out a source leaves the
  tool table without training rows, the report lists that source, each affected router and the reason in
  `unavailable`. If only the depth fit fails, the table can still earn a complete score. The CLI prints these
  unavailable folds alongside the complete benchmark and named-set results.
- Held-out refits verify the release, training file digests and WebRouter version. Depth refits also require
  the build's scikit-learn, NumPy and SciPy versions from the train extra.
- `WEBENCH_V1_DATASETS=<root> uv run pytest tests/test_router_eval_parity.py` checks the table against the published
  three-decimal macro F1 and soft ordinal scores. It pins separate production regressions for the rebuilt and
  shipped depth models. JUnit properties report their numerical deltas from the published research scores.
  Holding out a source requires a new fit for that fold.

### Scoring a router end to end

Label accuracy is not the router's goal: the answer is. `webench router e2e` scores routing policies on one run's
judged answers, offline: no call, no key.

```sh
uv run webench run search --suite <suite or dataset with [pair_tools]> --name e2e   # every question on the suite's search config
uv run webench run research --suite <suite or dataset with [pair_tools]> --name e2e  # ... and on its research config, same folder
uv run webench judge --run runs/v3/<folder>
uv run --extra train webench router e2e --run runs/v3/<folder> --candidate <folder>
```

- **The run:** a suite's `[pair_tools]` (`search = "<config>"`, `research = "<config>"`, one vendor) asks every
  question, whatever tool it was written for, of that tool's one config; run.json records the pair and a folder is
  never run the other way. Scoring needs shared questions with judged Search and Research answers from one vendor
  (`--search-config` / `--research-config` pick them from a run with more).
- **Policies,** on questions with two judged answers to the same rendered search text and research request (including
  the instructions and task when the vendor uses them). Each answer supplies its own
  question date (`asked_at`, falling back to `started_at`). Different renderings count as `different_questions`
  under `left_out`. The policies are `always_search`,
  `table` and `two_stage` (the candidate's routers, with browse held back as WebRouter does by default, so the row's
  next tool is read; a pick other than research falls back to search), `always_research`, `best` (the higher-scored
  answer, search on a tie).
- **Per policy:** quality (the board's rule, 0-1; printed 0-100), the paired difference against always-search with a
  seeded bootstrap 95% interval, the share fully correct (factual accuracy, coverage and hallucination all at least
  9), research share, cost per question (over `costed`: the questions with a known cost for every step of both answers, the
  same ones for every policy) and median latency. Each router is also set against
  a random split at its own research share, averaged over every such split (`vs_random`): if its interval holds 0, this run doesn't show that its
  picks carry signal beyond their share (on a small run, that is not the same as showing they carry none).
- **Output:** `router_e2e.json` in the run folder (or `--out`), with the candidate's file sha256s, the release's,
  the seed and resample count (`[router_e2e]` in `release.toml`). The report must have a path of its own, separate
  from the run files, candidate files and release used for scoring. The run's `raw`, `locks` and `verdicts`
  directories and the candidate's `router_eval.json` path are reserved, including before those files exist.

## Validating a router release

`webench validate` checks a candidate router against the released one. For each model in `agent_configs.toml`, an
agent with WebRouter as its one web tool answers the same questions twice: on the released build (base) and on the
candidate. The same model also answers them once with no web tool (alone), so the report shows what WebRouter adds.
Then it judges the answers and writes the stage's `stages/<stage>/report.json`, gates it into `gate.json`, and ends
with `outcome.json`: how far the stage got, its cap, and what it estimated and spent.

```sh
uv run webench validate pilot --suite <suite or dataset> --candidate <folder> --dry-run   # builds; no paid call
uv run webench validate pilot --suite <suite or dataset> --candidate <folder> --results <folder or s3://...>
uv run webench validate half --suite <suite or dataset> --candidate <folder> --baseline 0.18.0  # keeps the pilot's
```

- **Stages:** `pilot` is the first 2 test-split questions of each tool, `half` the first 13, `full` all of them;
  `pick` questions are never asked. They share one folder under `runs/validation/`, so a later stage keeps an
  earlier one's answers and the same command resumes. `--out <folder>` names the validation folder instead (relative
  to where you are if it exists there, else to the repo root). The same `--out` again resumes it; a validation
  folder set up for other inputs or recording only some of the suite's questions, a `webench agent` run's folder, a
  folder that holds other files, a file, an `s3://` location, or a folder inside `--candidate-checkout` is refused, by
  the dry run too. `--name` is for replay only; to resume a folder an earlier `--name` made, give it as `--out`. The
  order of files in a multi-file suite determines its first questions and its run folder. Older multi-file runs used
  an unordered hash and start a fresh folder.
- **The candidate** is exactly one of:
  - `--candidate`: a candidate folder `webench router build` wrote, local or `s3://` (an `s3://` one is read only
    when its upload has an `index.json`). Every file must match `candidate.json`. webench builds the candidate
    WebRouter itself: the PyPI sdist that ships the baseline's tables (checked against PyPI's sha256): WebRouter's
    own up to 0.19, else the `webrouter-data-driven` version the release pins (for a range, the newest final,
    non-yanked release on PyPI it allows, as a fresh install resolves it), whose wheel is then installed beside
    `webrouter[all]==<baseline>`. Each candidate file goes over the baseline's file of the same name, and
    `manifest.json` is rewritten with the new sha256s and the release `<baseline release>+<candidate id>`. The tree
    is built into a wheel under `--cache` (`.cache/candidates/<id>/`, with `build.json`; the same candidate reuses
    it) and smoke-checked in a throwaway environment before anything is
    asked. A file the candidate lacks is kept from the baseline; a file the baseline's manifest doesn't name is
    refused (that WebRouter can't read it), and so is a method table with arrival times over a baseline whose router
    doesn't rank by them (`BaselineIgnoresArrivals`). A candidate whose files are the baseline's own is refused unless
    `--allow-identical`, which runs it as an A/A check and says so in `report.json` (`a_a_check`).
  - `--candidate-checkout` with `--candidate-release`: a WebRouter checkout with nothing uncommitted or untracked,
    for a release that changes router code. Its commit goes into the agent config, and so into which answers count
    as its.
- **The baseline** is `--baseline <version>`, the latest on PyPI when unset (printed and recorded); its router
  release is read from its own manifest. Pass `--baseline` explicitly after the first stage: a new release in
  between would change the agent configs, and the next stage would start over.
- **`--suite`** is a suite name under `data_sets/suites/`, or a dataset location (a folder or `s3://`) with a
  `manifest.toml`: each file it names with `tools` is a question file, checked by sha256.
- **The dry run** fetches the baseline and builds the candidate (no key, no paid call), then prints the baseline,
  the files replaced and kept, the candidate's release, the questions and the cost bound.
- **Each agent config has a worker process** in its own `uv` environment, since the two sides need different
  WebRouter builds. A worker's stderr is in the folder's `logs/`.
- **The spend cap always applies:** the stage's cap in the release file (`[validation.max_usd]`), or `--max-usd`
  when it is lower; `--max-usd` never raises it, and without the table it is the cap. It holds answers and judging of the questions the stage adds to the stage before, over
  every attempt: what earlier attempts spent is read back from the folder, so running the same command again never
  resets it. Answering holds `[validation] judge_usd_per_answer` back for each answer made and stops new questions at
  the cap; the answers under way are kept and every answer made is judged, so a stage can end a little past its cap.
  A stage its cap stopped is unfinished: a higher cap in the release file continues it.
- **The gate past the pilot:** at `half` and `full` it fails when the pooled candidate-minus-base 95% interval is
  wholly below 0 (the pilot keeps its `pilot_min_diff` floor). At `full`, `min_lift` holds the pooled
  candidate-minus-alone mean to a minimum; when the release file sets none, the lift isn't checked and `gate.json`
  says so in `notes`. The alone arm is held to `min_answered` and `min_judged`, never to a router or web spend.
- **Keys** are checked before anything is asked: those of the models with a question left to ask, the judge's, and
  every evidence vendor's when there is a question to ask or an answer to judge. Every missing one is named at once.
  A Bedrock model's AWS credentials are checked only when it is asked.
- **The release file** is `--release <path>` (resolved like `--out`), else the repo's `release.toml`. Its
  `[validation.gate]` sets the gate's thresholds (`min_answered`, `min_judged`, `max_web_spend_of_budget`,
  `pilot_min_diff`, `min_lift`); a key left out keeps its default. An unknown key, an out-of-range value or a missing `--release`
  file is refused before any paid call. The dry run prints the thresholds, and `gate.json` records them.
- **`--results`** gets the run folder at the end (`storage.upload_folder`): with `index.json` once `report.json` and
  `gate.json` are written (a failed gate is a finished result), without one when the run crashed. Worker logs are
  never uploaded: they are raw stderr, not redacted.
- **`--own-evidence`** is for a smoke run only: `report.json` records the evidence policy, and the gate always fails
  with that reason, since a vendor an answer used may have fact-checked it.
- **Exit code 1** when the gate fails (its reasons are printed and in `gate.json`), or when a question has no
  answer yet: run the same command again.
- **The suite** needs questions for every tool it should cover, each with `split = "test"`, and fresh: never used to
  build or tune either router.

### The vendor benchmark

`webench release benchmark` asks each tool's suite (`[benchmark]` in `release.toml`) on every vendor config a run
picks by default, then judges and boards it, in one folder. Its boards are what `release run --benchmark` builds the
provider table from.

```sh
uv run webench release benchmark --out <folder> --max-usd <usd> [--reserve-usd <usd>] --dry-run
uv run webench release benchmark --out <folder> --max-usd <usd> [--reserve-usd <usd>] [--results <folder or s3://...>]
```

- **One cap:** `--max-usd` covers answers and judging; `--reserve-usd` is kept back for what runs next (the release
  check's pilot). Before any call, the estimate of what is still to ask and judge (each vendor config's, the answer
  writer's, and `judge_estimate_usd` per answer) plus the reserve must fit, every config must have a price, and every
  key must be set; otherwise nothing is asked (`BenchmarkOverCap`, `BenchmarkNotReady`). Answers stop at the cap less
  the reserve and the judge's estimate; judging gets what is left.
- **`--dry-run`** prints per tool and vendor config the estimate and what was spent, the answer writer and the judge,
  the total, and the checks. No paid call, nothing written. Exit 1 when a paid run would be refused.
- **The folder:** a run folder per tool, `estimate.json` (written once, before the first call), `cost.json` (estimate
  and spend per vendor config, answer writer and judge, with calls of unknown cost counted apart) and
  `benchmark_result.json` (`complete` or `incomplete`, why it stopped, each tool's board), written last.
- **Resuming:** the same command on the same folder asks only what has no final answer and judges only what is
  unjudged: no answer is paid for twice. Exit 0 for `complete`, 1 for `incomplete`, 2 for a refusal.
  A folder started with another answer writer or suite is refused before any call (the dry run's `run folder` `NO`).
  With `server_reply`, so is one whose server replied differently: another WebRouter version, `WEB_ROUTER_*` shell
  setting or credential value.
- **`--results`** receives the folder without logs, locks and leftover temp files, `index.json` last; an incomplete
  benchmark is uploaded marked incomplete.

### Running a release

`webench release run` takes a router from its training data to a gated pilot in one command: it builds the tool table
(`router build`), and the depth model and provider table when asked, scores them (`router eval`), and runs the
`validate` pilot against one baseline. Its `--dry-run` also prints what half and full would ask and cost, each
planned as if run now. The half and full stages run after it with `webench validate half`
(then `full`) into the run's `validation/` folder, with `--candidate <run>/candidate` and the pilot's baseline. Then
`webench release report --out <run>` writes `release_result.json` and `run_report.json` again over every stage:
`passed` only when every stage through full passed, else the first stage that is unfinished (`incomplete`) or failed
(`gate_failed`) decides, and a stage not run yet leaves it `incomplete`. A stage that is unfinished, or whose gate
failed with judgings that failed, is `incomplete`, as `release run` says of the pilot. It asks and spends nothing.
Once a later stage ran, `release run` gives the verdict `release report` gives, without running the pilot again.
Stages run in order: a report over `full` without `half` is refused, as is a folder from before stages.

```sh
uv run webench release run --datasets <folder or s3://...> --suite <suite or dataset> --out <folder> --dry-run
uv run webench release run --datasets <folder or s3://...> --suite <suite or dataset> --out <folder>
```

- **What is built:** the tool table always; `stage2.json` with `--depth` (which needs `uv run --extra train`);
  `--depth-model <plan-depth folder>` puts that folder's `stage2.json` in the candidate as it is instead, and trains
  nothing. It is refused (`DepthModelOutdated`) when it was trained on another dataset manifest, release file or library
  version than the run's. It isn't held to `[depth_check]` here: run `router compare-depth` first;
  `method_table.json` with `--boards <board or run folder> ...`, its carried rows taken from the baseline's own table.
  `--benchmark <folder>` builds it from a finished `release benchmark` folder's boards instead, and keeps its
  `cost.json` and `benchmark_result.json` under `benchmark/`; one that isn't `complete`, or lacks a board, is refused
  (`BenchmarkUnfinished`) and no other boards stand in.
  `--baseline` names the released WebRouter, the newest on PyPI if unset.
- **Checks come first:** before the folder is touched, a run is refused when the baseline doesn't read a file asked for
  (`BaselineCannotRead`), the release file lacks a table a step needs (`ReleaseTargetMissing`: `[tool_table]` and
  `[router_eval]`, `[stage2]` with `--depth` or `--depth-model`, `[method_table]` with `--boards`), there is no spend cap, the suite or a
  model is unknown, or `--results` is inside `--out` or can't be created. The models', the judge's and
  every evidence vendor's keys are checked after the free steps, before any question is asked; when the folder holds a result that
  needed a pilot, before those steps too, so a refusal leaves that result and its upload as they were.
- **`--dry-run`** builds and scores the candidate into `--out`, then prints what the pilot would ask, its cost bound and
  its gate, or that the candidate is unchanged. It needs no key, makes no paid call, uploads nothing and leaves
  `release_result.json` alone; the same command without it continues from that folder.
- **The folder** (`--out`): `release_run.json` (the training date, the baseline version and the inputs' sha256s,
  written before anything is built), `candidate/` (what `router build` and `router eval` write), `validation/` (the
  pilot's folder) and `release_result.json`, written last. An error stops the run and leaves no result file.
- **Resuming:** the same command again, on any later day, keeps the recorded date and baseline, the built files and
  the score, and asks only the questions with no ok answer. `--max-usd`, `--results` and `--cache` may change. Any
  other changed input is refused by name (`ReleaseInputsChanged`), and so is a folder that holds other files or that
  another run is using; a refusal changes nothing in the folder. A `passed` or `unchanged` run gives its recorded
  result again and asks nothing. Built files that no longer match `candidate.json`, or that were built with
  another date, input or library version, are built again: all of them when `candidate.json` can't be read or holds a
  file this run doesn't build; a `release_result.json` that can't be read counts as none.
- **Results:** `passed`; `gate_failed`; `incomplete` (a question was lost or not asked, or the spend cap or the judge
  stopped the run, whatever the gate said, or an answer's judging failed and the gate did too: run it again); `unchanged`
  (every built file says what the baseline's does, `trained_at` aside, so there is no pilot and no key is needed).
  `failures` lists the gate's reasons.
- **`--results`** receives the whole folder once, at the end, without worker logs, locks and leftover temp files, its
  `index.json` last. After an error it receives what there is, with no index and no `release_result.json`; a refused
  run leaves it untouched. If only the upload failed, run the same command again: a finished run uploads without
  asking anything.
- **Exit codes:** 0 for `passed` and `unchanged`, 1 for `gate_failed` and `incomplete`, 2 for a refusal or any error,
  an unexpected one included (printed with its traceback).
- Every finished run also writes `run_report.json` after `release_result.json`: the contract each later step reads.
  Its fields and when it is written are in `docs/run-report.md`.

### Agent arms

An agent config names its **arm**: how the model gets to the web (`webench/agent/arms.py`).

| Arm | The model gets | Models |
|---|---|---|
| `alone` | no tool | Claude, OpenAI GPT and o-series, and models in `BEDROCK_MODELS` |
| `native` | its vendor's built-in web search and web fetch, run on the vendor's side | Claude and OpenAI models listed in `arms.NATIVE_MODELS` |
| `webrouter` | one `web` tool backed by WebRouter (what `validate` runs, next to `alone`) | Claude, GPT and Bedrock models in `BEDROCK_TOOL_CALLING` |

- **`webench agent`** runs one model on one arm over a suite's test questions and judges the answers unless
  `--answers-only`. Judging needs `VALAR_API_KEY` and the evidence vendors' keys; `--dry-run` exits 1 naming any
  missing. Like `judge`, it exits 1 when judging stops or any ok answer is left without an ok verdict, and prints
  the first error. An older webench's `--limit` folder recorded only the questions it asked, so a larger rerun's
  new answers can't be judged there: move or delete that folder and run again. Run it again without
  `--answers-only` to judge answers already stored.
- **In `agent_configs.toml`** each `[[model]]` lists its `arms` (default `["webrouter"]`). `validate` runs
  `webrouter` on base and candidate, and `alone`; `validation.config.arm_config` makes a config of any arm. An unknown arm, or `native` on a model with
  no built-in search, is refused naming the arm and the model. Stored schema-1 configs and reports keep their
  original model, arm and hash. With `--models`, validate checks provider, arm and worker support for the selected models.
- **Requests** are those of the published model-lift runs, pinned by golden payloads
  (`tests/data/agent/arm_payloads.json`): change one only with a new `LOOP_VERSION`.
- **Cost** of a native answer is its tokens plus the vendor's fee per built-in search (`search_fee_usd`, default
  the vendor's published fee). GPT uses the provider's billable request count, including zero. Older responses
  without that count use the search actions, excluding page-open and find actions.
- **The arm is in the agent config's hash**, so answers of different arms never mix. Loop version 2 starts a fresh run for the corrected token caps,
  native search fees and retry accounting. Loop version 3 uses reported GPT search counts and shows failed URLs alongside a partial
  extract, so the model can request missing pages within its remaining budget. Loop version 4 preserves space for the extracted text, lists complete failed URLs, and counts
  any omitted URLs. Loop version 5 sends low reasoning effort only for supported OpenAI models, including fine-tunes of those models. Loop version 6 applies the same effort to the `gpt-5.6` alias as to `gpt-5.6-sol`. Earlier runs keep their hashes.
- **Bedrock models** (`arms.BEDROCK_MODELS`) use AWS credentials from the standard chain and `AWS_REGION` (default
  `us-west-2`); their worker needs `boto3` in `requirements`. Alone runs can use every listed model. The
  WebRouter arm requires client-side tool calling on the Bedrock Runtime endpoint. Gemma, MiniMax and Qwen use
  an 8,000-token output cap. A missing key fails the job naming what to set
  (`ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, AWS credentials).
- **Latency:** each web call records `wait_s`, the time it waited on our own side (the worker's `--web-slots` queue,
  `--web-retries` rate-limit backoff; both off by default). An answer's net latency is its latency less those
  waits; boards of agent configs report both (`latency`, `latency_net`).

### Coding-agent harnesses

`webench agent --harness claude-code|codex` answers each question with one headless run of a coding-agent CLI
(`claude -p`, `codex exec`) in a clean config home, with one MCP server as its only web access. Every server sits
behind our proxy (`python -m webench.harness.proxy`), which hides tools, strips arguments, prices each call at list
price (WebRouter's own price list) and logs it. The answers land in `runs/agent/`, in a folder with
`validation.json` and no `run.json`, so `judge` and `board` don't read it. The command judges its own answers unless
`--answers-only`; run it again without that flag to judge answers already stored. When every question already
has its final answer, that rerun installs nothing, runs no provider check and needs no model or server key, and
judges the answers under the config the folder stored them under, even after a CLI update.
`webench check --rules` compares runs. The flags only a harness run reads (`--ids`, `--name`, `--max-usd`, the budget options, ...) are refused
without `--harness`.

```sh
uv run webench agent --harness claude-code --model claude-sonnet-5-5 --arm nimble-mcp --suite <suite> \
  --webrouter "webrouter[all]==0.18.0" --release 0.18.0 --name ref --dry-run     # checks; no paid call
uv run webench agent --harness codex --model gpt-6.2-sol --arm webrouter-mcp --cost-budget told \
  --budgets-from runs/agent/<ref folder> --suite <suite> --webrouter ... --release ... --name wr-told
uv run webench check --rules harness-health --run runs/agent/<nimble> --run runs/agent/<wr>
```

- **Arms** are three options, never a name to parse: `--arm nimble-mcp|webrouter-mcp|webrouter-nimble-only`
  (Nimble's hosted MCP; `web-router-mcp` serving `web_run`; WebRouter with Nimble as its only provider through its
  own `provider_config` chain, `webench.harness.nimble_only`), `--cost-budget none|enforced|told` and
  `--time-budget none|told`. A WebRouter version is a build (`--webrouter`, `--release`), not an arm. What each arm
  sends (prompt wording, blocked Nimble tools, served, hidden and stripped tools, time limits, budget draws) is in
  `harness_configs.toml`. The config's hash covers those settings for its arm and model and the CLI's version.
  Answers of different versions never pool. Editing `[provider_check]` or another model's prices keeps the hash.
  A resume with a question left to ask whose config hash differs from the one its folder holds under that name (a
  CLI update, say) is refused before anything is set up (`HarnessConfigChanged`): pick a new `--name`.
- **The build** (`--webrouter`) is a pinned requirement (`webrouter[all]==0.18.0`) or a commit
  (`webrouter @ git+https://github.com/<org>/webrouter@<commit>`); `git:` and `built:` builds are refused. Each paid
  run installs it once into a scratch venv (`uv venv`, `uv pip install`) before asking, and the proxy and the
  servers run from there, so no question's time includes setup (`HarnessEnvironmentFailed` when that fails).
- **Isolation:** Claude Code runs with `--bare --strict-mcp-config`, `WebSearch`, `WebFetch` and `Bash` off; Codex with
  a read-only sandbox, web search and every listed feature off. Any other tool, MCP server, native search, shell or
  file action fails the answer (`isolation: ...`). A run past its time limit (`timeout_s`, or `time_cap_x` times its
  time budget) fails too (`timeout: ...`). Both score 0 and are never asked again, even with `--retry-failed`, which
  reruns only other failures. A run at its time limit gets SIGTERM, 10 s to stop (so the proxy stops its server),
  then SIGKILL. The proxy logs each call twice, when it sends it and when its result comes; a call with no result
  counts once as flagged "may be billed". Raw event streams aren't kept; each config home is removed after its run.
- **Budgets** come from a reference run (`--budgets-from`): the mean web spend of its no-budget `nimble-mcp` answers
  and the median time of its cost-told `nimble-mcp` answers (its no-budget ones when it has none), times 2^u per
  question, stratified by tool and seeded (`[budgets.*]`). It sets only the kinds the arm has. The draw is kept in
  the run's `budgets.json`; a resume reads it and refuses another reference, seed, `--budgets-ids` or question set
  (`BudgetsChanged`). Nimble's MCP has no budget of its own, so the proxy reserves each call's price before sending
  it and refuses one that doesn't fit; WebRouter keeps its own (`WEB_ROUTER_MCP_MAX_COST_USD`).
- **Provider check:** before a WebRouter arm asks anything, `python -m webench.harness.providers` makes one small
  real call to every backend its build's router can pick (a search, an extract; a research or browse job submitted,
  not waited on); a failed search or extract is tried once more (both attempts kept and counted, the backend judged
  by the second), a research or browse submission never; for
  `webrouter-nimble-only`, Nimble's backends only, with only its key (`--only nimble`). Each check's results, with
  each backend's list price where WebRouter's price list has one, are kept in the run folder as
  `checks/providers-<UTC time>.json`. A failure not on `[provider_check].known_fail` stops the run
  (`ProvidersFailing`). It bills, so the dry run only says it will run (its paid submissions are known once the
  build is installed); `--skip-provider-check` skips it. Its sent calls count as spend at their list prices:
  `--max-usd` charges them before any question is asked, and `max_spend_usd` adds every check kept in the folder
  (one with no list price counts 0 and is named apart).
- **Dry run:** the checks (CLI, model key, server key, budgets), the questions, their web budgets in all (or that
  web spend is unbounded without a cost budget), the longest time limit and the provider check. It installs nothing.
  A missing CLI prints `cli: NO` with the reason and exits 1.
- **Budget sources, as the earlier research runs used them:** the draw covers the suite's whole test split, so pilot,
  half and full share one, and the dry run of a `--limit` run bounds it by those same budgets (`budgets: NO`, exit 1,
  when they can't be set); `--budgets-ids` limits the cost typical to some questions (the pilot); `--time-budgets-from`
  takes the time typical from another run (every final answer of its cost-told nimble-mcp config, else of its
  no-budget one); `--cost-budgets-file` / `--time-budgets-file` reuse the original's budget files as they are. Each
  of these three also keeps its kind in `budgets.json` for an arm without that kind.
- **Cost** is model plus web. Claude Code reports its own; Codex is priced from tokens at the prices in
  `harness_configs.toml` (`[models."<name>"]`, cached input at each model's `cached_input_share`), as is a Claude Code answer whose cost the CLI
  didn't report. Harness models have their own price table because a model in `agent_configs.toml` is in every
  `webench validate` run. With `--codex-auth <file>` (a ChatGPT login, copied into each home, never into the run
  folder) Codex's model cost is unknown: `--max-usd` counts those answers' web spend only and says so.
- **Keys:** the CLI gets its model key (`ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` unless `--codex-auth`, passed on as
  `CODEX_API_KEY`, the only name `codex exec` reads), and the server `NIMBLE_API_KEY` or the provider keys the build itself names (`python -m webench.harness.providers --key-names`,
  run in its environment); nothing else from the environment. A missing model or server key stops a paid run before
  the provider check (`MissingKeys`). Nimble never checks a harness answer as evidence.
- **Rules:** `webench check --rules <name> --run <first> --run <later> ...` runs a rule set from `harness_rules.toml`
  (per-run health gates; paired rules between the first run and each later one, by question id) and prints a paired
  report: quality, cost and p50 latency per run, each later run against the first with a bootstrap 95% interval,
  and cost per call by method. It refuses runs of different suites, harnesses, models or scorers, and a run paired
  with itself (`MismatchedRuns`), refuses the flags only a plain `check` reads (`--stage`, the `--min-*` gates, ...)
  and exits 1 when a rule fails. Write a rule set before looking at its runs. Rule kinds: per run `answered_share`, `judged_share`, `no_isolation_breaks`,
  `no_nimble_evidence`, `budget_kept`, `flagged_share` (below 1, any flagged call priced $0, which may be billed,
  fails it), `stopped_share`, `only_vendor`, `time_budget_told`; paired `paired_quality` (`min_pairs`, `resamples`,
  `unjudged_as_zero`), `share_rises`, `stopped_vs_first`, `p50_ratio`; over all runs `all_asked` and
  `max_spend_usd` (models, web, judge and provider checks). A set with `pairs = true` reads the runs as
  (first, later) pairs, one per setup, and a rule with `pooled = true` judges every pair's answers together. The
  shipped sets carry the earlier research harness's stage gates and candidate verdicts. The report adds that
  harness's report and breakdown numbers: counts, quality with unjudged as 0, cost per 1K, refusals, flagged share, a better/worse/tie
  label, dimension means, the gap by question tool, win/tie/loss, method and provider shares, and time bands.

The earlier research harness's arm names, as options:

| Old arm | Options |
|---|---|
| `nimble`, `wr` | `--arm nimble-mcp` / `--arm webrouter-mcp` |
| `*_budget` | `--cost-budget enforced` |
| `*_budget_told` | `--cost-budget told` |
| `*_budget_time_told` | `--cost-budget told --time-budget told` |
| `wr021*`, `wr022*`, `wr023*` | the same options with that build as `--webrouter webrouter @ git+https://...@<commit>` (or its pinned release) and `--release` |
| `wrnim_*` | `--arm webrouter-nimble-only` |

### The free replay stage

Before a paid stage, `replay` plans the web calls an earlier validation folder logged with both builds, offline: no
web call, no judge, no key, nothing paid. It shows a candidate that routes almost every call as the base does, or
to providers nobody measured.

```sh
uv run webench validate replay --calls <validation folder or s3://...> --candidate <folder> --baseline 0.18.0
uv run webench validate replay --calls <...> --candidate <folder> --min-tool-agreement 0.8   # exit 1 below 80%
```

- **What is replayed:** every web call of each question's final answer in `--calls` (`--models` narrows it), at the
  budget left at that call: the answer's budget less the earlier calls' fees, an unknown fee taking nothing. It is
  an upper bound, since the model's tokens spend the budget too; the report says so. A folder used for several
  candidates replays the builds in its last completed validation report. Older exports without a report use the
  last recorded build per config name. A run records the first 500 characters of a
  request, so the report counts the requests that long: each may be the start of a longer one.
- **Each side plans in its own `uv` environment** (`validation.replay_worker`), with Python socket connections disabled before WebRouter imports. The candidate-wheel smoke check applies the
  same guard, and build and planning subprocesses receive a credential-filtered environment. WebRouter offers only providers whose credential is set, so each provider of the build's
  measured tiers gets a placeholder key: both sides plan as if every measured provider could be called. A worker
  silent for 10 minutes while it installs, or for a minute on one plan, is stopped and the replay fails. Run replay on trusted builds. Package setup may download dependencies. The socket guard covers Python
  planning and smoke imports. Native code and child programs require an external network sandbox for isolation.
  An empty backend order or a router failure that falls back to the static order counts as a plan error.
  The report and the side's log in the attempt directory named by `replay.json.logs` both give the reason.
- **`replay.json`** (under `runs/validation/replay/`, printed as a summary) names each side's build (requirement,
  `web_router.__version__`, sha256 over the package's files, and over `webrouter_data_driven`'s when the tables
  are there), then tool agreement, provider-and-tier agreement, plan errors, and both picks for every call that
  changed or failed to plan. Each side's predictions include its own
  successful picks, even when the other side fails. The candidate's `method_table.json` supplies quality and cost for
  measured picks. When it has no search rows, replay uses `provider_table.json` for search. The report averages
  those measurements and counts `unmeasured` picks by name.
- **It never gates by itself:** exit 0 unless `--min-tool-agreement` is set and missed. The gate counts the calls
  both builds give the same tool out of every logged call, so a call either build failed to plan counts against
  it. The paid stages are unchanged, and their flags (`--suite`, `--out`, `--release`, `--results`, `--max-usd`,
  `--answers-only`, `--dry-run`, `--exclude-evidence`, `--own-evidence`) are refused here.

## Site export

`webench site export` turns a run's judged boards into a site's `webbench.json`, values only: each `--board` replaces
its tool's rows, everything else is copied from `--base`, and the run date is a flag. A row is
shown only for a vendor config with a `site` entry in `vendor_configs.toml` (not hashed). No prompt id, question or
answer reaches the file. Fields, rows left off and refusals: `docs/site-export.md`.

## Where things are

| Path | What it is |
|---|---|
| `webench/` | `api/` (what the CLI calls), `vendors/`, `runner/`, `store/`, `scoring/`, `report/`, `cli/` |
| `tests/` | Offline tests with fake vendors and a fake judge |
| `webench/questions/` | The question register, the overlap check and the check of a finished set (`webench questions`) |
| `webench/router/`, `release.toml` | Building the router's files (`webench router build`) and what a release builds from |
| `vendor_configs.toml` | Vendor configs (one vendor at one tier, fixed params) and the answer writer |
| `agent_configs.toml` | The agent models: budgets, token prices, arms, worker packages |
| `harness_configs.toml`, `harness_rules.toml` | Coding-agent harness settings, and the rule sets `check --rules` runs |
| `data_sets/` | `suites/` and the question files, one `.toml` manifest per file, pinned by sha256 |
| `docs/` | Public methodology, limitations, and the run-rules template |
| `judge/` | web-evals, the judge, developed here (its own uv project and `AGENTS.md`) |
| `question_generation/` | Builds new questions (its own uv project) |
| `webrouter_data_driven/` | webrouter's data-driven router, published to PyPI as `webrouter-data-driven` (its own uv project and `AGENTS.md`; released by `ddrm-v*` tags) |
| `internal/` | Notes that only work with Nimble's private systems; left out of the public snapshot |

## Engineering rules

The one-line versions. The `coding-conventions` skill (`.agents/skills/`) has each with examples; read it before
writing or reviewing code.

- **Simplest thing that works:** is it needed? Does it exist here, in the stdlib or a dependency? Then the smallest
  diff that fixes the root cause, in the function every caller shares.
- **No unused code:** nothing "for later"; delete unused code you find.
- **One place per concept:** a classifier, a hash, a retry or a price lives once. Failed vendor calls are classified only by
  `vendors.errors.classify_failure`.
- **Errors:** one class per failure a user sees, in `errors.py`, named for the state, saying what to do next. No
  function or `try`/`except` that only converts one error into another.
- **Data:** frozen models that refuse unknown fields; a model, never a tuple of different things, for values returned
  together; convert models by naming every field.
- **Settings:** what changes a result lives in the TOML settings files and is recorded with the run; keys come from
  the environment the CLI reads, never `os.environ` deep in library code.
- **Every outside call is bounded** by a timeout named with its unit.
- **Comments are a last resort:** only a non-obvious why, a hidden invariant or a known limit.
- **Don't extract single-use one-expression functions**, nor any function that only maps fields onto a constructor.
- **Python:** type hints everywhere, top-level imports unless a comment gives the reason, `raise ... from e`.
- **New dependency:** compare adoption and maintenance first; prefer the stdlib or a 20-line function.
- **Tests:** offline with fakes and real models, no mocks; a bug fix starts with the failing test (`test-writing`).
- **Complexity gate:** ruff fails a function over 12 in complexity or 50 statements. Split it; don't raise the limit
  without a reviewed reason.

Before opening a PR that adds a module or reshapes one, run the `clean-code-review` skill on your diff.

## Before you push

```sh
uvx pre-commit@4.7.0 install    # once per clone: the git hooks in .pre-commit-config.yaml
./scripts/check.sh .            # the root project: locked install, ruff, mypy, tests
./scripts/check.sh <folder>     # judge, question_generation: same, for each project you touched
```

Every top-level path needs an owner in `.github/CODEOWNERS` (the org's coverage check).

## CI

[CONTRIBUTING.md](CONTRIBUTING.md#ci) describes what CI and CodeQL run. Contributor rules for the whole repo are in
`CONTRIBUTING.md`; a project's own rules are in its folder (`judge/CONTRIBUTING.md`).
