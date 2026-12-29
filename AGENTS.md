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
  Run again, `judge` takes the answers that no attempt has tried first and those that failed before last.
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
  usage row counts toward `--max-usd`, even when another row has an unknown price. At the cap the judge
  finishes answers already in flight. The noise section survives a resume with no pending calls. After running
  more calls, `board` writes it back (`judge_noise.json` stays throughout).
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
- **Features** are the router's own (`webrouter_data_driven.features`, the pinned version).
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
judged successes, the vendor's mean cost and its median latency. All boards must use the test split and one scorer,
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

### Comparing providers

`webench router compare-providers` says which provider and tier is worth a test against the router's choice of today,
and what a table built from the winner would change. It reads judged answers, calls nothing and spends nothing.

```sh
uv run webench run search --suite <suite> --vendor-configs <today> <rival> <rival>   # results_as = "server_reply"
uv run webench judge --run runs/v3/<folder>
uv run webench router compare-providers search --run runs/v3/<folder> --rule <rule.toml> \
  [--previous <method_table.json>] [--candidate <candidate folder>] [--today <vendor config>]
```

| Word | When |
|---|---|
| TEST | shown to be ahead, by about enough to notice on a whole answer; or much cheaper or faster, with a loss above `may_lose_points_per_call` ruled out |
| SHARED TEST | a real gain too small for a test of its own, with no added cost or time: add it to the next test of something else |
| NO | neither, or it surely adds more cost or time than the rule allows, or WebRouter can't run it, or your callers hold no key for it |
| STILL IN, OUT | a first look, before the planned questions are asked. It only drops rivals |
| NO VERDICT | too many failures, too few complete questions, an answer without a price, or a cost or time too uncertain to rule out |

- **Today's choice** is read from the method table (the installed one, or `--previous`) with the installed router's own
  pick code. The run has to hold it, asked with the request its row sends. `--today <vendor config>` compares with
  another one, such as what runs when the router is off.
- **The text has to be the one assistants read.** Search answers written from anything but the server's reply
  (`results_as = "server_reply"`) are refused: another text can rank providers differently.
- **A question is one draw,** however many answers it has. For a second answer, list it twice in the suite, with the
  same text under two ids. A provider's failure counts as 0, also after `run --retry-failed` got an answer. Only the
  `test` split is read.
- **A call is only part of an answer.** The rule says how often an average answer uses the tool, and what one costs and
  takes. The points are the most an answer can gain, as if one call's lead carried over whole. Added cost and time are
  as if calls ran one after another. They leave out failed calls, and what a longer result costs the assistant's model.
- **How sure:** a single rival has to lead in the share of redraws `lead` asks for. With several, one leads by luck
  more often, so the bar rises with their number: 0.95 becomes 0.975 for two and 0.9875 for four. Name that number in
  the rule (`rivals`): more are then refused, and fewer don't lower the bar. A rival your callers can't get doesn't
  count. Few rivals make a sharper test. A loss, a saving and an added cost are held to the far end of their 95% interval, whatever the number
  of rivals, so one very slow answer can't make a TEST. How large a lead is comes from the average.
- **The winner is flattered** by the questions that picked it. A TEST is a reason to ask new questions, not to ship.
- **The whole line** (`--candidate`): both tables are read by the installed router's code under every preference and
  limit where today's picks something. The new one FAILS when a pick is surely worse than `may_lose_points_per_call`
  allows or surely adds too much cost or time, when the call with no preference or limit could do either, when the
  average over all limits could lose too much, or when setting a limit can lead to a dearer pick than setting none, by
  more dollars than in today's table. In that average every preference and limit counts the same. PASSES means that no
  loss above `may_lose_points_per_call` was shown: a smaller one still passes. It covers the tiers of one tool, not
  which tool runs. A changed pick the run doesn't hold is no verdict: ask it too, or name the providers your callers
  hold no key for in the rule's `without_key`.
- **One reading.** The verdict goes to `provider_choice-<today>.json` in the run folder. Once answers were compared, the
  bars and the rivals are fixed: a rival that joins later would get a lead by luck more often. So ask all of them in one
  run. More answers may follow a first look or NO VERDICT: ask them only of today's choice and of the rivals without a
  word, because a word stands and other answers to it are refused. Every reading of a new table stays on record. A new
  run of the same questions is another folder, which this can't see.
- Exit 0 when every rival got a word and the new table PASSES or changes nothing, 1 when not, 2 when the run can't say.

The rule is written and committed before the run. These numbers are made up: take `answer` from your own assistant's
saved answers, and `worth_a_test` from what a test of the size you can afford would show.

```toml
description = "Replace a provider only for a gain a user would notice."
lead = 0.95             # the share of redraws a single rival has to lead in; the bar rises with each other rival
rivals = 2              # how many the run is going to have, today's choice not counted
may_lose_points_per_call = 2.0  # of 100: a loss to rule out before cheaper or faster counts
may_add_pct = 10.0      # of a whole answer's cost, and of its time
least_pct = 1.0         # less than this is no difference
max_failed_share = 0.1
min_complete_share = 0.9
without_key = []        # providers your callers hold no key for, so the router can't pick them

[worth_a_test]          # on a whole answer
points = 1.0
cost_pct = 10.0
time_pct = 10.0

[search]                # and [research], when it is compared
first_look = 40         # questions
verdict = 120
time_limits_s = [1.0, 3.0]
answer = { share_using = 0.5, calls = 2.0, cost_usd = 0.10, seconds = 30.0 }
```

### Retraining the provider choice

`webench router retrain providers` goes from questions to a new method table in one command. It asks today's choice and
a few rivals the same questions, judges the answers, compares them by a rule written before, and says one of three
things:

| Result | When | What it leaves |
|---|---|---|
| `candidate` | a rival earned TEST or SHARED TEST, and the new table's whole line doesn't fail | `candidate/`: today's table naming the rival first |
| `keep today's` | every rival surely gains less than `worth_a_test.points`, or surely adds too much cost or time, or users can't get it | nothing to build |
| `not shown` | anything else | the reason for each rival |

```sh
uv run webench router retrain providers --settings retrain.toml --out <folder> --max-usd <usd> --dry-run
uv run webench router retrain providers --settings retrain.toml --out <folder> --max-usd <usd> --first-look-only
uv run webench router retrain providers --settings retrain.toml --out <folder> --max-usd <usd> [--leave-out-unscored]
```

Three files, committed before the run: `retrain.toml`, the rule ("Comparing providers" above), and `vendor_configs.toml`
with `results_as = "server_reply"` for search. These numbers are made up:

```toml
tool = "search"                 # or "research"
suite = "<suite or dataset>"    # its test questions
rivals = ["<vendor config>"]    # few: each one more raises the bar for all
rule = "rule.toml"              # beside this file
# previous = "method_table.json"  # beside this file: today's table, when it isn't the installed one
version = "0.2.1"               # the new table's
judge_usd_per_answer = 0.05     # for the estimate and the cap
score_spread = 30.0             # how much one question's points differ between two providers; for the odds only
may_differ = []                 # request fields that may differ from a user's call
exclude_evidence = []           # vendors that never check an answer, as in `webench judge --exclude-evidence`
```

- **Today's choice** is read from the method table and is always asked again, in the same run, scored by the same judge.
- **Every rival needs a row** in that table. For a provider without one, build a table that has it (`webench router build
  plan-providers`, "Provider tiers" above) and name it as `previous`.
- **Two steps.** After the rule's `first_look` questions, rivals that are behind are dropped. The others and today's
  choice get the rest, up to `verdict`. The first look decides nothing else.
- **Pay for the first look alone:** `--first-look-only` stops after it. Its cap has to cover only the first look. The
  screen then names the dropped rivals, and nothing else about any rival. The same command without the option, with a cap
  for the whole run, asks the rest.
- **The same request.** For $0, the command compares the request the run measures with the one a user's call sends once
  the table names the provider. A difference stops today's choice and leaves a rival out, unless `may_differ` names the
  field: add one when the answer can't depend on it. A rival that no mode of WebRouter can run is left out too.
- **The questions** have to be plain ones. A research question with instructions, a task and a schema goes to some
  vendors as a job, which the router never sends: the dry run says NO when one would be asked that way.
- **The dry run** shows answers and dollars for the first look and at most, the request check, every check that would
  stop the run, and how often each result would come out if the rivals were equal, better or worse.
- **`--max-usd`** covers answers and judging, over every attempt on the folder. A run that would pass it isn't started. At
  the cap nothing new starts, but judgings already in flight finish (up to `--workers` of them), so a judge that is much
  dearer than `judge_usd_per_answer` can end above it. What the judge charged without giving a score counts too
  (`unscored_judging.json` keeps it). Calls whose cost nobody knows are counted apart, not in dollars.
- **Failures:** a provider's failed call counts 0 and isn't asked again. A call that failed on our side is, except an
  answer the writer's own length limit cut off: asked again it would end the same way, so its question counts as
  incomplete.
- **Who checks the facts:** all answers to one question are checked by the same vendor, and never by one the run asks:
  a vendor can't check its own answers, so another one would check those. The dry run's `evidence` line names who checks.
  With nobody left it says NO: compare fewer vendors that the judge searches with, or name fewer in `exclude_evidence`.
  Scores with other vendors left out can't be compared with these.
- **An answer the judge refuses each time** keeps the run from ending. When all else is there, the screen names
  `--leave-out-unscored`: the run tries once more, then goes on without those scores, and their questions count as
  incomplete for everybody. Use it when the judge works and still refuses these answers, because the result is final. It
  never leaves out an answer the judge didn't try, or one it dropped for lack of credit, a key or the cap.
- **Ctrl-C** ends the run and keeps what was answered and scored. A call still under way at that moment may be billed, and
  nobody can count it.
- **Resuming:** the same command again asks and judges only what is missing. While anything is missing it shows no word
  on any rival. The settings, the rule, the table, the questions, the asked configs and rivals, the answer writer and the
  judge version are fixed by the first paid call.
- **The new table** has today's rows. Only the named first choice changes, and the cost and time of the providers asked
  every question. `candidate.json` keeps the days they were measured. Their quality stays: it comes from other
  questions.
- **Two whole lines.** The one that decides has the new costs and times on both sides, so it judges the named choice
  alone. The other compares today's table as it is with the new one, as `compare-providers --candidate` does. It shows
  what the new costs and times move by themselves, such as a provider that no longer fits a limit. It never decides: read
  it before you ship the table.
- **A candidate is a reason to test, not to ship.** It won on the questions that picked it. Ask new ones ("The final
  test of a provider" below), then run `webench validate`.
- Exit 0 for each of the three results, 1 when something is still to ask or judge, 2 for a refusal.

### The final test of a provider

`compare-providers --final` reads one rival against today's choice on questions neither was picked on, with two judges.
It reads saved answers and scores, once, and makes no call.

```sh
uv run webench run search --suite <new questions> --vendor-configs <today> <rival>
uv run webench judge --run runs/v3/<folder>          # the first judge
uv run webench router compare-providers search --run runs/v3/<folder> --rule <rule.toml> --final \
  --scorer-version <the first judge's>
```

**Not in webench yet:** a command for the second judge. `webench judge` always uses the same judge models. Until there is
one, another judge's program has to write its verdicts to `verdicts/<its scorer version>.jsonl` in the run folder, in the
form `webench judge` writes. The run then has two judges' files, so `--scorer-version` has to name the first.

The rule file gets one more table, committed before the run. These numbers are made up:

```toml
[final]
deciding = ["<source>", "<source>"]   # at least two: only their questions decide
beside = ["<source>"]                 # shown, never deciding; a source in neither list is refused
questions = 130                       # the deciding ones planned
second_judge = "<scorer version>"     # a judge by another maker, with verdicts in the same run folder
lead_average = 0.95                   # the average of both judges is above 0 in this share of redraws
lead_each = 0.90                      # and so is each judge alone
```

- **`confirmed`** when all three bars hold: the average, each judge, and `may_add_pct` for the cost and time a whole
  answer could gain. Else `not shown`, with the bar that failed; it says so when only one judge sees the gain.
- A question's source is its `source_feed`, else its `source`, else its category. One that is listed under a `deciding`
  and a `beside` source doesn't decide.
- **Two judges:** a scorer version that differs only after its `+` is the same judge with other evidence vendors left
  out, and is refused as the second one.
- **A rival users can't get** is refused: WebRouter can't run it as measured, or your callers hold no key for it.
- **Read once.** The result stands in `provider_final.json`. With another rule, answer or score it is refused: ask new
  questions. So is a run whose answers `compare-providers` without `--final` compared before.
- Exit 0 for `confirmed`, 1 for `not shown`, 2 when the run can't say.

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
  `table` and `two_stage` (the candidate's routers, read as `router eval` reads them; a pick other than research
  falls back to search), `always_research`, `best` (the higher-scored answer, search on a tie).
- **Per policy:** quality (the board's rule, 0-1; printed 0-100), the paired difference against always-search with a
  seeded bootstrap 95% interval, the share fully correct (factual accuracy, coverage and hallucination all at least
  9), research share, cost per question (over `costed`: the questions with a known cost for every step of both answers, the
  same ones for every policy) and median latency. Each router is also set against
  a random split at its own research share (`vs_random`): if its interval holds 0, this run doesn't show that its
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
    refused (that WebRouter can't read it). A candidate whose files are the baseline's own is refused unless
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
  `method_table.json` with `--boards <board or run folder> ...`, its carried rows taken from the baseline's own table.
  `--benchmark <folder>` builds it from a finished `release benchmark` folder's boards instead, and keeps its
  `cost.json` and `benchmark_result.json` under `benchmark/`; one that isn't `complete`, or lacks a board, is refused
  (`BenchmarkUnfinished`) and no other boards stand in.
  `--baseline` names the released WebRouter, the newest on PyPI if unset.
- **Checks come first:** before the folder is touched, a run is refused when the baseline doesn't read a file asked for
  (`BaselineCannotRead`), the release file lacks a table a step needs (`ReleaseTargetMissing`: `[tool_table]` and
  `[router_eval]`, `[stage2]` with `--depth`, `[method_table]` with `--boards`), there is no spend cap, the suite or a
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
- **Keys:** the CLI gets its model key (`ANTHROPIC_API_KEY`, or `OPENAI_API_KEY` unless `--codex-auth`), and the server
  `NIMBLE_API_KEY` or the provider keys the build itself names (`python -m webench.harness.providers --key-names`,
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
| `webench/router/`, `release.toml` | Building the router's files (`webench router build`), comparing its providers (`webench router compare-providers`), choosing the first one again (`webench router retrain providers`) and what a release builds from |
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
