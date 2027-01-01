# question-generation

Writes fresh WebBench Search and Research questions from things that changed on the web in the last days or weeks.
It is the generator behind the V2 question sets, ported from a script to a package. The prompts, categories, quotas, model
choices and output records are unchanged.

No gold answers are stored. No benchmarked vendor's search is called. No human review.

## The five steps

1. **Find a change** (`feeds`): about 35 free, public, primary feeds across 15 categories (SEC filings, press wires,
   Crossref, arXiv, NWS, Federal Register, city open data, recalls, GitHub releases, Kagi Small Web...). Up to
   `--per-feed` dated events per feed.
2. **Fetch the page** (`pages`): the event's page as plain text (trafilatura), cut to 6,000 characters (60,000 for deep
   sources). A feed record
   that is its own page (an NWS alert, a city licence row) is used as is; a long feed summary stands in for a page
   that won't fetch.
   A page is read only when its site's `robots.txt` allows it, at every address it sends us on to. A site whose
   `robots.txt` can't be read is left alone; one that has none is open. A pause it asks for between pages is kept in
   full: once the pauses for one site would pass 10 minutes, its other pages are left out. The run prints how many
   pages that cost. Feeds are made for programs and aren't checked.
3. **Write** (`writing`): one question per candidate. The writer alternates between two model families:
   `claude-sonnet-5-5` and `gpt-6.1-sol`. Each candidate has a target tool, category, freshness, difficulty, and,
   depending on the mode, a public-benchmark style (with up to three V1 exemplars) and an effort recipe.
4. **Check** (`checking`): `gpt-6.1-terra` answers with no web access, then the writer's *other* family judges
   whether the question is grounded in the page, does not give itself away, makes sense, is in the right category,
   is realistic, rates at least 3 of 5 for being smart, and isn't memorised (a fresh or hard question the no-web
   model got right).
5. **Select** (`selection`): drop near-duplicates of each other and of V1 queries (word-trigram Jaccard of 0.5 or
   more), then fill each (tool, category) quota, best-rated first and evenly across recipe and style.

Good questions should also separate effort tiers: for example, a provider's low tier should usually score below its
high tier on the same question. The generator now treats this as an explicit seed-selection signal for Research-shaped
requests. The final label must still come from an offline paired run: ask the same question at the relevant tiers,
judge the saved answers blindly, keep only clear tier-correlated wins, and drop ambiguous rows before training or
publishing claims.

`planning` turns the quotas into candidates (2.5 written per kept question, except `smoke`), `report` writes the
per-category funnel and go/no-go, and `pipeline` runs it all.

## Run it

```sh
cd question_generation
uv sync
uv run question-generation --mode smoke --out runs/smoke --v1-data path/to/vertical_dataset/data
```

Modes: `smoke` (one per cell, 30 candidates), `pilot` (341 kept), `round1`, `round2`, `round3` (dress rehearsal,
about 180 kept), `research_e2e` and `search_e2e` (60 kept per category), and the probes `research_v21`,
`research_v22`, `search_v21`, `search_deep` and `research_deep` (below). Other options: `--per-feed`, `--seed`,
`--concurrency`, `--categories` (a re-run of some categories), `--per-cat` (scale a probe), `--exclude-runs` (skip
pages earlier runs used). A new kind of question needs no new mode: write a recipe file (below).

To merge finished runs and select again with no model calls (a category re-run replaces that category's earlier
candidates):

```sh
uv run question-generation --reselect runs/pilot runs/pilot_weather --out runs/pilot_merged
```

Each run folder gets `events.jsonl`, `feed_stats.json`, `candidates.jsonl`, `kept.jsonl` and `report.json`. The raw
rows can name people from social and personal-site feeds, so `.gitignore` keeps them out of git; the aggregates can be
committed.

A kept row also says who accepted it and when: `checked_by`, `verdict`, `read_on` and `checked_sha256` (a hash of the
question they read). With `found_share` from the `hard` step, that is all `webench questions ready` asks of a row.

### A recipe file: a new kind of question without new code

`--recipe-file <file.toml>` replaces `--mode`. The file says what a build asks, from which feeds and in what way;
`recipes/` has one to start from. The build copies it to its run folder as `recipe.toml`.

| Key | What it says | If left out |
| --- | --- | --- |
| `tool` | `search` or `research` | needed |
| `categories` | the categories to fill | needed |
| `kept_per_category` | questions kept in each; 2.5 times as many are written | needed |
| `designs` | what makes a question hard: `effort`, `longtail`, `linked`, `breadth`, `depth`, `full_text`, `joined`, or your own. They win over the design a deep feed brings | needed |
| `[own_designs]` | your designs: a name and the lines the writer is given | none |
| `feeds` | feed names from `feeds --list`; each category needs one | every ordinary feed of the categories |
| `styles` | benchmark styles, or `none` | `none` |
| `difficulties` | `easy`, `medium`, `hard` | `hard` |
| `fresh_share` | share asked as fresh, 0 to 1 | the category's own |

A list's values are drawn evenly in each category. A file with a wrong key or name is refused with what fits, before
any model call.

### Feeds on their own

```sh
uv run question-generation feeds --list
uv run question-generation feeds --recipe-file recipes/example.toml --out runs/feeds-today
uv run question-generation --recipe-file recipes/example.toml --events runs/feeds-today --out runs/example
```

`feeds` reads the feeds and writes `events.jsonl` and `feed_stats.json`, with no key and no model call. `--events`
builds from such a folder and reads no feed, so several recipes can be tried on the same day's events. A question
written from a feed's own text carries the day the feed was read; one whose page is fetched carries the day of the build.
`feeds` names each feed that gave nothing, and exits 1 when none gave an event. A category of the recipe without any
event stops the build before a model is asked.

### Deep sources

`search_deep` and `research_deep` read other sources (`deep_feeds`): long documents a professional opens for a figure
that a search result's few lines don't show.

| Source | Recipe | Mode |
| --- | --- | --- |
| New arXiv papers at their full text (`arxiv.org/html`), not the abstract page | `full_text` | `search_deep` |
| Federal Register rules of 4 to 8 printed pages: fees, limits, quotas, dates | `full_text` | `search_deep` |
| U.S. import duty rates per company on one product, from two notices | `joined` | `search_deep` |
| The same from three or four notices, one per country and kind of duty | `joined` | `research_deep` |

- **Text:** a page is read to 60,000 characters instead of 6,000. A joined question's text holds every page it needs,
  each under its address, for the writer, the checker and the hard filter's marker alike. If one page is missing, the
  question is dropped. Its kept row lists the other pages in `linked_urls`. `--exclude-runs` and `merge` compare
  them all.
- **Question:** about 12 words, mostly keywords, often a short list, never about a private person.
- **Two more checks:** the text settles the whole answer (`not_settled`), and the answer isn't in a title, abstract or
  summary, or in one joined page alone (`not_buried`).

**V1 data.** `--v1-data` is the folder of V1 dataset JSON Lines files (`data_sets/webrouter-v1/`, not part of the public
repo). Every `*.jsonl` there is used for dedupe, and `train.jsonl` and `test.jsonl` for style exemplars.
Without it the run still works, but nothing is deduped against V1 and style prompts say "no examples", so runs are only
comparable with the source's when it is given.

## From builds to a question set

These steps run after the builds. No benchmarked vendor's answer is involved until offline label validation:

1. **Research fit** (`fit`): Claude (`claude-sonnet-5-5`) and GPT (`gpt-6.1-sol`) each estimate how many distinct pages
   a complete answer needs. A Research question is kept only if both say 3 or more; a family that fails three times
   (three model calls, each without the client's own retries; a reply without a whole number of pages, 0 or more, is
   a failure) counts as 0 pages and its error is recorded. Writes `research_fit.jsonl` beside `kept.jsonl`; the
   summary line counts the estimates that failed.
2. **Hard filter** (`hard`, optional): two assistants, `claude-sonnet-5-5` and `gpt-6.1-sol`, try each question with
   their vendor's own web search. The other family marks each answer item by item against the source page. A question
   stays only if both assistants leave more than a fifth of its answer unfound. An assistant that settles a question
   alone does as well with any search provider behind it, so such a question can't separate providers. Before them a
   small one, `claude-haiku-5-5` with at most 4 searches, takes a cheap first look, marked the same way. A question it
   settles is dropped without the full searches; one it doesn't settle isn't hard yet, and the two decide. `--max-usd`
   is required and starts no question after that spend (those under way finish), and `hard.jsonl` holds every verdict. A
   stopped run goes on with the same command and pays for no answer twice: it asks again only where a call failed or a
   page didn't open. The output folder can't be a build's. It has its own `kept.jsonl`, so give it to `merge` in place
   of the build. **A set filtered this way compares providers with each other. It can't compare one with an
   assistant's own search, because it was chosen where that search falls short.**
3. **Merge** (`merge`): every build's kept rows (Research rows only when fit) by tool, sorted by id, shuffled by one
   random stream seeded once, in the order search, research, extract, browse; the first `--per-tool` of each are taken.
   Each row gets `tool_built`, `build` (the build folder's name) and, if given, `split`. Writes `questions.jsonl` and
   `merge_report.json` to a new output folder.
4. **Overlap check** (inside `merge`): the set must share nothing with any `--exclude` set, by id, by normalised text
   (case, spacing, punctuation and the "Asked as of" suffix ignored), by source page, or by Federal Register document
   number (older sets stored federalregister.gov URLs, newer ones govinfo.gov). Nor may two rows of the set repeat an
   id, a text or a document. Any overlap exits 1, lists each overlapping row once and writes nothing.
   `--drop-overlap` instead leaves overlapping rows out before the draw (of two rows that repeat each other, the one
   with the lowest id stays). Without `--exclude`, `merge` warns that nothing was checked; an `--exclude` set with no
   question rows (rows with an id, a text or a source page) exits 1.
5. **Offline label validation**: before a set trains Router 1, Router 2 or public WebBench claims, run the same
   questions on the competing arms and judge the saved answers blindly. Router 1 labels come from paired primitive
   runs on the same provider (`search` against `research`, or `browse` against `extract` when applicable). Router 2
   outcomes come from the same primitive across provider tiers under the same budget rule. Keep only clear wins:
   high effort must improve quality enough to justify its cost and time, or the row is labelled Search/low tier or
   dropped. Store the label, margin, cost, time, judge version, provider configs and split. Training, threshold tuning
   and final proof must use disjoint splits; the final proof set is never used to tune the recipe.

   To avoid leakage and judging bias, the label pass must randomise answer order per question and provider, hide the
   arm names from the judge, and use the same answer writer prompt for every arm. Evidence for judging may not come
   from the provider that wrote the answer, and a provider's high and low tiers are compared only on the same rendered
   question. Labels are frozen before any router is trained from them; if the recipe changes after reading scores, the
   changed recipe must be tested on a fresh split.

The intended sequence for the next generator version is:

1. Pull fresh feeds per category and preserve source lineage.
2. Write hard candidate questions from those sources.
3. Remove memorised, private, subjective, duplicated and one-search-easy questions.
4. Prefer candidates likely to separate primitives, providers and effort tiers.
5. Run offline paired arms and judge them blindly.
6. Keep only rows with clear labels and provenance.
7. Split into training, validation and sealed final sets.
8. Build Router 1 labels and Router 2 provider/tier outcomes from those saved results.
9. Export the dataset and reports so WebBench can reproduce what was selected and why.

Do not run the Router 1 OKR test until steps 1-7 have passed on a fresh split. A Router 1 precision/recall/F1 result
is meaningful only after the primitive labels are frozen, audited for leakage, and separated from the data used to
tune the router or its thresholds.

```sh
uv run question-generation fit --run runs/research
uv run question-generation merge --runs runs/search runs/research --per-tool 50 --seed 2025 --split lift_test \
  --out sets/mix --exclude sets/earlier_set_a sets/earlier_set_b
uv run question-generation audit-labels --questions sets/mix/labelled.jsonl --report sets/mix/label_audit.json
```

`--runs`, `--exclude` and `fit --run` take a local path or an `s3://<bucket>/<prefix>` folder (`uv sync --extra s3`,
AWS credentials from the standard chain). An `--exclude` folder is searched for `*kept*` and `*questions*` JSON (Lines)
files. `fit --run s3://...` needs a local `--out`. A prefix with a key that would be written outside the download
folder, or two keys that would be written to one file (names that differ only by case, or by Unicode form such as
`é` as one code point or as `e` plus an accent, count as one), is refused before anything is downloaded.

**Named sets.** `src/question_generation/recipes.toml` records merge settings for each named set (lift mix, dev mix,
confirm mix, train mix, verticals). `merge --recipe <name>` takes its `--per-tool`, `--seed` and `--split` from there
(flags win); the vertical recipe also selects `--drop-overlap`.

## Keys

From the environment, or a `.env` file in the folder you run from:

| Key | For |
| --- | --- |
| `ANTHROPIC_API_KEY` | the Claude writer and checker |
| `OPENAI_API_KEY` | the GPT writer and checker, and the no-web answer |
| `SEC_USER_AGENT` (optional) | the three SEC EDGAR feeds, which ask automated clients to declare a contact (`"Company Name contact@example.com"`); without it they are skipped |

A build or `fit` stops with an error naming any missing model key. `--reselect` and `merge` need no keys.

## Cost

The source's DATASHEET reports $10.19 for the pilot (336 kept of 341 target, 857 written; about $0.03 per kept
question) and $5.77 for 169 kept in round 3 ($0.034 each), against a target of under $0.05 per kept question.
`report.json` gives each run's cost per stage and per kept question.

## Checks

```sh
uv run pytest -q          # offline: no network, no model calls
uv run ruff check && uv run ruff format --check
uv run mypy src
```

## What differs from the original script

- A package with a `question-generation` command instead of a script run with `uv run --with ...`. `--out` is
  required (the script defaulted to a folder beside itself).
- Keys come from the environment or `./.env`, not `~/.config/webrouter/new_providers.env`, and a missing model key is
  an error up front rather than a failure on the first call.
- The V1 data folder is the `--v1-data` option instead of `../data` beside the script. Without it, V1 dedupe and
  exemplars are off (the script required the folder).
- `feed_stats.json` keys a feed that returned nothing by its feed name. The script used the function's name, which
  was `<lambda>` for most feeds, so several empty feeds in one category collapsed into one key.
- `--categories` accepts only the 15 known categories.
- Federal Register events point at the document's GovInfo page instead of federalregister.gov, which answers automated
  fetches with a CAPTCHA (the source made the same change later).
- `fit`: the GPT estimate's output budget is 6,000 tokens (the client's usual 3x for reasoning) where the source used
  2,000, and a failed estimate is recorded as `{"pages": null, "error": ...}` where the source wrote
  `{"label": null, "why": ...}`. The verdict rule is the same.
- `merge`: one command for what were several per-set scripts. The overlap check runs on every merge; the source ran it
  only for the vertical top-up. A repeated Federal Register document inside a new set keeps the row with the lowest
  id; the source kept the first in file order. A Research row its build's fit file has no verdict for stops the merge;
  the source read it as not fit.
- `fit`: a reply without a whole number of pages, or with a negative one, is retried like a reply without JSON; the
  source counted it as 0.
- `--exclude-runs` also leaves out a Federal Register document an earlier run used under its federalregister.gov URL.

- `search_deep` and `research_deep` are new, with their own feeds, recipes and checks. The other modes don't change.

Everything else (prompts, categories, quotas, the random draws for a given seed, model calls and their token limits,
check gates, selection order, the kept record and its id) matches the source. A one-off comparison against the
source code gave identical plans, selections and reports for every mode it has, identical prompts and model calls in
`build_one`, and identical feed parsing on the test fixtures.
