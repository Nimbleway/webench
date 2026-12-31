# AGENTS.md

Guidance for AI coding agents in this project. Humans: see [CONTRIBUTING.md](CONTRIBUTING.md).

## What this project is

`web-evals` is an LLM judge for web agents. For one question and answer (with citations) it
**gathers evidence** (a verifier model fact-checks the answer's claims with web search and page
reads) and then **scores** six dimensions on 1-10 from that evidence. Every judgement names the
judge version, models and evidence provider it used.

## Layout

- `src/web_evals/__init__.py`: the public API, and the only stable one: the names in its `__all__`. Everything else
  is internal. `_version.py` holds the release number. `judge.py` holds `Judge`; `types.py` its data types
  (`JudgeInput`, `Evidence`, `Judgement`, `EvidenceTools`, ...); `errors.py` its errors (`WebEvalsError` and below,
  `ErrorType`).
- `src/web_evals/cli.py`: the `web-evals` command: it parses the arguments and prints, and does nothing else;
  `__main__.py` runs it as `python -m web_evals`.
- `src/web_evals/harness/`: what the command does around the judge (it imports the judge, never the reverse):
  `records.py` (the lines of a run's files: `AnswerRecord` and `read_answers`, `ScoreRecord` with its `Cost`, the
  `Configuration` a resume must match and `--like` replays, and the run directory's `Manifest`), `loop.py` (`score`: answers scored in order with the cost cap into a `Sink`, a stream
  or a run directory, returning a `RunResult`), `plan.py` (before a run: the keys checked live, `require_keys`, and
  `plan`, the `DryRun` of `--dry-run`), `store.py` (run directories: lock, one `ScoreRecord` file per answer, resume,
  and `scores.jsonl`, `summary.json` and `report.html` written), `replay.py` (`--like`: a recorded run's
  `Configuration` read back and given to a new judge explicitly, never through the environment; `--reuse-evidence`:
  its successful fact-checks by evidence key, which `loop` scores instead of gathering again),
  `costs.py` (pricing usage and web calls; unknown is `None`, never 0) and `summary.py` (a run's `Summary`, its
  intervals, fact-check rates and judge spread, and its HTML page). `loop.py` also prints the progress line and sends
  the run's events (`events.jsonl`) and traces (`--trace`) to the sink.
- `src/web_evals/observe.py`: what a run sees inside one answer while the judge knows nothing of runs: events (`emit`,
  `events_to`), traces (`traced`, `tracing`) and the step a call is for (`step`), all context variables that are off
  until a caller turns them on.
- `src/web_evals/clients/`: every outside call, in two subpackages, with `common.py` for what both share
  (transient statuses, backoff, hosts, per-thread sessions).
  - `models/`: one client per model host: `valar_client.py` (`valar:` refs), `litellm_client.py` (LiteLLM) and
    `bedrock_client.py` (boto3), on `base.py` (`ModelClient`, the `CallSettings` it sends, error classes), all
    speaking the Converse shapes in `shapes.py` (requests built) and returning a typed `ConverseReply`
    (`payloads.py`, with the hosts' own replies each client validates on arrival). `refs.py` turns a model ref into its
    client (one registry of `provider:` prefixes); `calls.py` retries and sizes every call; `usage.py` meters their
    tokens (`ModelUsage` rows); `catalog.py` is the only way LiteLLM is imported (`import_litellm()`, guarded) and
    answers every lookup in its model list (price, output limit, prompt caching, reply schema).
  - `evidence/`: the verifier's web tools: `web_tools.py` (`WebRouterEvidence`, the `EvidenceTools` a judge uses by
    default: search through WebRouter, page reads direct), `providers.py` (one `EvidenceProvider` class per provider:
    what its search sends, how a result reads, its page reads), `retries.py` (their web calls' retries: `CallFailed`,
    `with_retries`) and `blocklist.py` (benchmark answer keys and dataset pages the verifier must not read: search
    results on them are dropped and page reads refused). Which provider a question uses is
    `scoring/evidence/evidence_keys.py`'s.
- `src/web_evals/scoring/`: the judge itself: `scorer.py` (the dimension prompts and their grades), `replies.py` (each
  reply's shape and its reply schema), `roles.py` (how a role calls its model: `RoleCall`, and a reply's JSON read,
  re-asked once), `schema_check.py` (schema_compliance's code-computed field check), `answer_format.py` (the answer as
  the judge reads it), `prompt_data.py` (untrusted text made safe inside the prompts' data tags), `judge_version.py` (a
  version file read into the typed `JudgeVersion`, its names and data tags checked at load; its
  `params.thinking_budget` and `params.effort` set each call's thinking per verifier stage and judge dimension, carried
  explicitly on each `RoleCall` (`with_thinking`) into `calls.converse`, which sends the model the one it takes
  (`ModelClient.thinking_control`: `effort` for Claude 4.6 and newer, `budget` for GLM on Valar and older Claude), and
  recorded in `Settings.thinking_budget`, `Settings.effort` and `Settings.thinking_control`; its `metrics` are the
  dimensions it scores; `JUDGE_VERSION` names the version runs use by default, `DIMENSIONS` its dimensions), and
  `versions/` (one JSON file per judge version holding all of its prompt text, each dimension prompt as sent).
  - `evidence/`: the fact-check the dimensions are scored with: `fact_check.py` (its stages, retried while every web
    call failed), `verifier.py` (the verifier's tool loop and the code behind each tool), `pages.py` (one fact-check's
    pages, each read once and searched whole, for a version that reads whole pages), `verdicts.py` (the verifier's
    verdicts checked against the URLs it saw and the blocklist), `evidence_report.py` (the typed `EvidenceReport` the
    stages write and the dimensions read; imports nothing of ours), `report_text.py` (its sections as the dimension
    prompts read them) and `evidence_keys.py` (the frozen key and provider-pick rules).
- `tests/`: unit tests, offline, laid out like `src/web_evals/` (`clients/models/`, `clients/evidence/`, `scoring/`,
  `scoring/evidence/`, `scoring/versions/`, `harness/`, plus `scripts/`), one `test_<module>.py` per module it tests;
  file names are unique across folders, so pytest needs no package files. What spans modules sits at the top
  (`test_judge.py`, `test_cli.py`, `test_cli_end_to_end.py`, `test_failure_isolation.py`, `test_public_api.py`;
  `test_live.py` alone calls real APIs, opt-in: see "No live calls in tests").
  `clients/models/test_calls.py` runs request sizing and cut-offs on every model client. Every stand-in is in
  `tests/fakes.py`; the `fake_judge` fixture (`conftest.py`) puts a scripted model and scripted evidence tools behind
  every `Judge`, so tests don't patch the judge's own names. `tests/golden/` pins v1.0's request text
  (`scoring/versions/test_v1_0.py`; rewrite it with `pytest --regen-golden`, only on purpose: see CONTRIBUTING),
  and `tests/golden/saved_run/` is a 1.0 run directory that must keep loading (never rewritten: see CONTRIBUTING).

## Commands

```bash
make install     # uv sync
make check       # lint (with a complexity gate), mypy, tests: what CI runs here (the repo's scripts/check.sh judge)
make test-live   # opt-in live tests against real APIs with your keys (tests/test_live.py); never in CI
```

## Rules that matter here

- **A released version file is never edited.** A change to its prompts, reference models, budgets or evidence
  providers is a **new version file**. Published numbers are traced
  to their version id.
- **The version file is not the whole judge.** Code (clients, retries, prompt layout) can change scores
  without touching the file. The only promise is one-way: a new version file may move scores; an unchanged
  file does not guarantee unchanged scores. Say in the PR when a code change can move scores.
- **There is no default model.** The user names it (`--model`, required by `score` and `check` unless `--like`
  supplies the recorded run's; `Judge(model=...)`), and a missing one fails before any call. A version file's
  `reference_models` only record the model the release was developed and checked with: never call with them. Results, manifests and `--like` record and compare the models a run used (`Settings.models`).
- **The evidence provider rule is frozen**: `evidence_provider` picks one of the version's
  `evidence.search_providers` per question, from its `question_key` (version, question and schema), so every answer
  to one question is checked against the same index. Never change how that key is built.
- **No live calls in tests.** Tests run offline with no keys; fake the client or the evidence instead. The one
  exception is `tests/test_live.py`: tests marked `live`, deselected by default (`addopts`), the only ones the
  network guard and key scrub in `conftest.py` let through. They run the real CLI against Valar
  (`VALAR_API_KEY`), Bedrock (AWS credentials, `AWS_REGION`, optional `WEB_EVALS_LIVE_BEDROCK_MODEL`) and LiteLLM
  (`OPENROUTER_API_KEY`, or `WEB_EVALS_LIVE_LITELLM_MODEL` and its key), plus one fresh fact-check (a model key, an
  evidence key, optional `WEB_EVALS_LIVE_FACT_CHECK_MODEL`), and skip without their keys: `make test-live`, or
  `uv run pytest -m live -rs -k valar` for one. Keep them few and small, with their cost in the docstring; never
  add them to CI.
- **Never print, log or commit a key.** Report key names and set / missing / rejected only.
- **Write as if public.** No customer names, internal hosts, private links, ticket ids or private repo
  names in code, comments, docs or commit messages.

## Engineering rules

- **Simplest thing that works**: is it needed? does it exist here, in the stdlib or a dependency?
  Then the smallest diff that fixes the root cause.
- **Comments are a last resort**: only a non-obvious why, a hidden invariant or a known limit.
- **Don't extract single-use one-expression functions.**
- **Python**: type hints everywhere, top-level imports only, `raise ... from e`.
- **New dependency**: compare adoption and maintenance first; prefer the stdlib or a 20-line helper.
- **Never push to `main`**: branch, PR, review. Every user-visible change adds a line under
  `## [Unreleased]` in `CHANGELOG.md`; until the first release it says only "Initial version." (no new lines).
