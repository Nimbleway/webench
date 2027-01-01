# Methodology

How a webench run measures a vendor, and which command produces each number. A number in these docs names the
command that writes it. Numbers on [webench.net](https://webench.net) were made with an earlier implementation and
judge, so they are not the numbers this repo produces.

## What a run measures

Each vendor config is one vendor at one effort tier, with fixed parameters (`vendor_configs.toml`). A run sends the
same questions to each selected config.

| Measure | What it is | Command |
|---|---|---|
| Answers, cost, latency | One call per question and config. Vendor cost and latency cover answered questions. The answer writer's cost and latency sit beside the vendor step. An agent's cost is per asked question, failed answers included. Its latency is over answered questions, per answer, summed over its steps. | `uv run webench run` |
| Measured cost | Replaces an estimate recorded on a call with the measured cost. | `uv run webench costs reconcile` |
| Quality | `judge` writes a score per dimension. `board` then writes quality: the mean of the scored dimensions except `schema_compliance`, divided by 10, so 0–1. | `uv run webench judge`, then `uv run webench board` |
| Board | On the test split: two quality means, each with a 95% interval (normal approximation, clipped to 0–1; a single answer gives a zero-width interval): `quality` (a `vendor_error` counts as 0) and `quality_scored` (scored answers only). Also mean cost per answered question, latency median and 95th percentile (answered questions only), the answer writer's cost and latency beside them, and tiers. | `uv run webench board` |
| Run health | Answered and judged shares, the effort check, and whether the run passes the thresholds in `release.toml`. | `uv run webench check` |
| Question sets | How far a gap between two vendors may be off, and how many questions nearly every vendor answers. | `uv run webench check --run <folder> --stage vendor-questions` |

Search answers are written by one fixed answer writer, so search vendors are compared on their results. Research
vendors write their own answers, except configs marked as using the answer writer (`exa.research@*.reader`).

`results_as` in `vendor_configs.toml` says what the answer writer reads of a search:

- `page_starts` (the default): each result's title, address and first 2,500 characters.
- `server_reply`: the reply an assistant gets from the `search` tool of WebRouter's MCP server. The installed server's
  own code makes it from the vendor's response, so it is cut, and gives a date or a written answer, exactly as the
  server does. A vendor webench calls directly (Bright Data, Firecrawl, Jina, Oxylabs) is put through the same code,
  with the dates Jina gives. One part is left out for every vendor: the data APIs WebRouter lists beside its own
  searches, which depend on the keys the machine holds. A `WEB_ROUTER_*` setting changes the reply only when the shell
  sets it, not from an env file. An answer cites only the results the server kept in the reply. A `results_chars`
  below the server's size limit for a reply is refused before any call.

The two ways never share a run folder, nor the hash of a config the answer writer answers for; a research config that
writes its own answers keeps its hash. The same holds for two servers that reply differently to webench's fixed sample
searches: long pages, a written answer, more results than fit, short pages, and pages with no score or date. A
difference none of these shows keeps the hash; `run.json` records the WebRouter version. The server masks each
credential's value in its reply, so a credential that is an ordinary word can change the hash too.

The server's reply also shows the answer writer the vendor's name, cost and time, which `page_starts` doesn't. That
could affect the answer, so keep it in mind when comparing the two. `server_reply` hasn't been measured yet: there are
no scores, costs or times to compare with `page_starts`.

A research call through WebRouter records cost in this order. A call with none is left out of the mean.

1. WebRouter's reported cost.
2. The config's `price_usd`.
3. The list price, when the call adds `provider_options` the config doesn't set and WebRouter reported no cost.
4. WebRouter's estimate, or none.

Search through WebRouter keeps WebRouter's cost, or none. Direct search vendors record the list price as an estimate.
Latency is the call's elapsed time as WebRouter reports it, else measured locally.

## Comparisons

`webench board` compares configs on the test-split questions it asked them.

- The headline `quality` and `tier` pair on every asked question (`all_asked`). A `vendor_error` counts as 0. An
  `our_error`, a pending call, or an unscored answer is left out.
- `quality_scored` and `tier_both_scored` pair on scored answers only.
- A difference is the mean gap over the questions in that pairing, with a 95% bootstrap interval (2,000 resamples,
  seed 0). `webench.stats.paired_bootstrap` is that calculation.
- Fewer than 2 shared questions never beats.
- Tiers are per tool. Tier 1 is the quality leader and every config whose gap behind the leader has a 95% interval
  that reaches 0 or below. Later tiers repeat that from their own leader. Order inside a tier is not a rank. A
  config with no scored answers has no tier. `webench board` writes this into `board.json`.

## Chart questions

`top150_research_ids.txt` and `top150_search_ids.txt` in the V2 datasets (`data_sets/webrouter-v2/README.md`) are the questions where effort
tiers separate most. A fresh reporting run is a new `webench run` of the suite, then `webench judge` and
`webench board`. It does not reuse the scores on webench.net.

## Changelog

- 2026-12-26. `results_as`: the answer writer can read the MCP server's own reply. The default is unchanged.
- 2026-12-13. First public page: quality, cost, latency, the test-split board, and the command that writes each.

## Where the files are

A run folder (`runs/v3/<suite>-<hash>[-<name>]/`, gitignored) holds `responses.jsonl` (the calls), `verdicts/` (the
scores), `board.json`, `summary.md` and `explain.md`. `webench board --run <folder>` rewrites the board from what is already
saved. It makes no vendor call.
