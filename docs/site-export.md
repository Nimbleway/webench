# Site export

`webench site export` writes a site's `webbench.json` (schema_version 3) from a run's judged boards. It changes
values only: the page's code and text stay as they are.

```sh
uv run webench site export --board search=runs/v3/example-search/board.json --board research=runs/v3/example-research/board.json --base site/webbench.json --out site/webbench.json --webrouter-version 0.19.0 --tool-router-version 0.1.1 --data-driven-router-version 0.3.0 --run-date 2026-12-14
```

A `--board` may also be a judged run folder. The command then boards it itself, over only the prompt ids in `--ids`
(a CSV with an `id` column; a `tool` column picks each tool's) in the run's test split, and only the configs with a
`site` entry, so they are tiered among themselves and the tool's `n` is the site's. It makes no vendor or judge call.

```bash
uv run webench site export --board search=runs/v3/example-search --board research=runs/v3/example-research --ids site/ids.csv --base site/webbench.json --out site/webbench.json --webrouter-version 0.19.0 --tool-router-version 0.1.1 --data-driven-router-version 0.3.0 --run-date 2026-12-14
```

## What it writes

| Part of the file | Where it comes from |
|---|---|
| a tool given a `--board` | that board's rows, one per vendor config with a `site` entry in `vendor_configs.toml` |
| that tool's `judge` | the board's scorer version |
| every other tool | copied from `--base` as it is, its `judge` included |
| `dataset`, `judge`, `effort`, `metrics` and every other top-level field | copied from `--base` |
| `frozen_at` | `--run-date`, at 00:00 UTC |
| `release` | the three router versions, the run date and the boards' scorer version |

A row's fields, from the board's `VendorConfigResult`:

| Site field | Board field |
|---|---|
| `name`, `label`, `params`, `provider`, `effort` | the config's vendor and tier, and its `site` entry |
| `n_requests`, `n_scored`, `n_judged` | `n_asked`, `n_answered`, `n_answered - n_unscored` |
| `quality` | `quality_scored`: the mean over judged answers |
| `coverage`, `success_rate`, `latency` | the same fields; latency to 0.01 s |
| `cost` | `cost_per_query_usd`, the vendor's call only, to 4 significant figures; none gives `cost_source` `unknown` |
| `cost_source` | `measured` when every call's cost was the vendor's own (`reported`, `reconciled`), else `list price` |
| `tier` | `tier_both_scored`, renumbered from 1 over the rows shown |

The tool's `n` is the board's prompt count for it. Rows already in `--base` keep their order; new ones follow in
the board's order.

The top-level `judge` is the judge of the page's other results and of each tool that names none. An export made before
tools named their judge has a `release` and no tool `judge`: give a `--board` for every tool that export wrote, or its
scores are credited to the top-level judge.

## What it never writes

Only numbers over a whole vendor config reach the file. A subset board's `prompt_ids`, the comparisons, and any
question, answer or per-prompt value stay out.

## Rows left off

The command prints each row it leaves off, with the reason:

- the config has no `site` entry in `vendor_configs.toml`;
- its hash isn't in `vendor_configs.toml`: its params changed since the run;
- it has no judged answers, success rate, latency or tier;
- its median latency rounds to 0, or its cost is 0: the site shows only positive values;
- it is a row of the base file that webench can't write, and another judge scored it (see below).

A row left off a board.json must be untiered: a tiered one set the shown rows' tiers, so the command refuses it.
Give the run folder instead, which boards only the configs the site shows.

## Rows kept as they are

A row of the base file that no config with a `site` entry names, such as a vendor's own agent API that webench
doesn't run, is copied unchanged, tier included, and printed as `kept <tool> <name>`. That holds only when the
board's judge scored it too: the base tool's `judge` (else the top-level one) must be the board's scorer version,
character for character. If the top-level `judge` is a display name for that same judge, set the tool's `judge` to the
scorer version before the first export. Scores from different judges don't compare, so a row another judge scored is
left off and printed with both judges' names. To show it again, score its answers with the new judge, compute its row
and tier with the board's others, and put the row in the base file under a tool whose `judge` is that judge.

## When it refuses

It exits 2 and writes nothing for: a `--board` that isn't `tool=path`, or names a tool twice; a board of an older
schema (run `webench board` again); a board without the tool it was given for; a run folder without `--ids`; boards judged by different scorer
versions; a base whose `schema_version` isn't 3, or that doesn't show the tool; a board with more prompts than the
site's `n` for that tool (give the run folder and `--ids`); a tiered row the site can't show; a tool left with no row.

## The same bytes

The output depends only on the boards, the base, `vendor_configs.toml` and the flags: there is no clock. Keys keep
the base's order, so a diff shows only changed values. A second run with the same inputs says `unchanged` and
writes nothing; exporting over its own output gives the same bytes.
