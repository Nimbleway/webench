# webrouter-v2

The WebRouter V2 question sets behind webench.net, as they were run (2026-11).

## How the questions were made

The question builder (now `question_generation/`) reads public feeds of things that changed on the
web in the days before the run: press releases, city business registries, preprint servers, weather reports, product
recalls, software releases, small-web sites and others (`source_feed` names the feed, `source_url` the page). Two
LLM writer families turn each change into a question (`writer_model`), a no-web check drops questions a model can
answer without searching (`noweb_correct`), and a checker from the other family reviews each one. Questions are
deduped against the V1 set.

## Behind webench.net

The question files are not in this repo. They are two datasets in S3, each a folder with a `manifest.toml` that pins
every file by `sha256`, and `webench` reads them as a `--suite`:

| Dataset | Files | Tool | Questions |
|---|---|---|---|
| `v2-research` | `scale_r21.questions.jsonl`, `scale_r22.questions.jsonl` | research | 136 + 82 = 218 |
| `v2-search` | `scale_s21.questions.jsonl`, `scale_s22.questions.jsonl` | search | 159 + 30 = 189 |

Each also holds the chart ids (`top150_*_ids.txt`: 131 research, 129 search, the questions where effort tiers separate
most, every id in the scale sets) and `top100_ids_2026-11-22.csv`.

```sh
uv run webench run search --suite s3://<bucket>/<prefix>/v2-search --limit 5 --dry-run
```

See the README's "Datasets outside the repo" for the cache and the manifest check.

## Pilot only (not on the site)

`pilot/search_e2e.questions.jsonl` (379) and `pilot/research_e2e.questions.jsonl` (600) are the earlier end-to-end
checks. They share no ids with the scale sets. Not part of the public repo (`export-ignore`).

## Validation sets (not on the site)

`validation/` holds `lift_mix` (188) and `confirm_mix` (100), the sets WebRouter 0.2.0 was developed and confirmed
on. Not reviewed for personal data yet, so not part of the public repo (`export-ignore`). See `validation/README.md`.

## Columns

`id`, `tool`, `query`, `category`, `freshness`, `difficulty`, `reference_date`, `source_url`, `event_date`,
`source_feed`, `method`, `style_source`, `style_exemplar_ids`, `recipe`, `lever`, `why_challenging`,
`noweb_correct`, `smart`, `writer_model`, `moved_from`, `moved_why`, and `split` (`pick` or `test`).

There are **no reference answers**. The judge scores answers against the live web.

## Answers and scores

The runs behind webench.net's current scores are not in git (about 130 MB). They were made with an earlier
implementation and judge that are not open source, so numbers from this repo aren't directly comparable with them.

## Personal data

Reviewed on 2026-11-25. Rows that name private people or residential addresses, and the rows that review
left as borderline, are not in the datasets. The questions are kept out of git until a second review of the rows
built from personnel and business-registry feeds is done.

## License

The published questions and their metadata: [Apache License 2.0](../../LICENSE), like the code. The license doesn't
cover the pages in `source_url` or any other linked page; those stay under their owners' terms.
