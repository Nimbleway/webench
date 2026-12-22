# data_sets

Pinned question sets that `webench` reads, and the suites that group them (`suites/`).
More datasets will be added here over time.

## Layout

One folder per dataset:

```
data_sets/<name>/
  *.toml            # one manifest per data file: name, description, source, sha256, tools, license, [fields] if a guess is wrong
  questions.jsonl   # the data file the manifest's `source` names, copied as-is
  README.md         # where the file came from (repo, branch, commit, path), row count, categories, tools, columns
```

`source` is a path relative to the manifest, and `sha256` pins the exact bytes. A suite in `suites/` lists the
manifests a run uses. Check that every suite loads and its files still match their sha256 with:

```sh
uv run webench datasets
```

## Rules

- **No personal data.** Rows must not name private individuals or carry emails, phone numbers or personal-site
  handles. Review a file before it is committed here; a raw generator output is not committed until it has been
  reviewed.
- Pin each file to its origin (repo, branch, commit, path) in the dataset's README.
- Say in the README whether the set has reference answers.
- Give each manifest a `license`. The V2 sets behind webench.net are Apache-2.0, like the code in this
  repo. The license covers the questions and their metadata, never the web pages a row links to.

## Datasets

| Folder | Status |
|---|---|
| [`webrouter-v2/`](webrouter-v2/README.md) | V2 scale sets behind webench.net (407, Apache-2.0): a dataset in S3, not files here |
| [`public-use-cases/`](public-use-cases/README.md) | Finance and GTM use-case jobs from Public-benchmarks (50, Apache-2.0), with labels |
