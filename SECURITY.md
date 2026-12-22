# Security

## Reporting a vulnerability

Please do **not** open a public GitHub issue for security problems. Report it privately through a
GitHub security advisory on this repository, or email <support@nimbleway.com>. We aim to acknowledge a
report within three business days and to keep you updated until it is fixed.

## Supported versions

Fixes land on `main`. There are no maintained releases or branches besides it.

## Credentials

The tools read model and search keys from the environment or a `.env` file. These list the names:

- [`.env.example`](.env.example) at the repo root: the vendors, the answer writer, the judge, and question
  generation's model keys;
- [`judge/.env.example`](judge/.env.example): the judge's keys, when you run `judge/` on its own.

`question_generation/` has no `.env.example` of its own; its README lists its keys.

**Rule for contributors:** code here must never log, print or store a key value, nor put one in a run folder, an
error message or a URL. Setup checks report key names and set / missing / rejected only. Review new code for it: not
every tool has been audited against this rule.

## Where your data goes

These are all the places the code here sends data:

- **Search and research vendors** (`webench run`): the questions, to each vendor config you run (the vendors in
  [`vendor_configs.toml`](vendor_configs.toml) that have a key).
- **The answer writer** (`webench run search`): the question and each search vendor's results, to the model in
  `[answer_writer]` in [`vendor_configs.toml`](vendor_configs.toml) (Anthropic by default).
- **The judge** (`webench judge`): the question, the answer and its citations, to the judge model (through Valar by
  default); and the verifier's search queries and page URLs to its evidence providers: Nimble, Exa and Parallel.
- **The judge checks** (`webench judge-check`): `pairwise` sends the question, a vendor's low-tier and high-tier
  answers and the judge's notes on each to the comparer model (`--model`, OpenAI by default); `closed-book` sends
  each question to its model (`--model`, Anthropic by default). `planted-errors` and `closed-book` also judge
  answers, so they send what the judge sends.
- **Question generation** (`question_generation/`): fetches public feeds and the pages they link to, and sends those
  pages and the draft questions to its model providers, Anthropic and OpenAI.

Each vendor's own terms and privacy policy apply to what it receives.
