# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- `exp-web-evals-joined`, an experimental judge version to choose with `--judge-version`: `web-evals-v1.0` whose fact-checker lists the claims to check first, can search whole pages, and is told when a page couldn't be opened or when every checked citation was withheld. The default is still `web-evals-v1.0`.
- A judge version can have the fact-checker list the claims it will check before its first web call (`evidence.claim_list_prompt`); a listed claim its report leaves out is unverifiable. `web-evals-v1.0` doesn't use it.
- A judge version can have the fact-checker list the claims it will check before its first web call (`evidence.claim_list_prompt`); a listed claim that its report leaves out, or gives other words under the same id, is unverifiable. `web-evals-v1.0` doesn't use it.
- A judge version that reads whole pages can offer its fact-checker `find_in_page`, which searches all of a page for a value, name or phrase and shows the passages that hold it, else the closest ones. Its price counts as a page read. `web-evals-v1.0` doesn't offer it.
- A judge version can read whole pages (`budgets.whole_page_chars`): each page is read once per answer, `fetch_page` says how much of it is shown, a page that couldn't be opened is no evidence, and the evidence report lists every page read. `web-evals-v1.0` doesn't use it.
- **Breaking:** LiteLLM is an optional extra. `bedrock:` and LiteLLM models need `web-evals[litellm]`; `valar:` models
  need only `web-evals`. A LiteLLM version outside that extra's range is refused.
- An evidence provider that says it could not open a page raises `PageNotOpened` with its reason, instead of returning the page as one without text. `web-evals-v1.0` tells its fact-checker the same as before.
- A fatal provider error ends an answer's scoring at once instead of after its slower dimensions.
- A model reply with a raw control character inside a string is read instead of failing the answer.
- `web_calls_cost_usd` gives what a fact-check's web calls cost (`Evidence.tool_calls`), at the list prices or yours.
- Parallel's searches have a list price, so `--max-cost-usd` works with Parallel without a prices file.
- Initial version.
