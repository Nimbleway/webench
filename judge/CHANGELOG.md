# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

- A finding or summary that rests on a blocked page is also withheld when its evidence field holds no link (`n/a`), when other text touches the link (`1.https://`, `**`, `。`) and when its slashes are escaped (`https:\/\/`). Plain words that look like hosts, such as `Node.js`, no longer make the finding count. Scores can change by it, so the release number is now 1.0.1.
- **Breaking:** LiteLLM is an optional extra. `bedrock:` and LiteLLM models need `web-evals[litellm]`; `valar:` models
  need only `web-evals`. A LiteLLM version outside that extra's range is refused.
- An evidence provider that says it could not open a page raises `PageNotOpened` with its reason, instead of returning the page as one without text. `web-evals-v1.0` tells its fact-checker the same as before.
- A fatal provider error ends an answer's scoring at once instead of after its slower dimensions.
- A model reply with a raw control character inside a string is read instead of failing the answer.
- `web_calls_cost_usd` gives what a fact-check's web calls cost (`Evidence.tool_calls`), at the list prices or yours.
- Parallel's searches have a list price, so `--max-cost-usd` works with Parallel without a prices file.
- Initial version.
