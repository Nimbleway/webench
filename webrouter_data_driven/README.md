# webrouter-data-driven

The data-driven router for [webrouter](https://github.com/Nimbleway/webrouter), as a router plugin. It picks the
method (search, extract, answer, research, browse) and orders the backends for a request from tables measured on
this repository's benchmark runs. The router is pure standard-library Python: installing it pulls in nothing else,
and it never imports webrouter.

```bash
pip install webrouter webrouter-data-driven
```

`optimize_for` needs a release after 0.2.0. On 0.2.0, use `prefer` (`{"prefer": "cheap"}`).

```python
from web_router import WebRouter

with WebRouter(router="data-driven", router_config={"optimize_for": "cost"}) as router:
    print(router.plan("compare EV battery chemistries in depth"))
```

webrouter finds the router through the `webrouter.routers` entry point `data-driven` and builds it as
`DataDrivenRouter(**router_config)`. The config takes `optimize_for` (`"balanced"`, `"cost"`,
`"speed"` or `"quality"`) and `browse` (whether a request that needs a browser goes to `browse`). The older
`prefer` (`"cheap"`, `"fast"`, `"accurate"` or none) still works; given both, `optimize_for` wins. A request that carries its own `optimize_for` is ordered by that
instead of the router's.

## What it answers

The plugin speaks webrouter's router wire format (schema 1):

- `route(request: dict) -> dict` takes the request webrouter sends (prompt, candidates, URLs, budget, pinned
  method, preference, the call's own `optimize_for`) and returns the decision: the methods to run, the backends to try in order, and why.
- `describe() -> dict` names the release version, the backend modes it wants to be shown (`extra_modes`) and the
  measured cost of each method, backend and mode (`measured_costs`), which webrouter prices with under a budget.
  It routes every method (`route_tools=[]`) and does not take over mode choice (`route_modes=false`).

A decision takes well under a millisecond, inside the contract's default timeout, so it declares no `timeout_s`.

## A release's first choice

The router orders the backends of a method by the quality, cost and time in `data/method_table.json`. A release can also
name one arm (a backend at one effort) to try first for a method, for example after a test showed that it gives better
answers:

```json
{"measured": "...", "rows": ["..."], "first": {"search": "you.search@base"}}
```

- **When it goes first:** the call has no cost budget, and it asks for `quality`, for `balanced` or for nothing. For
  search and browse the other arms follow in the order they have without it. For research and extract the named arm also
  sets the effort, so only the backends measured at that effort follow.
- **When it changes nothing:** the call asks for `cost` or `speed`, or has a cost budget. The same when the arm can't
  run in that call: webrouter didn't offer it, or its measured time is above the call's time limit.
- **Who gets it:** every call webrouter orders with this router. webrouter itself doesn't read `first`.
- **What is refused:** a method the table can't have, an arm without a row, or an arm of another method. The release
  then doesn't load.

Version 0.2.0 and older ignore `first`.

## Versions

The package version is the version of the data release it ships (`src/webrouter_data_driven/data/manifest.json`),
and a test keeps the two equal. A new release is cut in three steps:

1. Import the delivery: `make release SOURCE=<delivered folder> VERSION=0.3.0 [LOOKUP=<lookup table>] [METHODS=<method table>]`.
   It checks every table, replays the golden prompts against the new model and writes the release files, the
   golden file and the new package version only when all of them agree.

   A candidate that `webench release run` built and validated is imported instead with
   `make import-candidate CANDIDATE=<run folder>/candidate [VERSION=0.3.0]`. webench trained it with this
   package's features, so there is no training code to replay: the golden file is rebuilt from the new files. The
   version defaults to the next patch above the shipped release, and the `CHANGELOG.md` section is written too, with
   what was under `[Unreleased]`.
2. After `make release`, turn `[Unreleased]` in `CHANGELOG.md` into the version's section and add the data release to
   it; `make import-candidate` has done this. Open a pull request and merge it.
3. Tag the merge commit `ddrm-v0.3.0` and push the tag. The release workflow
   (`.github/workflows/ddrm-release.yml`) checks the package and publishes it to PyPI. webrouter then moves
   its `webrouter-data-driven==` pin to the new version in a pull request of its own.

## Development

```bash
make sync     # the package, plus webrouter at its plugin-contract commit on main, for the tests
make check    # ruff, mypy (strict) and the tests
make build    # sdist and wheel into dist/
```

The tests run offline. Besides the router's own tests, they run webrouter's plugin contract kit
(`check_router_plugin`) and an equivalence check: over every golden prompt and four configs, the plugin's decisions,
measured costs and extra modes must equal those of the data-driven router built into webrouter at the pinned
commit, except when an extract or browse has no URL to start from: here search runs and the search-or-research
model decides. webrouter is a development dependency only, pinned in `pyproject.toml`.

| Path | What it is |
|---|---|
| `src/webrouter_data_driven/` | The router: `router.py` (the plugin), `wire.py` (the wire format), the tables and models |
| `src/webrouter_data_driven/data/` | The data release: manifest, tool, method, provider and stage-two tables |
| `scripts/` | Offline tools: `import_release.py` (`make release`), `import_candidate.py` (`make import-candidate`) and their checks |
| `tests/` | The router's tests, the contract kit, the equivalence check and the golden prompts (`tests/data/`) |
