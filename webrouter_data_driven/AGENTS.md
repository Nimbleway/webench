# webrouter-data-driven

webrouter's data-driven router, published to PyPI as `webrouter-data-driven`. Read [README.md](README.md) first.

- The runtime (`src/webrouter_data_driven/`) imports the standard library only. Never import `web_router`,
  pydantic or anything else there: webench depends on webrouter, and webrouter depends on this package, so a
  runtime import would make a cycle. `tests/test_plugin.py` checks it.
- webrouter is a development dependency, pinned to a commit in `pyproject.toml`. Tests and `scripts/` may import it.
- `tests/test_equivalence.py` compares the router with the copy webrouter shipped at the pinned commit; webrouter has
  since dropped it. A change to how the router decides must keep the test passing: name an intended difference there,
  as narrowly as it can be told apart. Both routers read this package's data files there, so a data release alone
  never fails it. The golden tests hold the features, tables and models.
- The package version equals the data release's version. Change both with `make release`, `make import-candidate`, or
  `make code-release` when only the code changed; never by hand. The last two write the version's `CHANGELOG.md`
  section from `[Unreleased]`; after `make release`, add one by hand.
- Run `make check` (or `./scripts/check.sh webrouter_data_driven` from the repo root) before every pull request.
