# webrouter-data-driven

webrouter's data-driven router, published to PyPI as `webrouter-data-driven`. Read [README.md](README.md) first.

- The runtime (`src/webrouter_data_driven/`) imports the standard library only. Never import `web_router`,
  pydantic or anything else there: webench depends on webrouter, and webrouter depends on this package, so a
  runtime import would make a cycle. `tests/test_plugin.py` checks it.
- webrouter is a development dependency, pinned to a commit in `pyproject.toml`. Tests and `scripts/` may import it.
- Any change to how the router decides must keep `tests/test_equivalence.py` passing until webrouter drops its own
  copy of the router; after that, the golden tests hold the behaviour.
- The package version equals the data release's version. Change both with `make release`, never by hand, and add
  a `CHANGELOG.md` section for each.
- Run `make check` (or `./scripts/check.sh webrouter_data_driven` from the repo root) before every pull request.
