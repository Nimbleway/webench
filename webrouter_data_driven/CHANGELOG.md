# Changelog

Each version is the data release the package ships.

## [Unreleased]

### Added

- `optimize_for` (`balanced`, `cost`, `speed`, `quality`): the router's goal, beside the older `prefer`, which keeps
  working. Given both, `optimize_for` wins. A request that carries its own is ordered by that.

### Changed

- A cost budget only limits. A call with one now runs the same backend and tier as a call without, as long as it
  fits, where it used to run the best one the budget covered: research at up to $0.50 in place of $0.025. A call that
  prefers `accurate` (`optimize_for="quality"`) still does.
- A cost budget no longer drops Jina from page reads. Jina bills by the page's length and has no list price, so any
  budget moved the read to another backend, often a dearer one. A budget now holds each page to $0.002, well above the
  mean. A very long page can still cost more.

## [0.2.0]

### Added

- First release as its own package: the data-driven router from webrouter, data release 0.2.0, as a webrouter
  router plugin (`webrouter.routers` entry point `data-driven`) with no runtime dependencies.
