# Changelog

Each version is the data release the package ships.

## [Unreleased]

### Added

- `optimize_for` (`balanced`, `cost`, `speed`, `quality`): the router's goal, beside the older `prefer`, which keeps
  working. Given both, `optimize_for` wins. A request that carries its own is ordered by that.
- A method table's rows may carry `arrivals_s`: the seconds by which each twentieth of the benchmark's questions was
  answered. A method whose rows have them is ordered by the quality that arrives within the call's time limit: the
  cheapest within 2 points of the best (5 for `cost`; the fastest within 5 for `speed`; the best itself for
  `quality`), and a cost budget only limits. Rows without them are ordered as before, so this data release's picks
  don't change.

## [0.2.0]

### Added

- First release as its own package: the data-driven router from webrouter, data release 0.2.0, as a webrouter
  router plugin (`webrouter.routers` entry point `data-driven`) with no runtime dependencies.
