# Changelog

Each version is the data release the package ships.

## [Unreleased]

### Added

- `optimize_for` (`balanced`, `cost`, `speed`, `quality`): the router's goal, beside the older `prefer`, which keeps
  working. Given both, `optimize_for` wins. A request that carries its own is ordered by that.
- A method table's rows may carry `arrivals_s`: how many seconds each of the benchmark's questions took to
  answer. A method whose rows have them is ordered by the quality that arrives within the call's time limit: the
  cheapest within 3 points of the best (5 for `cost`; the fastest within 5 for `speed`; the best itself for
  `quality`), and a cost budget only limits. Rows without them are ordered as before, so this data release's picks
  don't change.

### Fixed

- A research or browse call with a cost budget counts every backend it can use when it checks that the cheapest takes at
  most half the budget left: one with no row in the method table costs what web-router's price list says. Before, those
  backends counted as too expensive, so the call ran search (or extract) instead. A vendor mode pinned in the chain
  (`browser-use:<mode>`) is now matched to its row.

## [0.2.0]

### Added

- First release as its own package: the data-driven router from webrouter, data release 0.2.0, as a webrouter
  router plugin (`webrouter.routers` entry point `data-driven`) with no runtime dependencies.
