# Changelog

Each version is the data release the package ships.

## [Unreleased]

### Added

- `optimize_for` (`balanced`, `cost`, `speed`, `quality`): the router's goal, beside the older `prefer`, which keeps
  working. Given both, `optimize_for` wins. A request that carries its own is ordered by that.

### Fixed

- A research or browse call with a cost budget keeps its method when none of the backends it can use has a row in the
  method table. It ran search (or extract) instead, as if those backends cost more than half the budget.

## [0.2.0]

### Added

- First release as its own package: the data-driven router from webrouter, data release 0.2.0, as a webrouter
  router plugin (`webrouter.routers` entry point `data-driven`) with no runtime dependencies.
