# Changelog

Each version is the data release the package ships.

## [0.2.1]

The data files are those of 0.2.0.

### Added

- `optimize_for` (`balanced`, `cost`, `speed`, `quality`): the router's goal, beside the older `prefer`, which keeps
  working. Given both, `optimize_for` wins. A request that carries its own is ordered by that.

### Fixed

- With `browse` on, a request that names no URL runs search. Before, each one started a research run, short lookups
  too. The search-or-research model can still pick research for it, as for any search. With `browse` off, the default,
  nothing changes.
- Search and browse run only a vendor and mode that was measured. An unmeasured candidate with the same vendor and mode
  could run instead.
- A budget, a pinned tool or a `measured` flag of the wrong type raises `WireError` when the request is read, not a
  `TypeError` while deciding.

## [0.2.0]

### Added

- First release as its own package: the data-driven router from webrouter, data release 0.2.0, as a webrouter
  router plugin (`webrouter.routers` entry point `data-driven`) with no runtime dependencies.
