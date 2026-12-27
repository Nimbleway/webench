.PHONY: help sync lock format lint typecheck test check build release import-candidate code-release clean

help: ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-10s %s\n", $$1, $$2}'

sync: ## Sync deps from uv.lock
	uv sync --locked

lock: ## Re-resolve uv.lock
	uv lock

format: ## Format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Ruff lint and format check
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## Mypy (strict) over the package and its release scripts
	uv run mypy

test: ## Tests, the contract kit and the equivalence check against webrouter (offline, no keys)
	uv run pytest

check: lint typecheck test ## Everything CI runs

build: ## Build the sdist and wheel into dist/
	uv build

release: ## Import a data release and set the package version to it: SOURCE=<delivered folder> VERSION=0.2.0 [LOOKUP=<lookup table>] [METHODS=<method table>]
	uv run python -m scripts.import_release --source "$(SOURCE)" --version "$(VERSION)" $(if $(LOOKUP),--lookup "$(LOOKUP)") $(if $(METHODS),--methods "$(METHODS)")

import-candidate: ## Import a candidate webench built and validated: CANDIDATE=<run>/candidate [VERSION=x.y.z, else the next patch]
	uv run python -m scripts.import_candidate --candidate "$(CANDIDATE)" $(if $(VERSION),--version "$(VERSION)")

code-release: ## Release a change of code alone, with the data files as shipped: [VERSION=x.y.z, else the next patch]
	uv run python -m scripts.code_release $(if $(VERSION),--version "$(VERSION)")

clean: ## Remove build output and caches
	rm -rf dist .pytest_cache .mypy_cache .ruff_cache
