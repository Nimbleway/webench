.PHONY: help install sync lock format lint typecheck test test-live cov check clean

help: ## List targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-18s %s\n", $$1, $$2}'

install: ## Sync deps
	uv sync --all-extras --dev

sync: ## Sync deps from uv.lock
	uv sync --all-extras --dev

lock: ## Re-resolve uv.lock
	uv lock

format: ## Format and auto-fix
	uv run ruff format .
	uv run ruff check --fix .

lint: ## Ruff lint (with the complexity gate) and format check
	uv run ruff check .
	uv run ruff format --check .

typecheck: ## Mypy (strict)
	uv run mypy

test: ## Tests (no network, no keys)
	uv run pytest

test-live: ## Live end-to-end tests: real APIs, your keys, skipped per provider without them (README: Live tests)
	uv run pytest -m live -rs

cov: ## Unit tests with coverage
	uv run pytest --cov --cov-report=term-missing

check: lint typecheck test ## Lint, types and tests (CI runs these: the repo's scripts/check.sh)

clean: ## Remove build and cache output
	rm -rf dist build .pytest_cache .mypy_cache .ruff_cache .coverage coverage.xml
