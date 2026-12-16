.PHONY: setup seed ingest doctor test lint typecheck

setup:
	uv sync --extra dev

seed:
	uv run aria seed

ingest:
	uv run aria ingest

doctor:
	uv run aria doctor

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src
