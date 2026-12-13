.PHONY: setup seed doctor test lint typecheck

setup:
	uv sync --extra dev

seed:
	uv run aria seed

doctor:
	uv run aria doctor

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src
