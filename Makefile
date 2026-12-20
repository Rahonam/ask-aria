.PHONY: setup seed ingest doctor api frontend test lint typecheck

setup:
	uv sync --extra dev

seed:
	uv run aria seed

ingest:
	uv run aria ingest

doctor:
	uv run aria doctor

api:
	uv run aria serve --host 127.0.0.1 --port 8000 --reload

frontend:
	cd frontend && npm run dev

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src
