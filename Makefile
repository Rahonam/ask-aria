.PHONY: setup seed ingest doctor api frontend eval traces ci test lint typecheck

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

eval:
	uv run aria eval --mode subsystem --min-score 1.0

traces:
	uv run aria traces --stats

ci: lint typecheck test eval

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

typecheck:
	uv run mypy src
