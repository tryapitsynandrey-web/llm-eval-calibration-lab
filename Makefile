.PHONY: lint test test-slow test-data demo report

lint:
	uv run ruff check .
	uv run ruff format --check .
	uv run pyright

test:
	uv run pytest

test-slow:
	uv run pytest -m slow

test-data:
	uv run pytest -m data

demo:
	uv run evallens demo

report:
	uv run evallens report
