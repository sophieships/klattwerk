.PHONY: sync test test-serial lint serve demo

sync:
	uv sync

test:
	uv run pytest -q -n auto

test-serial:
	uv run pytest -q

lint:
	uv run ruff check src tests

serve:
	uv run klattwerk serve

demo:
	uv run klattwerk demo -o demos
