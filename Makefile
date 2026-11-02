build:
	uv sync

lint: build
	uv run codespell
	uv run ruff check --select I --fix
	uv run ruff check --fix
	uv run ruff format
