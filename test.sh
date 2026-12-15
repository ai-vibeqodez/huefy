#!/bin/sh
set -eu

uv sync --frozen --package huefy --package huefy-core --package huefy-bot
uv run --no-sync ruff check src tests
uv run --no-sync mypy
PYTHONPATH=src uv run --no-sync lint-imports
uv run --no-sync pytest
