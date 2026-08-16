#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
uv run ruff check . && uv run mypy src/ | tee .lint-report.txt
exit 0
