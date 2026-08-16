#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
set +e
uv run --extra dev pytest -m integration
status=$?
set -e
if [ "$status" -eq 5 ]; then
  echo "No integration tests are marked yet."
  exit 0
fi
exit "$status"
