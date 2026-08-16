#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
git diff --check > .claude-review.md 2>&1 || true
exit 0
