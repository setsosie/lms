#!/bin/bash
# Verification for 26Q4-HARN-15: Name search can't read N0 without checking the statement
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-15.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

grep -A3 "def from_lean" lms/novelty/mathlib_search.py | grep -q "parse_declaration(strip_comments(lean_code))"
grep -q "a semantic, name or" docs/runbooks/2026-10-08-box-restore.md
grep -q "A semantic, name" data/novelty_control/README.md
uv run pytest tests/test_novelty.py -q
uv run ruff check lms/novelty tests/test_novelty.py
uv run mypy lms/

echo "26Q4-HARN-15: verification passed"
