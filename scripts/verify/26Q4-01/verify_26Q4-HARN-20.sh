#!/bin/bash
# Verification for 26Q4-HARN-20: A search that fails reads as unavailable instead of raising
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-20.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. The name grep's failures are caught, and tested
grep -q "except _GREP_FAILURES" lms/novelty/mathlib_search.py
grep -q "def test_a_failed_grep_reads_as_unavailable" tests/test_search_failures.py

# 2. The HTTP backends' failures stay caught
grep -q "except _HTTP_FAILURES" lms/novelty/mathlib_search.py
grep -q "def test_a_failed_request_reads_as_unavailable" tests/test_search_failures.py

# 3. Tests
uv run pytest tests/test_search_failures.py -q

# 4. Quality
uv run ruff check lms/novelty tests/test_search_failures.py
uv run ruff format --check lms/novelty tests/test_search_failures.py
uv run mypy lms/novelty

echo "26Q4-HARN-20: verification passed"
