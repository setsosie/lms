#!/bin/bash
# Verification for 26Q4-HARN-35: A repair sees the whole Lean error, without the temp-file path
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-35.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. The formatter exists, and no agent prompt cuts an error at 500 characters any more
test -f lms/lean/errors.py
# (`set -e` ignores a command negated with `!`, so the match has to exit by itself.)
if grep -n "error\[:500\]" lms/agent.py lms/working_group.py; then
    echo "FAIL: an agent prompt still cuts the error at 500 characters"
    exit 1
fi

# 2. Tests pass
uv run pytest tests/test_lean_error_format.py -v --tb=short

# 3. Code quality
uv run ruff check lms/lean/errors.py lms/agent.py lms/working_group.py tests/test_lean_error_format.py
uv run mypy lms/

echo "26Q4-HARN-35: verification passed"
