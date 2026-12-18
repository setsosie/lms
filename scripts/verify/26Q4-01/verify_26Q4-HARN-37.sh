#!/bin/bash
# Verification for 26Q4-HARN-37: Tighten the goal's given and withheld tags after HARN-36's review
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-37.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. The stale texts read true (a bare `! grep` never fails a `set -e` script)
if grep -q 'only `@\[stacks\]` attribute' scripts/goals/extract_stacks_goal.py; then echo "stale extractor comment"; exit 1; fi
if grep -q 'Mathlib gives 02XK, which takes it out' tests/test_goal_files.py; then echo "stale test comment"; exit 1; fi
if grep -vE '^\||^```|^    ' goals/README.md | grep -qE '^.{81,}$'; then echo "goals/README.md: prose line over 80"; exit 1; fi

# 2. Tests pass
uv run pytest tests/test_goal_mathlib_tags.py tests/test_arms.py tests/test_goal_files.py -v --tb=short

# 3. Code quality
uv run ruff check lms/ tests/ scripts/goals/
uv run mypy lms/

echo "26Q4-HARN-37: verification passed"
