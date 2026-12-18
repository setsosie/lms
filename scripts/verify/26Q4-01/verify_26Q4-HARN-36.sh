#!/bin/bash
# Verification for 26Q4-HARN-36: The scheduler stops offering 02XK, which Mathlib has, and 0040, which never verifies
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-36.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. Track B's goal names 02XK as given by Mathlib and withholds 0040
grep -q '"mathlib_tags"' goals/stacks_kernel_track_b.json
grep -q '"withheld_tags"' goals/stacks_kernel_track_b.json

# 2. Tests pass
test -f tests/test_goal_mathlib_tags.py
uv run pytest tests/test_goal_mathlib_tags.py tests/test_dependency.py -v --tb=short

# 3. Code quality
uv run ruff check lms/goals.py lms/dependency.py lms/society.py tests/test_goal_mathlib_tags.py tests/test_dependency.py
uv run mypy lms/

echo "26Q4-HARN-36: verification passed"
