#!/bin/bash
# Verification for 26Q4-HARN-34: The goal preamble names modules and declarations that exist
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-34.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. The wildcard example is gone from the goals and the extractor
# (`set -e` ignores a command negated with `!`, so the match has to exit by itself.)
if grep -q "FiberedCategory\.\*" goals/stacks_kernel_track_a.json goals/stacks_kernel_track_b.json scripts/goals/extract_stacks_goal.py; then
    echo "FAIL: FiberedCategory.* is still named"
    exit 1
fi

# 2. Tests pass (the Lean-marked one skips without a Mathlib build)
test -f tests/test_goal_preamble.py
uv run pytest tests/test_goal_preamble.py -v --tb=short

# 3. Code quality
uv run ruff check scripts/goals/extract_stacks_goal.py tests/test_goal_preamble.py

echo "26Q4-HARN-34: verification passed"
