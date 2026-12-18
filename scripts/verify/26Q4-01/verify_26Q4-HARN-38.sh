#!/bin/bash
# Verification for 26Q4-HARN-38: Progress leaves out withheld tags, and the repair-error tests pin the second error
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-38.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. Every prompt that shows a failed verification goes through the formatter
#    (a bare `! grep` never fails a `set -e` script)
if [ "$(grep -c 'format_lean_error(' lms/agent.py)" -lt 2 ]; then echo "agent.py: a feedback message skips format_lean_error"; exit 1; fi
if ! grep -q 'format_lean_error(' lms/working_group.py; then echo "working_group.py: the repair prompt skips format_lean_error"; exit 1; fi
if grep -qE 'error\[:[0-9]+\]' lms/agent.py lms/working_group.py; then echo "a raw error slice is back in a prompt"; exit 1; fi

# 2. The behaviour: progress counts, track B's 37, the second error's text
uv run pytest tests/test_goal_mathlib_tags.py tests/test_lean_error_format.py tests/test_goal_files.py -q

# 3. Lint and types
uv run ruff check lms/ tests/
uv run mypy lms/

echo "26Q4-HARN-38: verification passed"
