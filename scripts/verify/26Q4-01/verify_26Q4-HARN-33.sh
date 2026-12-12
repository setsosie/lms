#!/bin/bash
# Verification for 26Q4-HARN-33: A statement covered in part stays open, and the next group extends it
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-33.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
#
# The card ships in two parts. Sections 1-3 check part 1: the PARTIAL status,
# the closure decision, the offer cap and withdrawal. Section 4 checks part 2:
# the brief for a partly covered statement, and the run summary.
set -e

# 1. The status, its ordering and its cap
grep -q 'PARTIAL = "partial"' lms/dependency.py
grep -q "^PARTIAL_OFFER_CAP = 3" lms/dependency.py
grep -q "def mark_partial" lms/dependency.py
grep -q "def mark_partial" lms/goals.py

# 2. One closure decision, made after the coverage read on all three paths
grep -q "def _close_or_partial" lms/society.py
test "$(grep -c "self._close_or_partial(" lms/society.py)" -eq 4
test "$(grep -c "self.goal.mark_formalized(artifact.stacks_tag" lms/society.py)" -eq 0

# 3. Tests pass
test -f tests/test_partial_status.py
uv run pytest tests/test_partial_status.py tests/test_statement_coverage.py tests/test_goal_reopens_tags.py -q

# 4. Part 2: a group given a partly covered statement is told what to extend,
#    and the run summary lists those statements
grep -q "def _partial_brief" lms/society.py
grep -q "brief = self._partial_brief(assignment.task_tag)" lms/society.py
test "$(grep -c "print_partial_summary(society.goal, society.library)" lms/run.py)" -eq 2
grep -q "def test_partial_brief" tests/test_partial_status.py
grep -q "def test_summary_lists_partial" tests/test_partial_status.py

# 5. Code quality
uv run ruff check lms/dependency.py lms/goals.py lms/society.py lms/run.py tests/test_partial_status.py
uv run ruff format --check lms/dependency.py lms/goals.py lms/society.py lms/run.py tests/test_partial_status.py
uv run mypy lms/dependency.py lms/goals.py lms/society.py lms/run.py

echo "26Q4-HARN-33: verification passed"
