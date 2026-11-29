#!/bin/bash
# Verification for 26Q4-HARN-12: Committee prompts come from the registry, so overrides and recorded versions are true
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-12.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

# 1. Behaviour: text unchanged from the running constants, overrides reach
#    every committee call, clearing restores the base
uv run pytest tests/test_committee_prompts.py tests/test_prompt_overrides.py \
  tests/test_working_group.py tests/test_planning.py -q

# 2. The constants are gone and the prompts are read from the registry at call time
! grep -rn '_SYSTEM_PROMPT = ' lms/working_group.py lms/planning.py || exit 1
grep -q 'get_prompt("chair_system").content' lms/working_group.py
grep -q 'get_prompt("researcher_system").content' lms/working_group.py
grep -q 'get_prompt("scribe_system").content' lms/working_group.py
grep -q 'get_prompt("planning_chair_system").content' lms/planning.py
grep -q 'get_prompt("planning_member_system").content' lms/planning.py

# 3. Quality
uv run ruff check lms/prompts.py lms/working_group.py lms/planning.py tests/test_committee_prompts.py
uv run mypy lms/

echo "26Q4-HARN-12: verification passed"
