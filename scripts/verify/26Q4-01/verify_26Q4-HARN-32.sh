#!/bin/bash
# Verification for 26Q4-HARN-32: A verified artifact is read against its statement, part by part
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-32.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
#
# The card ships in two parts. Sections 1-4 check part 1, the coverage read.
# Section 5 checks part 2, the review that knows the foundation.
set -e

# 1. Files exist
test -f lms/coverage.py
test -f tests/test_statement_coverage.py
test -f tests/fixtures/q4_003t_artifact.json

# 2. The split, the reply parser and the prompt
grep -q "^def statement_parts" lms/coverage.py
grep -q "^def parse_coverage_reply" lms/coverage.py
grep -q '"coverage_review": COVERAGE_REVIEW_PROMPT_V1' lms/prompts.py

# 3. The read is made after a verify, stored, saved and summarized
grep -q "async def read_coverage" lms/agent.py
test "$(grep -c "await self._read_coverage(" lms/society.py)" -eq 2
grep -q '"coverage": self.coverage' lms/artifacts.py
grep -q "print_coverage_summary(society.library.get_verified())" lms/run.py

# 4. Tests pass
uv run pytest tests/test_statement_coverage.py -q

# 5. Part 2: the reviewer is told what the foundation holds, a rewrite that
#    drops its import is not adopted, and reads can be compared with D4
grep -q '"review_user": REVIEW_USER_PROMPT_V1_2' lms/prompts.py
grep -q "^REVIEW_USER_PROMPT_V1_1 = " lms/prompts.py
grep -q "foundation_context=self.foundation.get_context_for_agent()" lms/society.py
grep -q "def _adopted_rewrite" lms/society.py
test -f scripts/coverage_agreement.py
uv run pytest tests/test_coverage_agreement.py -q

# 6. Code quality
uv run ruff check lms/coverage.py lms/agent.py lms/society.py lms/run.py scripts/coverage_agreement.py tests/test_statement_coverage.py tests/test_coverage_agreement.py
uv run mypy lms/coverage.py lms/agent.py lms/society.py lms/artifacts.py lms/run.py

echo "26Q4-HARN-32: verification passed"
