#!/bin/bash
# Verification for 26Q4-HARN-19: The merged foundation means what each artifact verified alone
# Run: bash scripts/verify/26Q4-01/verify_26Q4-HARN-19.sh
#
# This script checks that the work landed. It is NOT a test suite.
#   Do:    test -f / grep -q / uv run pytest <file> / ruff / mypy / one-line import smoke
#   Don't: inline assertions, python heredocs, pass/fail counters, threshold math
# Behavior is proven in tests/ (CI runs it every commit) — call pytest on it from here.
set -e

grep -q "def shared_universes_to_bind" lms/foundation.py
grep -q "class TestMergedMeaning" tests/test_lean_real.py

uv run pytest tests/test_foundation_universes.py tests/test_verify_universes.py \
    tests/test_foundation_preamble.py tests/test_seed.py -q
# Without a toolchain the real-Lean fixtures skip, and a skip is not a pass here.
out=$(uv run pytest tests/test_lean_real.py -k "MergedMeaning or FoundationUniverses" -q -rs)
echo "$out"
if grep -q "skipped" <<<"$out"; then
    echo "26Q4-HARN-19: the real-Lean fixtures skipped; run where Lean is installed"
    exit 1
fi

echo "26Q4-HARN-19: verification passed"
