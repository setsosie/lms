# Canonical IndigiGenius research-repo verbs.
# /repo-doctor checks that {test, lint, format, check} exist.
# Project-specific verbs (train, eval, container, ...) live below the line.

set shell := ["bash", "-uc"]

# Show available recipes.
default:
    @just --list

# ─── Canonical (required by /repo-doctor) ───────────────────────────────────

# Run the fast test suite.
test *ARGS:
    uv run pytest {{ARGS}}

# Lint with ruff. Use `just lint --fix` to autofix.
lint *ARGS:
    uv run ruff check {{ARGS}} .

# Format with ruff.
format *ARGS:
    uv run ruff format {{ARGS}} .

# Pre-PR gate: lint + format-check + typecheck + test. Superset of CI.
check:
    uv run ruff check .
    uv run ruff format --check .
    uv run mypy lms/
    uv run pytest

# Install all deps (incl. dev group).
install:
    uv sync --all-groups

# Drop caches.
clean:
    rm -rf .pytest_cache .ruff_cache .coverage htmlcov dist build *.egg-info

# ─── Project-specific (customize freely) ────────────────────────────────────

# Run an experiment. Pass the CLI's own flags, e.g. `just run --goal stacks-kernel-track-b`.
run *ARGS:
    uv run lms {{ARGS}}

# CVFN report for one finished run directory.
cvfn RUN_DIR:
    uv run python -m lms.accounting {{RUN_DIR}}

# Every ANT arc draft elaborates at the pin (needs a built lean/ project).
check-arcs *ARGS:
    uv run python scripts/check_arc_elaboration.py {{ARGS}}

# Run all tests including slow / integration markers.
test-all:
    uv run pytest -m ""
