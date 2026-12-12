### 26Q4-HARN-20: A search that fails reads as unavailable instead of raising

**User Story**: As the person reading the novelty gate's verdicts, I want a search that could not finish to read as a search that did not run, so that one flaky request or slow grep neither ends a density run nor counts as "not in Mathlib".

| Field | Value |
|-------|-------|
| **Story Points** | 1 |
| **Priority** | MEDIUM |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-20-search-failure-reads-unavailable` |
| **Dependencies** | None |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

**Current State** (`main` @ `2861ea2`):
- **The HTTP half is on main.** #120 (merged 2026-12-01) made Loogle and LeanSearch return `StageOutcome(available=False)` on a reset or refused connection, a timeout, a cut-off response and a body that is not UTF-8 JSON (`_HTTP_FAILURES`, `lms/novelty/mathlib_search.py`). `tests/test_search_failures.py::test_a_failed_request_reads_as_unavailable` covers both backends.
- **The name grep still raises.** `MathlibNameSearch.search` calls `subprocess.run(..., text=True, timeout=120)` with no handler. A grep that runs past 120 s raises `subprocess.TimeoutExpired`; output that is not UTF-8 raises `UnicodeDecodeError`; a grep that cannot be started raises `OSError`.
- **An unavailable stage is already handled downstream.** The classifier lists it in `stages_unavailable` and does not cache it (`lms/novelty/__init__.py`, `_run_stage`).

**Investigation**:
```bash
grep -n "_HTTP_FAILURES" -A6 lms/novelty/mathlib_search.py
grep -n "subprocess.run" -B3 -A12 lms/novelty/mathlib_search.py
grep -n "outcome.available" lms/novelty/__init__.py
```

---

#### Acceptance Criteria

- [ ] A name grep that times out, cannot be started, or prints bytes that are not UTF-8 returns `available=False` with an error that starts `grep failed`, and does not raise. Covered by `tests/test_search_failures.py::test_a_failed_grep_reads_as_unavailable`.
- [ ] A grep that exits with an error and no message (killed, for example) reads as unavailable with `grep exited <code>` as its reason. Covered by `test_a_grep_killed_without_a_message_still_gives_a_reason`.
- [ ] The HTTP backends keep reading a reset connection, a disconnect, a cut-off response and a non-UTF-8 body as unavailable. Covered by `test_a_failed_request_reads_as_unavailable` (from #120).
- [ ] All tests pass: `uv run pytest tests/test_search_failures.py -v`, and the full suite stays green.

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/novelty/mathlib_search.py` | MODIFY | The name grep's failures read as unavailable |
| `tests/test_search_failures.py` | MODIFY | The three grep failures |
| `docs/planning/tasks/26Q4-01/26Q4-HARN-20-search-failure-reads-unavailable.md` | MODIFY | This card |
| `scripts/verify/26Q4-01/verify_26Q4-HARN-20.sh` | MODIFY | Verify script |

---

#### Implementation Notes

- Mirror `_HTTP_FAILURES`: one named tuple of exception types beside the backend, caught around the one call.
- The error text says the grep failed, so a reader of `stages_unavailable` can tell it from "no local Mathlib source".

---

#### Decision Gates

- If the specified approach doesn't fit → stop, propose the alternative, wait for go-ahead.
- If making this work requires changing another task's code → stop; do not absorb the adjacent scope.
- If the change exceeds the PR Size Target → stop and split.

---

#### Out of Scope

- `26Q4-HARN-14`: an `exact?` that ran out of budget.
- The exact probe's own failures; it already reads a timeout as unavailable.
- Retrying a failed search.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-20.sh`.

---

#### Outcome Demo

`N/A`: the failures are injected in tests, and a run that does not hit one prints nothing different. The next density run on the server is where a real slow grep would show, as `name` in `stages_unavailable` instead of a traceback.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-20.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator (or the card explicitly says `N/A` and why)

---

#### Notes

Split out of `26Q4-HARN-14` on 2026-11-09 (user's call). The evidence, as recorded there from the independent review at the final gate of `26Q4-HARN-09` (2026-11-06, at `3185b0e`), reproduced with a probe, predating that PR and not blocking:

- **Some search failures raise instead of reading as unavailable.** A grep `subprocess.TimeoutExpired`, and a `ConnectionResetError` or `UnicodeDecodeError` from either HTTP backend. No verdict comes out wrong. In the density script, one reset ends the run, and Gate 4 catches it as an audit hole. It's the same gap as `26Q4-HARN-09`'s "a search that failed" criterion, in a form its tests don't cover.

- **Criteria written 2026-12-11 by Claude, at the user's request to finish the sprint's remaining points; they are the user's to amend.** #120 had already fixed the HTTP half, so this card's own change is the name grep.
- **Left by the pre-merge review (2026-12-11), outside this card:**
  - A primed name never matches the name grep: its pattern ends `\b`, which fails after `'`, so `baz'` reads "ran and found nothing". Candidate card.
  - In a society run the reason a stage was unavailable is not stored on the artifact; it shows only in the density report.
  - A grep that is slow every time now costs 120 s per uncached statement instead of ending the run.
