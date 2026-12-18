### 26Q4-HARN-35: A repair sees the whole Lean error, without the temp-file path

**User Story**: As the researcher raising Sprint 7's accepted results, I want a repair or retry turn to see every Lean error its code failed with, not the first 500 characters with a temp-file path on each line, so that the turn can fix what actually failed.

| Field | Value |
|-------|-------|
| **Story Points** | 2 |
| **Priority** | HIGH |
| **Status** | 🔄 IN PROGRESS |
| **Branch** | `26Q4-HARN-35-repair-sees-whole-error` |
| **Dependencies** | `26Q4-HARN-34` (#144), merged 2026-12-17; the branch is rebased onto main |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

> Drafted 2026-12-12 from Sprint 7's candidate lever "Repair sees the whole Lean error, without the temp-file path prefix" (`docs/planning/current-sprint.md`).

**Current State**:
- A committee group's scribe gets a repair turn after a failed verify. Its prompt shows the error as `{error[:500]}` (`lms/working_group.py:418`). The iterative agent's retry and last-attempt messages cut it the same way (`lms/agent.py:733`, `:752`).
- Lean starts every message with the temp file's absolute path: `/home/<user>/code/lms-box…/lean/.lake/verify-temp/verify_<hex>.lean:24:37: error: …`, about 65 characters, on 96% of failing artifacts' error lines (batch q5, arm c).
- In q5's arm c, 55% of failing artifacts' errors are longer than 500 characters, and 55% hold more than one Lean error. So the repair turn often sees part of the first error and none of the rest.
- Repair matters: of q5's 56 verified artifacts, 21 verified on the first repair and 19 on the second. Two repairs are 36% of a run's tokens.

**Investigation**:
```bash
grep -n "error\[:500\]" lms/*.py
# lms/agent.py:733, lms/agent.py:752, lms/working_group.py:418
grep -n "verify-temp" lms/lean/project.py
# the temp dir is <project>/.lake/verify-temp; Lean reports the file by its absolute path
```

---

#### Acceptance Criteria

- [ ] One formatter, `lms.lean.errors.format_lean_error`, turns a verification error into what an agent is shown. It strips the verify-temp path from the start of each error line and keeps `line:col: error…`. It leaves every other line as it is.
- [ ] It shows an error of up to about 2,000 characters whole. A longer one is cut at a line boundary, and a last line says how many characters were not shown.
- [ ] Added 2026-12-17, held from `lms-26Q4-r04`'s read: a cut keeps the scoped-notation `Hint:` line that `Society._verify_admissible` appends at the end, and a cut that would keep less than half the limit at a line boundary (a short first line, then one very long line) cuts mid-line at the limit instead (`tests/test_lean_error_format.py`).
- [ ] The repair prompt (`lms/working_group.py`) and the iterative agent's two feedback messages (`lms/agent.py`) use it in place of `error[:500]`.
- [ ] `verification_error` as stored on an artifact is unchanged.
- [ ] `tests/test_lean_error_format.py` passes. It checks the formatter on real-shaped errors, and that the repair prompt and both feedback messages show the second of two errors that starts past character 500.
- [ ] A round on the box (track B, carried, committee 3×3, 10 generations, 6 seeds on MTP) at the PR's head reads its rescue rate against `lms-26Q4-r02`'s arm c — accepted via Outcome Demo

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/lean/errors.py` | CREATE | `format_lean_error`: strip the temp path, cap at a line boundary |
| `lms/working_group.py` | MODIFY | The repair prompt uses it |
| `lms/agent.py` | MODIFY | The retry and last-attempt messages use it |
| `tests/test_lean_error_format.py` | CREATE | The tests above |
| `docs/planning/tasks/26Q4-01/26Q4-HARN-35-repair-sees-whole-error.md` | CREATE | This card |
| `scripts/verify/26Q4-01/verify_26Q4-HARN-35.sh` | CREATE | Its verify script |

---

#### Implementation Notes

- Match the path by its `verify-temp/<name>.lean:` ending followed by `line:col`, at the start of a line, so the laptop's paths, every lane's and slot's, and the collect's `$HOME/...` scrubbing all match. A path Lean reports from another file (Mathlib's, say) stays.
- About 2,000 characters keeps the prompt small next to the failed code it already shows; q5's error lengths have a median of 664 and a 90th percentile of 4,911.

---

#### Decision Gates

- If showing more of the error needs a change to what the verifier returns or to what is stored → stop. This card changes only what an agent is shown.
- If the round reads ERRORS HURT → stop and write it up before anything builds on it.

---

#### Out of Scope

- The repair budget (`REPAIR_ATTEMPTS`). Round `lms-26Q4-r03` measures it.
- Anything else in the repair loop: who repairs, what context the turn gets, the re-check after it.
- What `verification_error` stores, and the import check's own messages.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-35.sh`.

---

#### Outcome Demo

**Where**: the 4× H100 box, through round `lms-26Q4-r04` (`~/rounds/lms/26Q4/r04/`). Claude builds it; the user runs it.
**Run**: the round's `RUN_THIS.txt`: six track B carried runs (arm c, seeds 5001–5006, MTP) at the PR's head, then its `read.py` on the laptop beside `lms-26Q4-r02`'s arm c after the pull.
**Expect**: among artifacts whose first draft failed, the share verified on a repair is no lower than r02's (ERRORS HELP or NO DIFFERENCE SHOWN, not ERRORS HURT), and no repair prompt carries the temp path.
**Read** (2026-12-13): NO DIFFERENCE SHOWN, rescue 3 of 168 against r02's 2 of 166, and no temp path. r04 ran the PR before three later changes to the cut: it keeps a trailing hint line, cuts mid-line when a line boundary would keep less than half, and counts what it leaves out exactly. So the version that merges has not run on the box. On 2026-12-17 the user chose to merge it on r04's read, with the first track B round on main in Sprint 8 as the check of the merged version.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-35.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy lms/` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator
