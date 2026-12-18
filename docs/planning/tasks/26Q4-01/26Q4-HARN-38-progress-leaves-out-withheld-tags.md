### 26Q4-HARN-38: Progress leaves out withheld tags, and the repair-error tests pin the second error

**User Story**: As the reader of a round's results, I want a run's own progress figures to count the same statements the write-ups do, and the repair-error tests to fail for the reason they name, so that `status.json` agrees with the results and a regression in what a repair sees can't pass unnoticed.

| Field | Value |
|-------|-------|
| **Story Points** | 1 |
| **Priority** | MEDIUM |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-38-progress-leaves-out-withheld-tags` |
| **Dependencies** | 26Q4-HARN-36 (#150, merged), 26Q4-HARN-35 (#146, merged first) |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

> Carded 2026-12-17 for Sprint 8 (starts 2027-01-04), at the user's request. Two loose ends from that day: the user's decision that 0040 is not among the statements that count, which the code doesn't follow yet, and the test findings of `/pre-merge --full` on #146 (26Q4-HARN-35) at `a5ca5b53`. Line numbers are at main `8285003` and #146's `a5ca5b53`; re-check them once #146 merges.

**Current State** (re-verify before writing code):
- The user decided on 2026-12-17 that a withheld tag is not among the statements that count: track B counts 37 of 40 (02XK and 02XM given by Mathlib, 0040 withheld). The Sprint 7 write-up (`docs/results/2026-12-19-sprint-7.md`) counts 37.
- `lms/goals.py:229-236` `Goal.counted_definitions()` leaves out only `mathlib_tags`, so it counts 0040: 38. `progress()` (`:238`), `status.json`'s `formalized`/`total` (`lms/run.py:121-122`), `metadata.json`, the end-of-run listing (`lms/run.py:57`) and the `Progress:` line of the goal's prompt context (`lms/goals.py:279`) all count over it.
- `goals/README.md:60-66` says Mathlib's tags are left out of every progress figure and says nothing of withheld tags' place in it.
- `tests/test_lean_error_format.py` at `a5ca5b53` (`:42` and the retry/last-attempt test near `:118`): the "second error starts past character 500" tests pass for a weaker reason than they name. The second error starts at character 630 in the raw text but at 476 once the path is stripped, so a strip-then-cut-at-500 version fails them only because the 38-character marker `25:88: error(lean.synthInstanceFailed)` crosses 500. Asserting on the second error's own text (`OfNat (U ⟶ U) 1`) pins it.
- `scripts/verify/26Q4-01/verify_26Q4-HARN-35.sh:13` checks only that `error[:500]` is gone; an `error[:2000]` would pass it (pytest catches that). It doesn't check that `format_lean_error` is used at the three call sites (`lms/working_group.py:419`, `lms/agent.py:734`, `:753` at `a5ca5b53`).

**Investigation**:
```bash
sed -n 225,245p lms/goals.py; sed -n 115,125p lms/run.py; grep -n "Progress:" lms/goals.py lms/run.py
grep -n "past\|OfNat\|^def test" tests/test_lean_error_format.py
grep -n "format_lean_error\|error\[:" lms/agent.py lms/working_group.py
```

---

#### Acceptance Criteria

- [ ] `Goal.counted_definitions()` leaves out withheld tags as well as Mathlib's, so `progress()` and `status.json` count over the same statements (`tests/test_goal_mathlib_tags.py::test_progress_leaves_withheld_tags_out_of_both_counts`, `::test_status_json_counts_only_what_the_run_can_earn` extended with a withheld tag).
- [ ] Track B counts 37 statements: `len(goal.counted_definitions()) == 37` after `Goal.load("goals/stacks_kernel_track_b.json")` (`tests/test_goal_mathlib_tags.py::test_track_b_gives_02xk_and_02xm_and_withholds_0040`, extended).
- [ ] `goals/README.md` and the docstrings of `counted_definitions` and `progress` say a withheld tag is left out of every progress figure, as a Mathlib tag is.
- [ ] The tests that show the second of two errors past the old 500-character cap assert on the second error's own text (`OfNat (U ⟶ U) 1`), so a version that strips the path and then cuts at 500 fails them (`tests/test_lean_error_format.py`).
- [ ] This task's verify script checks that `format_lean_error` is called at the repair prompt and at both of the iterative agent's feedback messages.
- [ ] `uv run pytest tests/test_goal_mathlib_tags.py tests/test_lean_error_format.py tests/test_goal_files.py -v` passes; `uv run ruff check lms/ tests/` and `uv run mypy lms/` are clean.
- [ ] The first track B round on main in Sprint 8 shows `total` 37 in each run's `status.json` — accepted via Outcome Demo

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/goals.py` | MODIFY | `counted_definitions()` leaves out withheld tags; docstrings |
| `tests/test_goal_mathlib_tags.py` | MODIFY | Withheld tags out of both counts; track B counts 37 |
| `tests/test_lean_error_format.py` | MODIFY | The past-500 tests assert on the second error's text |
| `goals/README.md` | MODIFY | Withheld tags are out of every progress figure |

> This table is a fence the gate checks, not a suggestion: `/pre-merge` treats a changed file
> not named here (tests and this task's own card/verify script excepted) as a blocking finding.
> Name every file you expect to touch.

---

#### Implementation Notes

- One-line change in `counted_definitions()`: leave out `self.mathlib_tags.keys() | self.withheld_tags.keys()`. Everything that counts progress already goes through it; don't add a second path.
- The `Progress:` line agents see changes with this. For track B it reads the same at 0 to 4 closed statements (x/38 and x/37 round to the same whole percent) and differs from 5 on; Sprint 7's runs closed 0 to 3. Say so in the PR body.
- Extend the existing tests rather than writing parallel ones; keep the test file's own error fixture.

---

#### Decision Gates

- If a merged write-up under `docs/results/` reads a figure from `status.json`, `metadata.json` or `progress()` that this changes → stop and list each one. Don't rewrite results.
- If a round folder's read script that is still to run (`~/rounds/lms/26Q4/r07`, `r08`) reads `status.json`'s `total` → stop and say which; those rounds are pinned before this change.
- If #146 hasn't merged when this starts → do the progress half only and stop before the test half; don't stack on a draft.
- If the change exceeds the PR Size Target → stop and split, don't power through.

---

#### Out of Scope

- Flat and iterative agents' `Goal.to_prompt_context()` listing a withheld tag as `[TODO]` (committee-only withholding, as HARN-36 and -37 left it).
- `DependencyGraph.progress()` and `progress_summary()`, which nothing in a run calls.
- `26Q4-HARN-35`'s card and verify script: they are that task's record. This card's own verify script carries the call-site check.
- The edge cases #146's gates left by choice: the temp-path regex's `^` anchor, a hint longer than half the limit, the mid-line threshold under a hint, and Lean's own trailing `Hint:` lines.
- Which tags any goal gives or withholds.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-38.sh`.

---

#### Outcome Demo

**Where**: the 4× H100 box, in the first track B round on main in Sprint 8. It is also the round that checks #146's merged repair-error text (the user's call, 2026-12-17), so it needs no round of its own. Claude builds it; the user runs it.
**Run**: the round's `RUN_THIS.txt`; after the pull, read each run's `status.json`.
**Expect**: `total` is 37 in every track B run, and `formalized` counts only statements outside 02XK, 02XM and 0040.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-38.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator
