### 26Q4-HARN-37: Tighten the goal's given and withheld tags after HARN-36's review

**User Story**: As the reader of a round's results, I want a goal's seeded, given and withheld tags checked against each other, and statements a run was never offered left out of cross-round comparisons, so that no figure credits or blames a run for a statement it couldn't attempt.

| Field | Value |
|-------|-------|
| **Story Points** | 1 |
| **Priority** | LOW |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-37-tighten-goal-given-withheld-tags` |
| **Dependencies** | 26Q4-HARN-36 |
| **Gate** | fast |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

> The 9 non-blocking findings of `/pre-merge --full` on PR #150 (26Q4-HARN-36) at `9266e101`, 2026-12-17, left for this card so round lms-26Q4-r07 could run at that commit (the user's call, 2026-12-17). Line numbers are at `9266e101`; re-check them once #150 merges.

**Current State** (from the gate's review; re-verify before writing criteria):
- `lms/goals.py:162-177` `__post_init__` doesn't refuse a tag also in `seeded_tags`. Seeded + withheld: the tag starts done and its dependents open. Seeded + Mathlib: `mark_mathlib()` returns `[]`, the id stays `"seed"`, and `counted_definitions()` drops a seeded tag (probe: 3 counted of 4). Not live: track B seeds nothing.
- `lms/goals.py:170`, `Goal.load`: `"mathlib_tags": null`, a list or a string raises `AttributeError`, not `ValueError`.
- `lms/arms.py:89-96, 207, 243`: `_recorded_goal` and `paired_comparison` still compare 02XK, 02XM, 0040, 02XQ and 0041 across rounds; r06's two 02XK aliases would read as r06-only work. r07's own `read.py` skips them.
- `lms/run.py:614-618`: the end-of-run listing prints Mathlib tags as `[DONE]`, with no marker, beside a `Progress:` that leaves them out.
- `lms/goals.py` `to_prompt_context()`: flat and iterative modes still list withheld 0040 as `[TODO]` (documented as committee-only).
- `tests/test_goal_files.py:21-22`: stale comment about why 17 are offered.
- `scripts/goals/extract_stacks_goal.py:339` and HARN-36's card: "02XK is the only `@[stacks]` attribute" in FiberedCategory; `Cocartesian.lean:70` carries `@[stacks 02XK]` too (the dual). "The only tag" is accurate.
- `scripts/verify/26Q4-01/verify_26Q4-HARN-36.sh:20`: ruff checks five files, not `lms/ tests/`; HARN-36's card puts a test in `test_dependency.py` that lives in `test_goal_mathlib_tags.py`.
- `goals/README.md`: two prose lines run past 80 characters (100 and 105).

**Investigation**:
```bash
sed -n 160,180p lms/goals.py; grep -n "_recorded_goal\|def paired_comparison" lms/arms.py; sed -n 610,620p lms/run.py
```

---

#### Acceptance Criteria

- [ ] A `Goal` that names a tag in `seeded_tags` and also in `mathlib_tags` or `withheld_tags` raises `ValueError` when it is built, like the existing check on a tag named in both maps (`tests/test_goal_mathlib_tags.py::test_a_seeded_tag_cannot_also_be_given_or_withheld`).
- [ ] A goal file whose `mathlib_tags` or `withheld_tags` is not a JSON object (`null`, a list, a string) raises `ValueError` naming the field when loaded, not `AttributeError` (`tests/test_goal_mathlib_tags.py::test_a_tag_map_that_is_not_an_object_is_refused`).
- [ ] `lms.arms` pairs two arms only on statements both could be offered: the slice a run records leaves out the tags its saved goal gives by Mathlib or withholds, so `shared_statements` drops them (`tests/test_arms.py::test_pairing_leaves_out_tags_a_run_was_given_or_withheld`). A run saved without those fields records its whole goal, as before.
- [ ] The end-of-run Goal Progress listing marks a Mathlib tag `[MATHLIB]`, not `[DONE]`, beside a `Progress:` figure that leaves it out (`tests/test_goal_mathlib_tags.py::test_the_end_of_run_listing_marks_mathlib_tags`).
- [ ] Three stale texts read true: `tests/test_goal_files.py`'s comment on why 17 statements are offered (18 roots less 0040; the test never marks Mathlib tags), the extractor's comment ("02XK is the only `@[stacks]` tag" in Mathlib's FiberedCategory folder: `IsStronglyCocartesian` carries `@[stacks 02XK]` too), and `goals/README.md`'s two prose lines over 80 characters (100 and 105), rewrapped.
- [ ] `uv run pytest tests/test_goal_mathlib_tags.py tests/test_arms.py tests/test_goal_files.py -v` passes.
- [ ] `uv run ruff check lms/ tests/ scripts/goals/` and `uv run mypy lms/` are clean.

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/goals.py` | MODIFY | `__post_init__`: refuse a seeded tag that is also given or withheld; `load`: refuse a tag map that isn't an object |
| `lms/arms.py` | MODIFY | `_recorded_goal` leaves out the saved goal's given and withheld tags |
| `lms/run.py` | MODIFY | The end-of-run listing, moved into a function a test can call, marks Mathlib tags |
| `tests/test_goal_mathlib_tags.py` | MODIFY | The refusals and the listing |
| `tests/test_arms.py` | MODIFY | Pairing leaves out given and withheld tags |
| `tests/test_goal_files.py` | MODIFY | The stale comment |
| `scripts/goals/extract_stacks_goal.py` | MODIFY | The comment's wording |
| `goals/README.md` | MODIFY | Rewrap two lines |

> This table is a fence the gate checks, not a suggestion: `/pre-merge` treats a changed file
> not named here (tests and this task's own card/verify script excepted) as a blocking finding.
> Name every file you expect to touch.

---

#### Implementation Notes

- Extend `Goal.__post_init__`'s existing `both` check rather than adding a second validation path; the message names the overlapping tags, as that one does.
- Check the map types in `Goal.load` (or `__post_init__`, if a constructor call can hit them too) with one `isinstance(..., dict)` test per field; don't add a schema library.
- `_recorded_goal` reads the saved `goal.json`'s `mathlib_tags` and `withheld_tags` keys with `.get(..., {})`, so runs saved before HARN-36 pair as they did. Leave the dependents of a withheld tag (0040's 02XQ and 0041) in the slice: the goal file says nothing about them, and both arms could in principle be offered them.
- Move only the listing loop out of `run_experiment` (`lms/run.py:609-619` at `9266e101`) into a small function returning the lines; `run_experiment` prints them. Nothing else in `run_experiment` changes.

---

#### Decision Gates

- If any goal file in `goals/` names a seeded tag that is also given or withheld → stop and list it; the new check would refuse a goal a round uses.
- If leaving given and withheld tags out of the paired slice changes a figure in a merged write-up under `docs/results/` → stop and list each one. Don't rewrite results.
- If testing the listing needs more than moving its loop into a function → stop; don't refactor `run_experiment`.
- If the change exceeds the PR Size Target → stop and split, don't power through.

---

#### Out of Scope

- Flat and iterative agents' `Goal.to_prompt_context()`, which still lists a withheld tag as `[TODO]`. HARN-36 documented withholding as committee-only; changing what those agents see is a prompt change for its own card and round.
- `26Q4-HARN-36`'s card and verify script (the gate noted the script's ruff call covers five files, and the card puts one test in `test_dependency.py`). They are that task's record; leave them.
- `DependencyGraph.progress()` and `progress_summary()`, which nothing in a run calls.
- Which tags a goal gives or withholds. This card changes no goal file.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-37.sh`.

---

#### Outcome Demo

N/A — covered by the verify script and the tests: the change is to validation, to `lms.arms`' comparisons, and to one listing. No goal in `goals/` seeds a tag it also gives or withholds, so no round's behaviour changes; the next track B round's log shows `[MATHLIB]` beside 02XK and 02XM.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-37.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo: N/A, stated above
