### 26Q4-HARN-33: A statement covered in part stays open, and the next group extends it

**User Story**: As the person measuring whether work ratchets, I want a verified artifact that covers only some of its statement's parts to stay in the foundation while its statement stays open, with the next group told what is there and what is missing, so that a good partial attempt becomes a step later work builds on instead of a closed task or a discarded one.

| Field | Value |
|-------|-------|
| **Story Points** | 3 |
| **Priority** | HIGH |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-33-statement-covered-in-part-stays-open` (part 1), `26Q4-HARN-33p2-partial-brief-and-summary` (part 2) |
| **Dependencies** | `26Q4-HARN-32` (the coverage read); `26Q4-HARN-24` (tag closure by the name rule), which edits the same closure code, so it lands first |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | `2`. Part 1: the PARTIAL status, the closure decision, the offer cap and withdrawal. Part 2: the brief a group gets for a PARTIAL tag, and the run summary |

---

#### Context

**Current State** (`main` @ `e9c7352`):
- **Status is binary.** `TaskStatus` (`lms/dependency.py:22`) has DONE, IN_PROGRESS, AVAILABLE and BLOCKED. A verified artifact that passes the gates is promoted, and its group's tag becomes DONE (`lms/society.py`, the `update_status(group.config.task_tag, TaskStatus.DONE, …)` call after `_promote_to_foundation`).
- **The goal closes with it.** `Goal.mark_formalized` (`lms/goals.py:214`) sets `formalized = True`.
- **DONE is final.** A DONE tag is not demoted (`[graph] refusing demotion`), and `available_tasks()` (`lms/dependency.py:147`) never offers it again.
- **No one is asked to finish.** Groups receive the statement's full text (`task_content` from `_get_task_content`), but nothing tells a later group that a partial version exists and what it lacks.

Evidence: batch q4, run s3.
- `CategoryFibredInGroupoids` (generation 4) closed 003T while covering only the opening and condition (2) of Definition 4.35.1 (D4, 2026-11-18: partial credit).
- 003T was never offered again, so the five remaining generations never had the chance to add condition (1).
- In q4, 10 later artifacts used a kept entry and 1 of them verified. A partial entry plus an explicit "add (1)" brief is the case where building on prior work is the obvious next step.
- 19 of track B's 40 statements have two or three numbered parts.
- **The name rule can't catch a wrong statement on track B.** Track B's tag names share their vocabulary ("fibred/fibre" is in 26 of 40, "category/categories" in 20). So the `26Q4-HARN-24` name rule lets a renamed `structure CategoryDef` close 20 of 40 track B tags; on track A it closes 0 of 20. Requiring half the tag's words to match brings that to 3, but refuses 2 of the 31 real q3/q4 closures, and `FibredCategory` still closes 23. Only a read of the statement's text can tell these statements apart: that is `26Q4-HARN-32`'s coverage read.

**Investigation**:
```bash
grep -n "class TaskStatus" -A8 lms/dependency.py
grep -n "TaskStatus.DONE, artifact.id" -B12 -A6 lms/society.py
grep -n "def mark_formalized\|def withdraw" -A12 lms/goals.py
grep -n "refusing demotion" lms/dependency.py
```

---

#### Scope

**PARTIAL is a new status between AVAILABLE and DONE.** It applies when a verified, promoted artifact, which closes its tag under `26Q4-HARN-24`'s name rule, has a `26Q4-HARN-32` coverage read with at least one part `missing`.
- **The artifact stays.** It stays promoted in the foundation, so later work can import and extend it.
- **The tag stays open.** The tag becomes PARTIAL, not DONE, and the goal records the missing parts.
- **PARTIAL tags are offered again,** ahead of AVAILABLE ones, and the group's brief says what exists and what is missing.
- **A later artifact on the same tag** that verifies with no part missing makes it DONE. One that covers more makes the missing list shorter.
- **PARTIAL does not release dependents.** A tag whose `requires` includes a PARTIAL tag stays BLOCKED, as with an unfinished tag today.
- **An artifact that covers no part closes nothing.** If the coverage read marks every part `missing`, the artifact is the wrong statement, not a partial one:
  - It stays promoted, as a `26Q4-HARN-24` name-rule refusal does.
  - The tag goes back to AVAILABLE, not to PARTIAL. The next group is not told to extend it.

---

#### Acceptance Criteria

- [ ] `TaskStatus.PARTIAL = "partial"` exists. `available_tasks()` returns PARTIAL nodes ahead of AVAILABLE ones. PARTIAL does not count as done for dependents or for `progress()`. Covered by `tests/test_partial_status.py::test_partial_*`.
- [ ] Take an artifact that verifies, passes the gates and the name rule, and whose `coverage` lists a `missing` part. Its tag becomes PARTIAL, not DONE. The goal entry records `partial: true` and `missing: ["(1)"]`, and `formalized` stays false. The run log prints `[goal] 003T partial: CategoryFibredInGroupoids covers opening, (2); missing (1)`. Covered by `test_003t_partial`.
- [ ] An artifact whose `coverage` marks every part `missing` leaves its tag AVAILABLE, neither PARTIAL nor DONE, and stays promoted. The run log prints `[goal] 02XP not closed by CategoryDef: covers no part of the statement`. Covered by `test_no_part_covered_reopens`.
- [ ] Coverage of `None` (not read) closes the tag as today. The run log prints `[goal] 003T closed without a coverage read`, and the summary counts these. Covered by `test_unread_coverage_closes_as_before`.
- [ ] Coverage with no part missing closes the tag as today (DONE, `formalized: true`). Covered by `test_full_coverage_closes`.
- [ ] A group assigned a PARTIAL tag gets this in its brief (`guidance`): the partial entry's name, its kind and signature line from the foundation, the parts it covers and the parts missing, and the instruction to declare a new name that builds on it (for example `structure IsFibredInGroupoids extends CategoryFibredInGroupoids C where …`) rather than redeclare it. Covered by `test_partial_brief`.
- [ ] A later artifact on a PARTIAL tag is judged on its own coverage. With no part missing, the tag becomes DONE and both artifacts are listed in the goal entry. If it is missing fewer parts than the entry it extends, the tag stays PARTIAL with the shorter list. Covered by `test_partial_then_done`, `test_partial_narrows`.
- [ ] A PARTIAL tag that is offered 3 times without its missing list getting shorter is no longer offered, and stays PARTIAL. The run log says so. Covered by `test_partial_offer_cap`.
- [ ] Rollback and withdrawal (`Goal.withdraw`) treat a PARTIAL tag like a DONE one: withdrawing its only artifact reopens it as AVAILABLE. Covered by `test_partial_withdraw`.
- [ ] The run summary lists PARTIAL tags with their covered and missing parts. The round's "built on" read counts an artifact that extends a PARTIAL entry (it names the entry and declares a new name) as built on. Covered by `test_summary_lists_partial`.
- [ ] All tests pass: `uv run pytest tests/test_partial_status.py -v`, and the full suite stays green.
- [ ] On a track-B run with this card and `26Q4-HARN-32`, at least one multi-part tag goes PARTIAL and is offered again — accepted via Outcome Demo.

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/dependency.py` | MODIFY | `TaskStatus.PARTIAL`, ordering in `available_tasks()`, dependents and `progress()` |
| `lms/goals.py` | MODIFY | `mark_partial(tag, artifact_id, missing)`; save/load `partial` and `missing`; `withdraw` reopens PARTIAL |
| `lms/society.py` | MODIFY | Closure decision after promotion (committee and flat paths); the offer cap; build the brief for a PARTIAL tag |
| `lms/planning.py` | MODIFY | Carry a PARTIAL tag's brief into the assignment's `guidance` |
| `lms/run.py` | MODIFY | PARTIAL lines in the end-of-run summary |
| `tests/test_partial_status.py` | CREATE | The criteria above |
| `docs/planning/tasks/26Q4-01/26Q4-HARN-33-statement-covered-in-part-stays-open.md` | CREATE | This card |
| `scripts/verify/26Q4-01/verify_26Q4-HARN-33.sh` | CREATE | Verify script |

---

#### Implementation Notes

- **Put the closure decision in one helper**, `_close_or_partial(tag, artifact)`, called where DONE is set today, after `26Q4-HARN-24`'s name check. Do not scatter coverage checks.
- **Build the brief from data:** the foundation entry, the coverage dict and the statement's part labels (`statement_parts` from `26Q4-HARN-32`). Do not change the working-group prompts' text. The brief travels in `guidance`, as the planning panel's guidance does today.
- **Keep the name rule.** The extending artifact must declare a new name. The promotion refusal of a redeclared name (q3: 7 refused) is unchanged; the brief is what steers away from it.
- **Offer cap:** a per-tag counter in the dependency graph, saved with it, so a resumed run keeps it.

---

#### Decision Gates

- If `26Q4-HARN-24` has not merged, or its closure code differs from what this card assumes → stop and rebase onto it. Do not reimplement the name rule here.
- If ordering PARTIAL ahead of AVAILABLE starves untouched tags on a fixture (every generation goes to PARTIAL tags) → stop and surface the ordering choice to the user. The cap of 3 is the card's answer, but the user decides if it is not enough.
- If releasing dependents of a PARTIAL tag turns out to be needed for track B to progress (a dependent's statement needs only the covered parts) → stop. That is the user's call, not a silent change.
- If the change exceeds the PR Size Target → stop and split, status and closure first, then the brief.

---

#### Out of Scope

- `26Q4-HARN-32` owns the coverage read and the statement split; this card consumes `artifact.coverage`.
- `26Q4-HARN-24` owns the name rule. `26Q4-HARN-17` owns what happens on a name collision. `26Q4-HARN-19` owns what the merged foundation means.
- No partial credit score (fraction or weight) in CVFN or the gate histogram. How D4 records partial credit is a separate decision.
- No change to the working-group session, the review prompt, or the generators' prompts.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-33.sh`.

---

#### Outcome Demo

**Where**: the server, through a round folder (runbook rule); read locally
**Run**:
```bash
uv run pytest tests/test_partial_status.py -v
grep -h "\[goal\] .* partial:\|closed without a coverage read" <round>/back/lms_<round>/*/logs/run.log
```
**Expect**:
- The tests pass.
- A track-B run of 10 generations at a pin holding this card, `26Q4-HARN-32` and `26Q4-HARN-24` prints at least one `[goal] <tag> partial:` line.
- The same tag is assigned again in a later generation, with the brief naming the missing parts.
- The summary lists the PARTIAL tags.
- Whether the later group's artifact extends the partial entry is the measurement, not a pass condition.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-33.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator

---

#### Notes

- **Added 2026-11-18 from batch q4,** with `26Q4-HARN-32`.
- **Sprint 5 found-work,** attempted after the committed scope; if it does not land by 2026-11-27 it carries to Sprint 6.
- **This card changes what Phase C reads** (reuse and the ratchet). If it lands after the harness freeze (Sprint 5 DoD 3), Phase C runs without it unless the freeze moves. That choice is the user's.
- **Split in two on 2026-12-11,** under this card's size gate (status and closure first, then the brief). The user asked on 2026-12-11 for as much of the sprint's remaining work as possible; the split is Claude's call under that request.
- **Part 1: the closure decision runs after the coverage read, not where DONE was set.** `26Q4-HARN-32` part 2 moved the read to the end of the generation, so that a read that fails loses nothing Lean accepted. `_close_or_partial` therefore runs once the reads are done, in a `finally`: a read that raises still closes its tags, as "closed without a coverage read".
- **Part 1: what the goal entry lists.** `artifact_ids` holds the artifacts that decide the statement: each partial one that left fewer parts missing than the one before, then the one that closed it. An artifact that covers no more than what is there stays in the foundation and is not listed.
- **Part 1: a withdrawal re-judges what is left.** When the build rolls back the artifact that completed a statement and the partial one it extended stays, the tag goes back to PARTIAL with that artifact's missing parts, not to DONE or AVAILABLE.
- **Part 1: `tests/test_statement_coverage.py::test_coverage_does_not_change_closure` is removed.** It pinned the behaviour this card replaces; `test_a_committee_run_closes_a_statement_as_far_as_it_was_covered` takes its place.
- **Part 1: iterative mode goes through the same helper.** It has no coverage read, so every closure there prints `closed without a coverage read`.
- **Part 2: the brief is added in `lms/society.py`, and `lms/planning.py` is unchanged.** The assignment comes from the panel or from the default; either way the brief is put in front of its `guidance` when the task is assigned. The brief shows the entry's declaration line as Lean accepted it (`declaration_header`), not `signature`, which drops a space.
- **Part 2: the brief gives the missing parts in the statement's own words,** next to their labels, since a group reads "(1)" only as a position in the list.
- **Part 2: "built on" needed no change.** An artifact that extends a partial entry names it and declares a new name, which is what the derived references already count; `test_an_artifact_that_extends_a_partial_entry_counts_as_built_on` pins it.
- **Part 2: "closed without a coverage read" in the summary** counts statements closed by artifacts that have no read. A seeded statement, which no artifact of the run closed, is not counted.
