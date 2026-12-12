# Sprint 6: Decide the slice, and freeze the harness

**Dates**: 2026-12-08 → 2026-12-19 (two weeks, ending before the holidays)
**Quarter**: Q4 2026 · folder `26Q4-01`
**Program**: `docs/planning/calibration-program.md` — Phase B close, Phase C entry
**Sprint Goal**: Finish what Sprint 5 started: **the written slice decision**,
and **the harness frozen at a named commit** with `26Q4-HARN-32`/`-33` in it,
so Sprint 7 can run Gate B and Phase C.

**Status**: 🔄 ACTIVE

> **Phase C is not in this sprint.** Gate B, the calibration run, `26Q3-HARN-25`
> and `-28` are the Sprint 7 pre-lock in `upcoming-sprints.md`. They start
> once DoD 1 and DoD 3 below are done.

> **Every sprint runs something on the server.** This sprint's is a batch at
> the freeze candidate (DoD 4). The user runs the runbook and sends the output
> back.

---

## Sprint 5 close-out (26Q4-01): 20/27 pts, rules settled, not decided, not frozen

| Metric | Value |
|--------|-------|
| Dates | 2026-11-16 → 2026-11-27 (closed 2026-12-08) |
| Delivered | **20** (74% of 27; committed 10/11) |
| Carried here | 7 pts across 3 tasks, plus D1, D3, D4 and the freeze |
| Slice decision | ❌ not written; the D4 read is under way |
| Harness freeze | ❌ moved here with `-32`/`-33`, under the user's 2026-11-18 rule |

Full record: [`archive/sprint-05-26Q4-01.md`](archive/sprint-05-26Q4-01.md).

Every committed rule that changes the number Phase C reads has merged
(`-13`, `-15`, `-19`, `-24`), and four batches plus the §7 density run were
read. The slice decision waits on the user's D4 read, and the freeze waits on
`-32`/`-33`: without `-33` every statement closes on its first verified
artifact, so Phase C's ratchet read would be near zero by construction.

Velocity: **23.4 pts/sprint** over five sprints (0, 19, 40, 38, 20).
Committed-scope delivery was 10/10, 3/3 and 10/11 over the last three. This
sprint commits 7, below that rate, because its deciding step is the user's
time.

## Sprint 6 Summary

| Metric | Value |
|--------|-------|
| Committed points | 7 |
| Delivered | 3 of 7 committed (HARN-32 ✅; -33 and -20 🔲) |
| Server runs | `lms-26Q4-r01` queued 2026-12-08, not yet pulled (outside committed scope); DoD 4's batch not yet built |
| Human read | D4 queue, 37 + 10 statements, unpointed |
| Stretch | 0 |
| Window | 2026-12-08 → 2026-12-19 |
| Track | Phase B close: slice decision, harness freeze |
| Status | 🔄 ACTIVE |

## The decision (the sprint goal)

Carried from Sprint 5.

| Step | What | Owner | DoD | Status | Notes |
|------|------|-------|-----|--------|-------|
| D1 | D4 read of the §1–§6 queue (37 statements) and §7's 10 | user | 1 | 🔄 IN PROGRESS | Sheets: `references/neukirch-ch1/d4_queue_s01-s06.md` and `d4_queue_s07.md` (untracked), ordered Group 3, 2, 1. The classifier never recognises a special case (Group 2: 0 N0), and 13 of its 22 N1 labels are wrong. §7: decisive N1 0; the hand sort puts 7.3b and 7.5a in Group 3 |
| D3 | Restate or keep DoD 2's control bar | user | 2 | 🔲 PENDING | The control reads N0 10/52, INCONCLUSIVE 38, decisive N1 0. Since #118 a name hit reads INCONCLUSIVE, so the bar likely becomes "decisive N1 = 0" |
| D4 | Write the slice decision | Claude drafts, user decides | 1 | 🔲 PENDING | Names the arc and its statements, or records "~zero, go to Phase E". The calendar for Sprints 7–9 follows from it |

## Carryover from Sprint 5

| Task | Points | Priority | Epic | Status | PR / Branch | Notes |
|------|--------|----------|------|--------|-------------|-------|
| 26Q4-HARN-13: Decide what a decisive N1 means at Gate 4 | 2 | HIGH | HARN | ✅ DONE | #111 | Before the freeze. **Option (a) chosen 2026-11-18:** during calibration no N1 counts without D4 review. Built in #111: Gate 4 now passes nothing on its own (the card's "choice working"). D4 verdicts, written per run in `review_log.json`, are what count, so CVFN and every Phase C arm read 0 until they exist |
| 26Q4-HARN-15: Name search can't read N0 without checking the statement | 3 | HIGH | HARN | ✅ DONE | #118 | Before the freeze. **Option (c) chosen 2026-11-18:** a name or Loogle hit reads INCONCLUSIVE now; N0 on Lean confirmation is a later card. All 10 control N0s came from name search, so D3's bar likely becomes "decisive N1 = 0". The card's Notes record a neighbouring `.{u}` label-token leak from #82's review |
| 26Q4-HARN-19: The merged foundation means what each artifact verified alone | 3 | HIGH | HARN | ✅ DONE | #128 | Before the freeze. **Section approach chosen 2026-11-18:** each artifact's own `section` carries its universe context, extending `26Q4-HARN-31`'s (#107). Starts after #105 and #107 merge |
| 26Q4-HARN-20: A search that fails reads as unavailable instead of raising | 1 | MEDIUM | HARN | 🔲 PENDING | #120? | #120 (audit, merged 2026-12-01) says it carries this card's fix. The card's user story and criteria are still template text; held until the card says what done means |
| 26Q4-HARN-24: A tag closes only on an artifact that is that tag's statement | 2 | HIGH | HARN | ✅ DONE | #110 | From r6 (batch q1). Rule A (name match) chosen 2026-11-13; spec in the card. A renamed `Category` still passes rule A on 20 of track B's 40 tags; the coverage read (`-32`/`-33`) is what catches it |
| 26Q3-HARN-25: Proof sketches become open leaves | 5 | MEDIUM | HARN | ⏭ Sprint 7 | — | Not committed here. Phase C preparation |
| 26Q3-HARN-28: Theorem cards and statement pinning | 5 | MEDIUM | HARN | ⏭ Sprint 7 | — | Not committed here. Holds the ANT arc → goal converter; no ANT goal exists without it |
| 26Q4-HARN-32: A verified artifact is read against its statement, part by part | 3 | HIGH | HARN | ✅ DONE | #133 (1/2), #134 (2/2) | From batch q4's D4 partial credit on 003T. Before the freeze. The card's Outcome Demo (model reads against D4 grades on the 31 saved artifacts) has not run: nothing yet reads saved artifacts, and `references/d4_coverage.json` does not exist |
| 26Q4-HARN-33: A statement covered in part stays open, and the next group extends it | 3 | HIGH | HARN | 🔲 PENDING | — | Needs `-32` and `-24`. Before the freeze |

## Planned

**Committed: 7 pts** (HARN-32 3, -33 3, -20 1).

## Before the freeze: open choices

Each is made or deferred past Phase C in writing before the freeze SHA is
named. None is pointed.

| Choice | Owner | Status | Notes |
|--------|-------|--------|-------|
| Track B: 026E before 026D | Claude, once the Stacks clone is here | 🔲 PENDING | Agreed with the user 2026-12-02. Swap the two lines in `scripts/goals/extract_stacks_goal.py`, regenerate `goals/stacks_kernel_track_b.json`, dropped-edge count 2 → 1 in `goals/README.md` and `dag-phase.md`. Needs the Stacks clone, which this laptop lacks |
| Which Claude model is the control arm | user | 🔲 PENDING | `--thinking-budget` (#125) works on the repo's default and `.env.example` models; newer models reject `budget_tokens`, so a current-model arm needs a different design |
| Working groups are told their prerequisites' Lean declarations | user | 🔲 PENDING | Agreed in principle 2026-12-02; no card yet. `DependencyGraph.to_prompt_context` exists and nothing calls it |
| #127: three merge cases a section can't fix | user | ⏸️ DEFERRED | Deferred 2026-12-08: 0 of 38 kept q5 artifacts were affected. Re-count on DoD 4's batch, which runs `-33` |

## Definition of Done

1. **The slice decision is written down.** It names the chosen arc and its
   statements from the D4 read, or records "~zero, Phase C does not start, go
   to Phase E". The calendar for Sprints 7–9 follows from it.
2. **DoD 2's control bar is settled**: kept and met, or restated with a reason
   (for example, decisive N1 = 0), in the slice decision.
3. **The harness freezes at a named commit.** `26Q4-HARN-32`, `-33` and `-20`
   merged, or deferred past Phase C with the reason written down, and each open
   choice above made or deferred in writing. The freeze SHA is the one Phase C
   runs.
4. **A batch runs at the freeze candidate.** Track B, carried, with `-33` in:
   a statement covered in part stays open and a later group extends it, or the
   failure is diagnosed. It also re-counts #127's cases.

## Risk register

| Risk | Mitigation | Task |
|------|------------|------|
| The D4 read is the user's time, and it has carried twice | D1 first; Group 3 first, so a partial read still says the most. If it can't finish by 2026-12-19, write the decision on what was read and say so | D1 |
| `-33` waits on `-32`, so the two run in series | Start `-32` first; `-20` fills gaps | DoD 3 |
| Found work displaces the decision, as in Sprints 3, 4 and 5 | New cards go to Sprint 7 unless they block DoD 1 or the freeze | — |
| The holidays start after 2026-12-19 | A sprint that runs past its end gets a written reason, not a silent extension | — |
| §7 can't elaborate locally | It runs on the server; do not rebuild the local library without the user's go-ahead | D1 |

## Deferred — not this sprint

| Task | Points | Why |
|------|--------|-----|
| Gate B + Phase C (S1 / C9 / I9 / R9 + frontier control, ADR 0001, 0003) | TBD | Sprint 7 pre-lock. Entry-gated on DoD 1 and DoD 3 |
| 26Q3-HARN-25, 26Q3-HARN-28 | 10 | Sprint 7, with Phase C |
| 26Q3-HARN-26: close leaves and auto-resolve parents | 5 | Sprint 7 pre-lock (`docs/planning/dag-phase.md`) |
| 26Q3-HARN-06: D4 side-by-side review view | 3 | Needed before Phase D |
| 26Q3-HARN-08: agents emit Lean 3, not Lean 4 | 2 | **Re-evidence or close.** Still no evidence the defect exists |
| 26Q4-HARN-10: gated best-practice layer | 5 (placeholder) | Depends on `26Q3-HARN-28` |
| `mutual … end` in an artifact fails the merged build | — | Found in #128's review; fails on main too, and loudly. Candidate card |

Task cards follow the shared task-card template (`templates/task-card.md` in
the planning tooling). Cards for this sprint live under
`docs/planning/tasks/26Q4-01/`.

## Sync Log

- **2026-12-11** — 1 task reconciled: `26Q4-HARN-32` ✅ (#133 part 1/2 and #134 part 2/2,
  both merged 2026-12-12 UTC). Delivered 0 → 3 of 7 committed pts. `-33` is unblocked and
  not started; `-20` held at 🔲. The agreement run in `-32`'s Outcome Demo is still owed
  and has no card.

- **2026-12-11** — 0 tasks reconciled: nothing has merged since #130 and no PR is open.
  Delivered 0 → 0 of 7 committed pts. The Sprint 6 Summary table still carried Sprint 5's
  numbers (11 committed, 10 delivered, batches q2–q5); it now reads 7 committed, 0
  delivered. `26Q4-HARN-20` held at 🔲: #120 carries its fix, and the card's criteria are
  still template text. `-32` and `-33` not started. Round `lms-26Q4-r01` (queued
  2026-12-08) is not yet pulled.

- **2026-12-08** — Sprint 5 closed at 20/27 pts (committed 10/11), rules
  settled but not decided and not frozen, archived to
  `archive/sprint-05-26Q4-01.md`. Sprint 6 opened 2026-12-08 → 2026-12-19 at
  7 committed points: the slice decision and the freeze with `-32`/`-33`. The
  user chose this on 2026-12-08; Gate B + Phase C move to the Sprint 7
  pre-lock, and every later sprint moves back one.
  
- **2026-12-08** — 1 row reconciled from merged PRs: `26Q4-HARN-19` (#128, merged
  2026-12-09 UTC) ✅, committed 7 → 10 of 11 pts. The user deferred three cases a section
  can't fix (shadowing, an instance leak, a stripped namespace binding another artifact's
  declaration); issue #127 stays open for them. #125 merged. `26Q4-HARN-20`, `-32` and
  `-33` held at 🔲.

- **2026-12-02** — 3 rows reconciled from merged PRs: `26Q4-HARN-15` (#118) ✅, committed
  4 → 7 of 11 pts; found work `26Q4-CHORE-07` (#112) ✅, 10 pts; batch q5 read (#115).
  `26Q4-HARN-20` held: #120 carries its fix, but the card has no criteria yet. Outside the
  table, the 2026-11-29 harness audit landed as #119–#124 (2026-12-01..02), and #125
  (open) records two of its decisions: an axiom probe that errors on compiled code fails,
  and `--thinking-budget` turns on Claude's thinking. The third, Track B's 026E before
  026D, is agreed and not yet made.

- **2026-11-22** — 6 tasks reconciled from merged PRs: `26Q4-HARN-13` (#111) and `-24` (#110)
  ✅, committed 0 → 4 of 11 pts; found work `26Q4-CHORE-06`, `HARN-29`, `-30`, `-31`
  (#104–#107) ✅, 8 pts. `26Q4-CHORE-07` in review (#112). Batch q4's write-up is #113; batch
  q5 (§7 density, 48 track-B runs three to a GPU, MTP retry) is ready at main `68345cb6`.

- **2026-11-18** — Batch q2, q3 and q4 read. Their fixes are found-work,
  in review as #104–#107. The user chose rules for `26Q4-HARN-13` (a), `-15`
  (c) and `-19` (section). From q4's D4 call came `26Q4-HARN-32`/`-33`, found
  work after the committed scope, and the freeze waits on them if they land by
  2026-11-27.

- **2026-11-13** — Sprint 4 closed at 38/58 pts (committed 3/3), measured but
  not decided, archived to `archive/sprint-04-26Q4-01.md`. Sprint 5 opened
  2026-11-16 → 2026-11-27 at 11 committed points: the slice decision and the
  before-freeze cards. Gate B + Phase C move to the Sprint 6 pre-lock with
  `26Q3-HARN-25` and `-28`.

---

*Last Updated: 2026-12-11*
