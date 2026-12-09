# Sprint 5: Make the slice decision, and freeze the harness

**Dates**: 2026-11-16 → 2026-11-27 (two weeks; 2026-11-26 is a holiday)
**Quarter**: Q4 2026 · folder `26Q4-01`
**Program**: `docs/planning/calibration-program.md` — Phase B close, Phase C entry
**Sprint Goal**: Turn Sprint 4's measurements into **a written slice
decision**, and settle the rules that change the number Phase C reads, so the
harness can freeze at a named commit and Sprint 6 can run Phase C.

**Status**: 🔄 ACTIVE

> **Phase C is not in this sprint.** Gate B, the calibration run, `26Q3-HARN-25`
> and `-28` are the Sprint 6 pre-lock in `upcoming-sprints.md`. They start
> once DoD 1 and DoD 3 below are done.

> **Every sprint runs something on the server.** This sprint's are batch q2
> (built 2026-11-13, runs the weekend of 2026-11-14) and the §7 density run.
> The user runs the runbooks and sends the output back.

---

## Sprint 4 close-out (26Q4-01): 38/58 pts, measured, not decided

| Metric | Value |
|--------|-------|
| Dates | 2026-10-09 → 2026-11-13 |
| Delivered | **38** (66% of 58; committed 3/3) |
| Carried here | 10 pts across 4 tasks; 10 more (HARN-25, -28) carried to Sprint 6 |
| N1 density | ✅ measured. Slice decision ❌ not written; waits on the D4 read |

Full record: [`archive/sprint-04-26Q4-01.md`](archive/sprint-04-26Q4-01.md).

Every number Sprint 4's goal named exists: densities for core, ramification
and Neukirch Ch. I §1–§6, the control run, and a CVFN denominator from R5e.
The decision they feed is a human read of 37 statements, which Sprint 4 never
sized. It is this sprint's first row.

Velocity: **24.3 pts/sprint** over four sprints (0, 19, 40, 38). Sprints 3
and 4 committed 10 and 3; the rest was found-work. This sprint commits 11,
near the measured committed-scope rate, not the mean.

## Sprint 5 Summary

| Metric | Value |
|--------|-------|
| Committed points | 11 |
| Delivered | 10 of 11 committed (HARN-13, -15, -19, -24); found work 10 more (CHORE-06, -07, HARN-29, -30, -31) |
| Server runs | batches q2, q3, q4, q5 and the §7 density run read |
| Human read | D4 queue, 37 + 10 statements, unpointed |
| Stretch | 0 |
| Window | 2026-11-16 → 2026-11-27 |
| Track | Phase B close: slice decision, harness freeze |
| Status | 🔄 ACTIVE |

## The decision (the sprint goal)

| Step | What | Owner | DoD | Status | Notes |
|------|------|-------|-----|--------|-------|
| D1 | D4 read of the §1–§6 queue (37 statements) | user | 1 | 🔄 IN PROGRESS | Sheet: `references/neukirch-ch1/d4_queue_s01-s06.md` (untracked), ordered Group 3, 2, 1. The classifier never recognises a special case (Group 2: 0 N0), and 13 of its 22 N1 labels are wrong |
| D2 | §7 drafts elaborate and get a density, on the server | user runs | 1 | ✅ READ | Job 1084, 2026-11-29, pin `68345cb6`. 10 of 10 elaborate; N0 0, N1 4, INCONCLUSIVE 6; **decisive N1 0**, so all 10 go to D4 (sheet `references/neukirch-ch1/d4_queue_s07.md`, untracked). The hand sort puts 2 in Group 3 (7.3b, 7.5a); all 4 N1 labels are Group 1–2. Read in the q5 write-up |
| D3 | Restate or keep DoD 2's control bar | user | 2 | 🔲 PENDING | The control reads N0 10/52, INCONCLUSIVE 38, decisive N1 0. Either the bar becomes "decisive N1 = 0", or `26Q4-HARN-15` changes what the control can read |
| D4 | Write the slice decision | Claude drafts, user decides | 1 | 🔲 PENDING | Names the arc and its statements, or records "~zero, go to Phase E". The calendar for Sprints 6–8 follows from it |

## Carryover from Sprint 4

| Task | Points | Priority | Epic | Status | PR / Branch | Notes |
|------|--------|----------|------|--------|-------------|-------|
| 26Q4-HARN-13: Decide what a decisive N1 means at Gate 4 | 2 | HIGH | HARN | ✅ DONE | #111 | Before the freeze. **Option (a) chosen 2026-11-18:** during calibration no N1 counts without D4 review. Built in #111: Gate 4 now passes nothing on its own (the card's "choice working"). D4 verdicts, written per run in `review_log.json`, are what count, so CVFN and every Phase C arm read 0 until they exist |
| 26Q4-HARN-15: Name search can't read N0 without checking the statement | 3 | HIGH | HARN | ✅ DONE | #118 | Before the freeze. **Option (c) chosen 2026-11-18:** a name or Loogle hit reads INCONCLUSIVE now; N0 on Lean confirmation is a later card. All 10 control N0s came from name search, so D3's bar likely becomes "decisive N1 = 0". The card's Notes record a neighbouring `.{u}` label-token leak from #82's review |
| 26Q4-HARN-19: The merged foundation means what each artifact verified alone | 3 | HIGH | HARN | ✅ DONE | #128 | Before the freeze. **Section approach chosen 2026-11-18:** each artifact's own `section` carries its universe context, extending `26Q4-HARN-31`'s (#107). Starts after #105 and #107 merge |
| 26Q4-HARN-24: A tag closes only on an artifact that is that tag's statement | 2 | HIGH | HARN | ✅ DONE | #110 | From r6 (batch q1). Rule A (name match) chosen 2026-11-13; spec in the card. A renamed `Category` still passes rule A on 20 of track B's 40 tags; the coverage read (`-32`/`-33`) is what catches it |
| 26Q3-HARN-25: Proof sketches become open leaves | 5 | MEDIUM | HARN | ⏭ Sprint 6 | — | Not committed here. Phase C preparation |
| 26Q3-HARN-28: Theorem cards and statement pinning | 5 | MEDIUM | HARN | ⏭ Sprint 6 | — | Not committed here. Holds the ANT arc → goal converter; no ANT goal exists without it |

## Planned

| Task | Points | Priority | Epic | Status | PR / Branch | Notes |
|------|--------|----------|------|--------|-------------|-------|
| 26Q4-HARN-20: A search that fails reads as unavailable instead of raising | 1 | MEDIUM | HARN | 🔲 PENDING | #120? | Card on main since #101; its user story and criteria are still template text. #120 (audit, merged 2026-12-01) says it carries this card's fix; held until the card says what done means |

**Committed: 11 pts** (HARN-13 2, -15 3, -19 3, -24 2, -20 1).

## Found work

| Task | Points | Priority | Epic | Status | PR / Branch | Notes |
|------|--------|----------|------|--------|-------------|-------|
| 26Q4-CHORE-06: LMS jobs run on one GPU each, in up to four lanes | 2 | HIGH | CHORE | ✅ DONE | #104 | Batch q3 and q4 ran on it (pins `38da6dde`, `a0c98b77`) |
| 26Q4-HARN-29: The foundation keeps the imports its entries verified with | 2 | HIGH | HARN | ✅ DONE | #105 | From batch q2: 13 of 15 verified artifacts rolled back |
| 26Q4-HARN-30: Thinking is recorded, and its budget is a setting | 2 | HIGH | HARN | ✅ DONE | #106 | From batch q2: thinking was ~80% of output, unbounded |
| 26Q4-HARN-31: The foundation keeps the `open` and `variable` lines its entries verified under | 2 | HIGH | HARN | ✅ DONE | #107 | From batch q3: track B kept 0 of 25. Stacked on #105 |
| 26Q4-HARN-32: A verified artifact is read against its statement, part by part | 3 | HIGH | HARN | 🔲 PENDING | — | From batch q4. Attempted after the committed scope; carries to Sprint 6 if not landed |
| 26Q4-HARN-33: A statement covered in part stays open, and the next group extends it | 3 | HIGH | HARN | 🔲 PENDING | — | From batch q4. Needs `-32` and `-24`. Attempted after the committed scope; carries to Sprint 6 if not landed |
| 26Q4-CHORE-07: Three runs share one GPU, each in its own worktree | 2 | HIGH | CHORE | ✅ DONE | #112 | From batches q3/q4: a run used ≤10% of its GPU. Batch q5 runs on it |

Found work is not committed scope. `-32` and `-33` come from the user's D4
call on batch q4's 003T artifact (partial credit: the opening and condition
(2) of Definition 4.35.1, not (1)). They let a partial formalization stay
in the foundation as a step, rather than close its statement or be lost.

## Server runs

| Step | What | DoD | Status | Notes |
|------|------|-----|--------|-------|
| q2 | Batch q2: r7b, arms2, thr2, hang, at pin `05aebc22` on `batch/q2-pins` | 4 | ✅ READ | 2026-11-16, write-up #103. Promotion dropped artifact imports (13 of 15 verified rolled back), fixed by `26Q4-HARN-29` |
| R7 | Three groups on three tags (`stacks-kernel-track-b`), as q2's r7b | 4 | ✅ PASS | r7b's check passes: the chair listed three different tags and the groups worked them. q4's four runs pass it too |
| arms2 | Phase C arms rehearsal: C9, I9 ×9, S1, R9 with per-run seeds | 4 | ✅ READ | The runs are distinct (`26Q4-HARN-22` works) and only one `Category` class is left (`-23` works). The arms sit at the floor: C9 1, R9 1, the rest 0 |
| D2 | §7 density run | 1 | ✅ READ | Missed batch q5; ran alone as job 1084 on 2026-11-29. See the decision table |
| q3 | Batch q3: 7 runs in lanes, at pin `38da6dde` | — | ✅ READ | 2026-11-17, write-up #108. Track B kept 0 of 25 (promotion dropped the preamble), fixed by `26Q4-HARN-31` |
| q5 | Batch q5: §7 density (D2); track B in five arms, 48 runs three to a GPU (carried and reset at 16 seeds, 6 agents at 8, thinking 2K and 4K at 4 each); thr4 (MTP), at pin `68345cb6` | 1, — | ✅ READ | Ran 2026-11-23..25 without D2; write-up #115. Ratchet and population read null. Verdicts fixed before the run: ratchet (carried vs reset), population (6 vs 3 agents), and batch q4's kept/built-on read for the carried runs |
| q4 | Batch q4: the keep test, 4 × track B, 10 generations, at pin `a0c98b77` | — | ✅ READ | 2026-11-18, write-up #113. The foundation keeps work (checks pass; 27/27 q3 artifacts build on real Mathlib). The pre-committed read is KEPT AND BUILT ON, on one artifact that D4 gave partial credit. That led to `26Q4-HARN-32`/`-33` |

## Definition of Done

1. **The slice decision is written down** (Sprint 4's DoD 5). It names the
   chosen arc and its statements from the D4 read, or records "both ~zero,
   Phase C does not start, go to Phase E". The calendar for Sprints 6–8
   follows from it.
2. **DoD 2's control bar is settled**: kept and met, or restated with a reason
   (for example, decisive N1 = 0), in the slice decision.
3. **The harness freezes at a named commit.** `26Q4-HARN-13`, `-15`, `-19` and
   `-24` merged, or explicitly deferred past Phase C with the reason written
   down. The freeze SHA is the one Phase C runs. **The user decided on
   2026-11-18:** if `26Q4-HARN-32` and `-33` land by 2026-11-27, the freeze
   includes them. Otherwise the freeze moves into Sprint 6 with them, because
   without `-33` every statement closes on its first verified artifact and
   Phase C's ratchet read is near zero by construction.
4. **Batch q2 is read.** R7 has a result or a diagnosed failure; arms2 shows
   whether the I9 runs now differ.

Read the gate histogram's *shape*, not its total.

## Risk register

| Risk | Mitigation | Task |
|------|------------|------|
| The D4 read is the user's time, and the holiday week shortens the window | It is row D1, with an owner. Group 3 comes first, so a partial read still says the most | D1 |
| Rule choices for `-13`, `-15`, `-19` stall the freeze | Each card states its options. Ask early in the sprint; a choice deferred past Phase C is allowed if written down | DoD 3 |
| Found-work displaces the decision, as runs were displaced in Sprints 3 and 4 | New cards go to Sprint 6 unless they block DoD 1 or the freeze | — |
| q2 hangs in NCCL again | `26Q4-CHORE-05`'s ladder (base → no-custom-ar → no-p2p); the hang round tries every GPU pair | q2 |
| §7 can't elaborate locally | It runs on the server; do not rebuild the local library without the user's go-ahead (7.2 GB, disk 95% full) | D2 |

## Deferred — not this sprint

| Task | Points | Why |
|------|--------|-----|
| Gate B + Phase C (S1 / C9 / I9 / R9 + frontier control, ADR 0001, 0003) | TBD | Sprint 6 pre-lock. Entry-gated on DoD 1 and DoD 3 |
| 26Q3-HARN-25, 26Q3-HARN-28 | 10 | Sprint 6, with Phase C |
| 26Q3-HARN-26: close leaves and auto-resolve parents | 5 | Sprint 6 pre-lock (`docs/planning/dag-phase.md`) |
| 26Q3-HARN-06: D4 side-by-side review view | 3 | Needed before Phase D |
| 26Q3-HARN-08: agents emit Lean 3, not Lean 4 | 2 | **Re-evidence or close.** Still no evidence the defect exists |
| 26Q4-HARN-10: gated best-practice layer | 5 (placeholder) | Depends on `26Q3-HARN-28` |

Task cards follow the shared task-card template (`templates/task-card.md` in
the planning tooling). Cards for this sprint live under
`docs/planning/tasks/26Q4-01/`.

## Sync Log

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

*Last Updated: 2026-12-08*
