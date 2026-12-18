# Sprint 7: Raise how many results the harness accepts

**Dates**: 2026-12-12 → 2026-12-19 (one week, before the holidays; Sprint 8 starts 2027-01-04)
**Quarter**: Q4 2026 · folder `26Q4-01`
**Program**: `docs/planning/calibration-program.md`, before Phase C
**Sprint Goal**: Get the number of **accepted results** back to batch q5's
level and then past it. An accepted result is a `verified_lean` artifact
that is kept in the foundation, and the goal statements those artifacts close.
Measure each change on the box against a fixed baseline, so Phase C freezes a
harness that produces work.

**Status**: 🔄 ACTIVE

> **Why this sprint exists.** Round `lms-26Q4-r01` (write-up #141) showed the
> harness at main `dda35b9` verifying **1 of 1,056** artifacts, against batch
> q5's 56 of 1,440. Phase C measures structure against capability, and with no
> accepted results it measures nothing. The user chose this focus on
> 2026-12-12. Gate B + Phase C move to Sprint 8.

> **Every sprint runs something on the server.** This one planned two rounds,
> `26Q4-HARN-34`'s confirmation round and then a round for whichever levers had
> landed, and ran them as seven smaller ones, `lms-26Q4-r02` to `-r08`, one
> question each. The user runs each runbook and sends the output back.

---

## Sprint 6 close-out (26Q4-01): 7/7 pts, closed early on a regression

| Metric | Value |
|--------|-------|
| Dates | 2026-12-08 → 2026-12-19 (closed early, 2026-12-12) |
| Delivered | **7** (100% of 7; `26Q4-HARN-32`, `-33`, `-20`) |
| Carried here | 0 pts; D1, D3, D4 and the freeze |
| Slice decision | ❌ not written; the D4 read is under way |
| Harness freeze | ❌ not frozen; it waits until the harness verifies again |

Full record: [`archive/sprint-06-26Q4-01.md`](archive/sprint-06-26Q4-01.md).

Velocity: **20.7 pts/sprint** over six sprints (0, 19, 40, 38, 20, 7).
Committed-scope delivery was 10/10, 3/3, 10/11 and 7/7 over the last four.
This sprint commits 2 over one week. More is carded from R1's read.

## Sprint 7 Summary

| Metric | Value |
|--------|-------|
| Committed points | 7: 2 at the start (`26Q4-HARN-34`), 5 added 2026-12-17 (`-35` 2, `-36` 2, `-37` 1) |
| Delivered | 5 of 7 (`-34`, #144; `-36`, #150; `-37`, #153) |
| Candidates | 6 levers below, plus stale Lean names from the 2026-12-17 census: 2 carded (`-35`, `-36`), 2 measured or covered, 1 explained at matched seeds, 2 open |
| Server runs | 5 read (`lms-26Q4-r02` to `-r06`); 2 to run (`-r07`, `-r08`) |
| Human read | D4 queue, 37 + 10 statements, unpointed (carried) |
| Window | 2026-12-12 → 2026-12-19; no sprint 2026-12-20 → 2027-01-03 |
| Track | Accepted results: verify rate and keep rate |
| Status | 🔄 ACTIVE |

## The measure

Every round in this sprint reads the same numbers on the same setup, so rounds
compare directly. The setup is track B, carried, committee mode with 3 groups
and 3 agents, 10 generations, a 3.5M-token ceiling, 32K thinking, and seeds
from 5001 (batch q5's, reused on purpose).

| Number | q5 arm c (`68345cb6`, 16 runs) | r01 arm c (`dda35b9d`, 16 runs) |
|---|--:|--:|
| Verified artifacts | 20 of 480 (4.2%) | 0 of 480 |
| Kept in the foundation at the end | 20 | 0 |
| Goal statements closed | 20 | 0 |
| First failure: a module that does not exist | 21% | 51% |

Since `26Q4-HARN-33` (#139, #140, merged 2026-12-12), a statement covered in
part stays open, so "statements closed" from R1 on does not compare directly
with q5 and r01. Accepted per run does.

**Accepted per run** (kept artifacts per run) is the headline. Statements
closed and the failure mix come next. Tokens and hours per run are read to
show what each accepted result costs.

## Committed

| Task | Points | Priority | Epic | Status | PR / Branch | Notes |
|------|--------|----------|------|--------|-------------|-------|
| 26Q4-HARN-34: The goal preamble names modules and declarations that exist | 2 | HIGH | HARN | ✅ COMPLETE | #144 | From `lms-26Q4-r01`. Track A/B's example `CategoryTheory.FiberedCategory.*` gets read as a module and a namespace that don't exist: 46% of failures. Merged 2026-12-17 (`fa5fed0`); `lms-26Q4-r06` read PREAMBLE FIXED, GAP REMAINS (#148) |
| 26Q4-HARN-35: A repair sees the whole Lean error, without the temp-file path | 2 | HIGH | HARN | 🔄 IN PROGRESS | #146 (draft) | `lms-26Q4-r04` read NO DIFFERENCE SHOWN (rescue 3 of 168 against r02's 2 of 166). Rebased onto main 2026-12-17 with the two fixes held for that read; needs its gate |
| 26Q4-HARN-36: The scheduler stops offering 02XK, which Mathlib has, and 0040, which never verifies | 2 | HIGH | HARN | ✅ COMPLETE | #150 | Gives 02XK and 02XM (in Mathlib) and withholds 0040; Mathlib's statements are left out of every progress figure (the user's call, 2026-12-17). Full gate GO at `9266e101`; merged 2026-12-17 (`5bc3834`). Its Outcome Demo, `lms-26Q4-r07`, is still to run, pinned at the merge |
| 26Q4-HARN-37: Tighten the goal's given and withheld tags after HARN-36's review | 1 | LOW | HARN | ✅ COMPLETE | #153 | The 9 non-blocking findings of `-36`'s gate, plus 4 from its own first gate. Fast gate GO at `5a1df900`; merged 2026-12-17 (`8285003`) |

## Candidates: levers on the accepted count

Each is carded from the evidence named here before it is worked. Card the
ones R1's failure table still supports. None is pointed.

| Lever | Evidence | Status |
|-------|----------|--------|
| Repair sees the whole Lean error, without the temp-file path prefix | Repair passes `error[:500]` (`lms/working_group.py:418`); each Lean error line starts with a ~60-character `$HOME/code/lms-box…/verify-temp/…lean` path | ✅ carded as `26Q4-HARN-35` |
| Measure the repair budget, then raise it | `max_repair_attempts = 2` (`lms/society.py:311`); q5 spent 2,770 repair turns on 1,440 artifacts, so nearly every artifact used both | ✅ measured: `lms-26Q4-r03` read KEEP 2 (a third attempt rescued 1, for 43% more tokens). Not raised |
| Groups get the real module names for their goal's area | Modules that don't exist were the first failure in 21–24% of q5's artifacts and 51% of r01's; #122 only names the nearest after the fact | ✅ covered by `-34` (#144) for track B: `lms-26Q4-r06` found 0 of 180 errors naming a fibred-category module Mathlib lacks (r01 86, r02 18) |
| Working groups are told their prerequisites' Lean declarations | Agreed in principle 2026-12-02; `DependencyGraph.to_prompt_context` exists and nothing calls it | 🔲 not carded |
| The scheduler stops offering tags that never verify | q5: 0040 failed 452 times with 0 verified; 63% of attempts went to 0040 and 02XN | ✅ `26Q4-HARN-36` merged (#150): 0040 withheld by name, and 02XK and 02XM given by Mathlib. A general rule is not carded. `lms-26Q4-r07` measures it |
| Explain the gap `-34` doesn't cover | Leaving out missing-module, `FiberedCategory` and REJECT failures leaves 126 r01 arm c artifacts, of which about 7 would have verified at q5's rate; 0 did | ✅ explained at matched seeds (2026-12-17): leaving out the statements Mathlib has (02XK, 02XM) and 0040, q5's arm c and `lms-26Q4-r06` each kept 1 artifact at seeds 5001–5006. 14 of q5's 20 accepted were 02XK |
| Repair is told the current name for a stale or invented Lean name | Census of r06's failing names (2026-12-17): Lean 3 names 27%, almost all `Functor.map_id'` and `map_comp'`; invented names 67%, and 53% of those survive a repair that shows the error | 🔲 not carded: `lms-26Q4-r08` replays 61 failed repairs with and without a hint first |

## Server runs

| Round | What | Status | Notes |
|-------|------|--------|-------|
| `lms-26Q4-r02` | R1, `-34`'s confirmation, first version | ✅ read 2026-12-13: NOT FIXED | Ghost modules 10%, preamble API misused in 43%, 2 of 180 verified; write-up #147 |
| `lms-26Q4-r03` | Repair budget, 2 against 3 attempts | ✅ read 2026-12-13: KEEP 2 | 1 rescued for 43% more tokens; #147 |
| `lms-26Q4-r04` | `-35`'s Outcome Demo, the whole Lean error in repair | ✅ read 2026-12-13: NO DIFFERENCE SHOWN | Rescued 3 of 168 against r02's 2 of 166; #147 |
| `lms-26Q4-r05` | Review's MODIFY replayed | ✅ read 2026-12-13: NO DIFFERENCE SHOWN | b = 3, c = 8; #147 |
| `lms-26Q4-r06` | R1 again, `-34` revised | ✅ read 2026-12-17: PREAMBLE FIXED, GAP REMAINS | Ghosts 0, misuse 5%, 3 of 180 verified; #148 |
| `lms-26Q4-r07` | `-36`'s Outcome Demo: arm c on 6 seeds at `5bc3834` | 🔲 to run | Reads accepted results outside 02XK, 02XM and 0040 against r06 and q5 (1 each) |
| `lms-26Q4-r08` | Hint replay of 61 failed repairs, 2 arms × 6 samples | 🔲 to run | Per class of name: HINT WORKS or NO EFFECT SHOWN. Decides whether the stale-name lever is carded |

## The decision (carried, the user's)

| Step | What | Owner | Status | Notes |
|------|------|-------|--------|-------|
| D1 | D4 read of the §1–§6 queue (37 statements) and §7's 10 | user | 🔄 IN PROGRESS | Not this sprint's goal. Carried so it is not lost |
| D3 | Restate or keep DoD 2's control bar | user | 🔲 PENDING | Likely "decisive N1 = 0" since #118 |
| D4 | Write the slice decision | Claude drafts, user decides | 🔲 PENDING | Waits on D1 |

## Open choices

| Choice | Owner | Status | Notes |
|--------|-------|--------|-------|
| The sprint's target for accepted per run | user | ✅ floor restated 2026-12-17 | Floor: q5's arm c at 0.31 a run over seeds 5001–5016, and 0.17 at 5001–5006, with Mathlib's statements (02XK, 02XM) left out. The old 1.25 counted them. Suggested bar: a round beats r06 at the same seeds |
| Serve this sprint's rounds with MTP | user | ✅ in use | Every round from `lms-26Q4-r02` to `-r08` serves with MTP (`lms-26Q4-r01`: ×2.18 the output speed, closures unchanged). Whether it is Phase C's default stays open |
| Thinking cap | — | ✅ KEEP 32K | `lms-26Q4-r01`'s call under the fixed rule (87% of tokens). Ask again only once closures are not rare |
| Track B: 026E before 026D | Claude, once the Stacks clone is here | 🔲 PENDING | Carried. It changes the goal file `-34` edits; land it separately |
| Which Claude model is the control arm | user | 🔲 PENDING | Carried; Phase C |

## Definition of Done

1. **`26Q4-HARN-34` is merged and R1 is read.** Arm c verifies near q5's rate
   at the same seeds, or the remaining gap is diagnosed in writing.
   *2026-12-17: ✅ #144 merged, and R1 read as `lms-26Q4-r06` (#148). The gap at
   seeds 5001–5006 was the statements Mathlib has (Sync Log, 2026-12-17).*
2. **The levers R1 still supports are carded**, and those that merge are
   measured together in R2 against R1's head.
   *2026-12-17: 🔄 `-35` and `-36` carded (`-37` is `-36`'s follow-up). Each
   lever got its own round, not a joint R2: `-36` merged and `lms-26Q4-r07`
   measures it; `-35` is a draft after `lms-26Q4-r04` showed no difference.*
3. **A sprint-end write-up** in `docs/results/` gives accepted per run,
   statements closed, cost per accepted result and the failure mix, for q5, r01,
   R1 and R2.
   *2026-12-17: 🔄 drafting `docs/results/2026-12-19-sprint-7.md` from the rounds
   pulled so far; r07 and r08 are added after their pull.*

## Risk register

| Risk | Mitigation | Task |
|------|------------|------|
| One week, two server rounds, and the box shared with other projects | R1 is small (4 runs, two packs). Build it the day `-34` merges. Use MTP if the user agrees | R1 |
| Several levers land at once and their effects can't be told apart | R2 gives each lever its own arm where it fits; otherwise say which effects are confounded | R2 |
| A lever raises verified work by making it easier, not better | Read the kept artifacts against their statements (`-32`'s review). Report REJECTs and partial covers beside the count | DoD 3 |
| Prompt text agents have never seen changes their output, as #123 did | Any change to what agents see goes through a box round before the next change builds on it | all |
| The holidays start after 2026-12-19 | No sprint runs from 2026-12-20 to 2027-01-03; Sprint 8 starts 2027-01-04 (the user, 2026-12-17). A round still running at the break is read when it is pulled, and counted to Sprint 7. A sprint that runs past its end gets a written reason, not a silent extension | — |

## Deferred — not this sprint

| Task | Points | Why |
|------|--------|-----|
| Gate B + Phase C (S1 / C9 / I9 / R9 + frontier control, ADR 0001, 0003) | TBD | Sprint 8 pre-lock. Entry-gated on the slice decision and the freeze |
| The harness freeze (Sprint 6's DoD 3) | — | After this sprint: freeze a harness that verifies |
| 26Q3-HARN-25, 26Q3-HARN-28 | 10 | Sprint 8, with Phase C |
| 26Q3-HARN-26: close leaves and auto-resolve parents | 5 | Sprint 8 pre-lock (`docs/planning/dag-phase.md`) |
| `-32`'s Outcome Demo: agreement with D4 grades on 31 saved artifacts | — | No card; nothing reads saved artifacts yet |
| #127: three merge cases a section can't fix | — | Deferred 2026-12-08; re-count on the first batch with `-33` |
| `mutual … end` in an artifact fails the merged build | — | Candidate card |
| 26Q4-HARN-38: Progress leaves out withheld tags, and the repair-error tests pin the second error | 1 | Sprint 8 (the user, 2026-12-17). Needs #146 merged first; its Outcome Demo is the first track B round on main |

Task cards follow the shared task-card template (`templates/task-card.md` in
the planning tooling). Cards for this sprint live under
`docs/planning/tasks/26Q4-01/`.

## Sync Log

- **2026-12-17, later** — The planning sections caught up with the rounds: Candidates,
  Server runs (`lms-26Q4-r02` to `-r08` in place of R1 and R2), MTP (in use in every
  round), the Definition of Done's status, and the break. Sprint 8 starts 2027-01-04
  (the user, 2026-12-17); no sprint runs 2026-12-20 → 2027-01-03.
  The user also decided, for the sprint write-up: the floor is restated as q5's 0.31 a run (0.17 at
  seeds 5001–5006); 0040 is left out of the statements that count, so 37 of 40 count (the code's
  `counted_definitions` still counts it, 38); cost per accepted result keeps every token, including
  those spent on Mathlib's statements; and the stale-Lean census may stay cited at its round-folder
  path for now. `-35` (#146): fix the cut note's count and wording, re-gate, then merge on r04's
  read, with the first track B round on main in Sprint 8 as the check of the merged version.
  `26Q4-HARN-38` (1 pt, Sprint 8) makes the code count 37 and tightens #146's past-500 tests.
- **2026-12-17** — `-34` merged (#144, `fa5fed0`) after `lms-26Q4-r06` read PREAMBLE FIXED,
  GAP REMAINS (#148). Three cards added: `-35` (#146, draft; `lms-26Q4-r04` read NO
  DIFFERENCE SHOWN), `-36` (#150; full gate GO; the user chose to leave Mathlib's statements
  out of every progress figure, and 02XM joins 02XK; merged 2026-12-17, `5bc3834`) and
  `-37` (#153, its gate's follow-ups; merged 2026-12-17, `8285003`). Delivered 5 of 7;
  `-35` (#146) is the one left.
  Excluding statements Mathlib has, q5's arm c and r06 each kept 1 artifact at seeds
  5001–5006, so the accepted gap at matched seeds was all Mathlib statements. Rounds
  `lms-26Q4-r07` (`-36`'s Outcome Demo) and `-r08` (a hint replay on stale Lean names)
  are built and wait for the box; `-r07` is pinned at `5bc3834`, since #150's branch
  was deleted when it merged. The Server runs table above still names R1 and R2: the
  rounds ran as `lms-26Q4-r02` to `-r06` instead.
- **2026-12-12** — Sprint 6 closed early at 7/7 pts (`-32`, `-33`, `-20`), not decided and
  not frozen, archived to `archive/sprint-06-26Q4-01.md`. Round
  `lms-26Q4-r01` showed the harness verifying 1 of 1,056 artifacts (#141). On
  2026-12-12 the user chose to open Sprint 7 on accepted results, 2026-12-12 →
  2026-12-19, at 2 committed points: `-34`. `-20` (#137) and `-33` (#139, #140)
  merged on the day of the close and count to Sprint 6. Gate B
  + Phase C move to Sprint 8, and every later sprint moves back one.

---

*Last Updated: 2026-12-17*
