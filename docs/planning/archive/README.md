# Sprint archive

Closed sprints, one file per sprint. Naming: `sprint-<NN>-<quarter-folder>.md`,
where `<NN>` is the project-internal sprint number and `<quarter-folder>` matches
the task-card folder under `docs/planning/tasks/`.

Created 2026-08-12 during the Sprint 2 close. Sprint 1 was archived
retroactively at the same time — it was never formally closed, and its close-out
lived inside `current-sprint.md`.

## Sprints

| # | Folder | Sprint | Dates | Planned | Delivered | % | File |
|---|--------|--------|-------|--------:|----------:|--:|------|
| 1 | `26Q2-01` | ANT shakedown + local serving | 2026-06-16 → 2026-06-27 | 24 | 0 | 0% | [sprint-01-26Q2-01.md](sprint-01-26Q2-01.md) |
| 2 | `26Q3-01` | Make the harness incapable of lying | 2026-07-27 → 2026-08-07 | 41 | 19 | 46% | [sprint-02-26Q3-01.md](sprint-02-26Q3-01.md) |
| 3 | `26Q3-01` | Find out whether a calibratable slice exists | 2026-08-10 → 2026-09-04 | 43 | 40 | 93% | [sprint-03-26Q3-01.md](sprint-03-26Q3-01.md) |
| 4 | `26Q4-01` | Get the number Sprint 3 was for | 2026-10-09 → 2026-11-13 | 58 | 38 | 66% | [sprint-04-26Q4-01.md](sprint-04-26Q4-01.md) |
| 5 | `26Q4-01` | Make the slice decision, and freeze the harness | 2026-11-16 → 2026-11-27 | 27 | 20 | 74% | [sprint-05-26Q4-01.md](sprint-05-26Q4-01.md) |
| 6 | `26Q4-01` | Decide the slice, and freeze the harness | 2026-12-08 → 2026-12-12 | 7 | 7 | 100% | [sprint-06-26Q4-01.md](sprint-06-26Q4-01.md) |

## Velocity tracking

| Sprint | Planned | Delivered | % | Notes |
|--------|--------:|----------:|--:|-------|
| 1 | 24 | 0 | 0% | Scaffolded, never worked. No executable first step — the one task marked IN PROGRESS had a PENDING hard dependency |
| 2 | 41 | 19 | 46% | Planned at 24; 17 pts added mid-sprint, all real defects found by running on the box. Ran 5 days past its end date |
| 3 | 43 | 40 | 93% | Committed 10, all delivered by day 10; 33 pts of found-work added, 30 delivered. **Goal not met**: the DoD server runs never ran. Closed 35 days late, across a month with no box |
| 4 | 58 | 38 | 66% | Committed 3, delivered. 55 pts added (18 found-work cards, 5 Phase C preparation), 35 delivered. **Measured, not decided**: densities, control and CVFN denominator exist; the slice decision waits on the D4 read |
| 5 | 27 | 20 | 74% | Committed 11, delivered 10; 16 pts of found work, 10 delivered. **Goal not met**: the rules Phase C reads are built, but the slice decision waits on the D4 read and the freeze on `-32`/`-33`. Closed 11 days late |
| 6 | 7 | 7 | 100% | Committed 7, delivered 7 (`-32`, `-33`, `-20`; the last two on the day of the close). **Goal not met**, and **closed early** (2026-12-12, by the user's choice): round `lms-26Q4-r01` showed the harness at `dda35b9` verifies 1 of 1,056 artifacts, so there was nothing to freeze |

**Average delivered: 20.7 pts/sprint** over 6 sprints (0, 19, 40, 38, 20, 7).

Five uneven data points do not make a forecast; treat `/sprint-forecast` as
indicative only. Sprints 3 and 4 committed 10 and 3 and delivered 40 and 38,
mostly found-work, over 61- and 36-day windows. Sprint 5 committed 11 and
delivered 20, half of it found work, over 23 days.
Sprint 2's 46% is also measured
against a denominator that grew 71% mid-sprint — against the *original* 24-pt
plan it delivered 11 pts of planned work, also 46%.

## Summary

| Metric | Value |
|--------|-------|
| Sprints closed | 6 |
| Total points planned | 200 |
| Total points delivered | 124 |
| Overall delivery rate | 62% |

## Key milestones

| Date | Milestone | Sprint |
|------|-----------|--------|
| 2026-08-10 | **The Lean oracle went live.** Mathlib + vLLM up on the 4×H100 box; first end-to-end run against a real verifier | 2 |
| 2026-08-10 | **First `verified_lean` artifact in project history** — `verifier.kind: real`, `mathlib_rev` pinned. Gate B-minus green | 2 |
| 2026-08-10 | **First observed cross-generational reuse** — a gen-2 agent cited a gen-1 result and its import elaborated (`shakedown_3x3_d`) | 2 |
| 2026-08-10 | **The mock verifier can no longer write `verified`** — the root cause of every retracted roadmap number is closed | 2 |
| 2026-08-19 | **All five machine gates exist in code** — T2/T4, novelty N0/N1, per-statement cost | 3 |
| 2026-08-20 | **Committee mode runs end to end on the box** (Checkpoint 8, `committee_smoke_e`); first verified committee reuse, uncited (`committee_yolo_a`) | 3 |
| 2026-09-09 | **The repo runs CI for the first time**, test suite and real Lean verifier | 3 |
| 2026-11-07 | **First valid N1 density reading**, with a control that can fail (R4b at #82): control N1 4/52, core 6/20, ramification 7/21, decisive 0 | 4 |
| 2026-11-09 | **First CVFN denominator from a real run** (R5e): vLLM serving at TP=2 on the restored box | 4 |
| 2026-11-18 | **The foundation keeps verified work, and a later artifact builds on it** (batch q4's keep test, #113) | 5 |

Not yet reached: **Gate A** as written (the control reads N0 10/52, not
"essentially all"; decisive N1 is 0), **Gate B** (one artifact through all
five machine gates), and **the slice decision**, which waits on the D4 read.
The slice decision is carried into Sprint 7 as the user's rows. The harness freeze
waits until the harness verifies again (Sprint 7's goal), and Gate B is Sprint 8's.

---

*Last Updated: 2026-12-12*
