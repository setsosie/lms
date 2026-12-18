# Upcoming sprints & program roadmap

> ## ⚠️ SUSPENDED 2026-07-24 — do not cite the numbers below
>
> A repo audit found that this roadmap's governing inputs — **~50 statements per
> WC cycle** and **~400–500K tokens per cycle**, both marked "observed" in
> *Fixed quantities (high confidence)* — derive from `experiments/stacks_ch4_phase1`,
> a run verified by `MockLeanVerifier`'s regex rather than by Lean. Every run that
> used a real verifier landed at **0–6% verification** and **0.0 reuse**, and
> produced only N0 (already-in-Mathlib) content. The 15-agent run spent **9.0M
> tokens for ~2 verified artifacts**.
>
> Consequently the derived quantities — ~230–280 WC cycles, the cost figures, all
> three timeline scenarios, and the "~3–4 months" bottom line — are **unsupported**.
> They are not known to be wrong; they are known to rest on nothing.
>
> Evidence: `docs/planning/2026-07-24-feasibility-assessment.md`.
> Replacement plan: `docs/planning/calibration-program.md` — 10 weeks to one
> measured cost-per-verified-faithful-novel statement (CVFN), which regenerates
> this file's inputs or kills the program.
>
> **The phased roadmap and critical path below remain structurally sound** — the
> dependency order (kernel → ART+CNF → Stacks) is unaffected by the calibration
> error. It is only the rates and dates that are suspended.

Forward planning for LMS. The committed, parsed sprint is always
`current-sprint.md`; this file is the broad multi-sprint roadmap and the
next-sprint pre-lock. Generated 2026-06-18.

> **Execution policy (applies to the whole roadmap): local-first.** All agents
> run on self-hosted OSS models; model APIs are a deliberate escape hatch used
> only when local hits a defined roadblock. See `current-sprint.md` →
> *Execution environment*. Consequence: **$ ≈ GPU box wall-clock (≈ $0 if you own
> the hardware); the binding constraint is throughput, not token price.** API
> spend is incurred only on hard sub-tasks routed out by the escape hatch.

---

## Sprint overview

| # | Sprint | Dates | Phase | Planned | Delivered | Status |
|---|--------|-------|-------|--------:|----------:|--------|
| 1 | ANT shakedown + local serving | 2026-06-16 → 2026-06-27 | 0 | 24 | 0 | ✅ Complete (0%) |
| 2 | Make the harness incapable of lying | 2026-07-27 → 2026-08-07 | A | 41 | 19 | ✅ Complete (46%) |
| 3 | Find out whether a calibratable slice exists | 2026-08-10 → 2026-09-04 | B | 43 | 40 | ✅ Complete (93%, goal not met) |
| 4 | Get the number Sprint 3 was for | 2026-10-09 → 2026-11-13 | B | 58 | 38 | ✅ Complete (66%, measured, not decided) |
| 5 | Make the slice decision, and freeze the harness | 2026-11-16 → 2026-11-27 | B → C | 27 | 20 | ✅ Complete (74%, not decided, not frozen) |
| 6 | Decide the slice, and freeze the harness | 2026-12-08 → 2026-12-12 | B → C | 7 | 7 | ✅ Complete (100%, not decided, not frozen; closed early on a regression) |
| 7 | Raise how many results the harness accepts | 2026-12-12 → 2026-12-19 | B | 2 | — | 🔄 Active |
| 8 | Gate B + the calibration run | 2027-01-04 → TBD | C | TBD | — | 🔲 Pre-locked |
| 9 | Human D4 review | TBD | D | TBD | — | 🔲 Planned |
| 10 | Verdict | TBD | E | TBD | — | 🔲 Planned |
| 11 | Probe set, baseline, washout probe | TBD | After E | 10 | — | 🔲 Proposed |
| 12 | Best-of-k and coordinator–worker arms | TBD | After E | 8 | — | 🔲 Proposed |
| 13 | Promptbreeder | TBD | After E | 8 | — | 🔲 Proposed |
| 14 | Bred prompt × organization | TBD | After E | TBD | — | 🔲 Proposed |
| 15+ | Soft-prompt evolution | TBD | After E | TBD | — | 🔲 Proposed |

See [After Sprint 10](#after-sprint-10-proposed-2026-11-05-renumbered-2026-12-12).

**Renumbered at the Sprint 6 close (2026-12-12).** Round `lms-26Q4-r01`
showed the harness at `dda35b9` verifying 1 of 1,056 artifacts (batch q5: 56
of 1,440), so Sprint 6 closed early without a freeze. Sprint 7 raises the
accepted count, and the freeze follows it. The Phase C pre-lock and every later
sprint move back one. The user chose this on 2026-12-12.

**Renumbered again at the Sprint 5 close (2026-12-08).** Sprint 5 settled
the rules but neither wrote the slice decision nor froze the harness, so
Sprint 6 finishes both, with `26Q4-HARN-32`/`-33` in the freeze. The Phase C
pre-lock and every later sprint move up by one. The user chose this on
2026-12-08.

**Renumbered at the Sprint 4 close (2026-11-13).** Sprint 4 measured the
densities but did not write the slice decision, so Sprint 5 makes it and
freezes the harness. The Phase C pre-lock and every later sprint move up by
one.

**Re-plan pending (2026-10-09).** Sprint 3 closed 35 days late with its server
runs unrun, and the 2026-09-30 verdict date passed with Phases C–E not started.
Sprint 4 now carries those runs, so Phase C moves to Sprint 5 and D and E shift
one sprint each. All dates from Sprint 4 on are TBD until Sprint 4's DoD 1
(measured N1 density) exists.

Closed sprints: [`archive/README.md`](archive/README.md). Velocity across the
six closed sprints is **20.7 pts/sprint** (0, 19, 40, 38, 20, 7). Uneven data,
not a forecast: Sprints 3, 4, 5 and 6 committed 10, 3, 11 and 7, and the rest
was found-work.

## Two standing rules (adopted 2026-08-12)

1. **Sprints are sized to real capacity, not to the calendar.** Sprint 2 planned
   24, grew to 41, delivered 19 — in three bursts separated by 12 dead days.
   Commit near the measured 9.5 pts/sprint and let a long window be a long
   window; a 26-day sprint at 10 points is an honest plan, not an idle one.
2. **Every sprint runs something on the server.** At least one Definition-of-Done
   item must be a real run on the 4×H100, not a unit test. Every consequential
   defect found in Sprint 2 — `-09`, `-10`, `-11`, `-13` — came from running the
   harness, and none of them came from reading it. A sprint with no run is a
   sprint whose assumptions went unchecked.

**Calendar warning.** Sprint 3's extension to 2026-09-04 consumed the schedule's
remaining slack. Phase C now starts 2026-09-07 and Phases D and E are compressed
to 5 and 3 days. The 2026-09-30 verdict date has no buffer left — if Sprint 3
slips, the verdict date moves rather than D and E compressing further.
*It slipped (closed 2026-10-09), so the verdict date moves; see the re-plan
note under the sprint overview.*

## The honest headline

Total **effort** is fairly well-known; **wall-clock is not yet calibrated** —
and calibrating it is exactly what the ANT shakedown (`26Q2-ANT-01`) is for.
Until one real WC cycle on the *local* stack reports tokens + wall-clock + lemma-
reuse, every calendar date below is an estimate on assumed throughput. Fixed
quantities are stated precisely; time quantities are scenario ranges.

## Fixed quantities (high confidence) — ⚠️ two rows retracted

| Quantity | Value | Source |
|---|---|---|
| Novel statements after Mathlib (all 3 texts) | ~11,600–14,000 | committee synthesis — **stands** (independent of the calibration error) |
| ~~Statements per WC cycle~~ | ~~~50~~ | ❌ **RETRACTED** — from a mock-verified run; real-verifier runs produced 0–2 per run, all N0 |
| ~~**→ Total WC cycles**~~ | ~~**~230–280**~~ | ❌ **RETRACTED** — derived from the retracted row above |
| ~~Tokens per WC cycle~~ | ~~~400–500K~~ | ❌ **RETRACTED** — real-verifier runs ranged 446K–8.99M per run |
| Formalization cost — **local-first** | ≈ box wall-clock (~$0 if owned; ~$1.4–3.4K if renting @ $12/hr) | cost-model config B |
| Formalization cost — *if it were all API* | ~$2,000–3,000 (Opus) | reference only |
| Genome arm, full 500-gen run (self-hosted) | ~$1,700 / ~142 wall-hrs | `scratch/cost_model.py` |

## Phased roadmap (gated milestones)

| Phase | Scope | WC cycles | Gate to advance |
|---|---|---|---|
| **0 — Shakedown** *(current — now the Q3 calibration program, Phase B)* | INFRA-01 local serving → ANT Ch. I core arc on local LLM | 2–3 | Pipeline metrics healthy (not math coverage) → **calibrates everything below** |
| **1 — Shared kernel** | Spectral sequences + fibred cats + core algebra (3-way parallel) | ~7–10 (~350–500 stmts) | Spectral sequences compile = acid test; unblocks all 3 texts |
| **2 — ART + CNF** | 1,383 + 800 stmts (post-Mathlib); p-adic bridge shared | ~30–45 | CNF needs OCR of `cnf_2nd.pdf` first |
| **3 — Stacks** | ~85% of the corpus, the long tail | ~180–220 | bulk parallel formalization; watch for the reuse phase transition |
| **∥ Genome arm** | SPG: INFRA serving → diversity gate → evolution → QD | independent | each gate; off the formalization critical path |

## Timeline scenarios — ⚠️ VOID

> All three scenarios below multiply the retracted "~230–280 cycles" figure by an
> assumed concurrency. Both factors are unmeasured, so the products carry no
> information. Retained only to show what was assumed. **The `~3–4 months`
> headline came from this table and should not be repeated anywhere.**
>
> Note also that the "high lemma-reuse" premise of the Aggressive column has
> **measured reuse of 0.0** in every real-verified run to date. The phase
> transition has not merely failed to fire; at a ~3% per-statement success rate
> there is not yet enough verified material for reuse to be a meaningful quantity.

Free variable: **parallel WCs × wall-clock per cycle**, both of which the
shakedown measures. The project thesis (population size matters) argues for high
parallelism — and local-first means parallelism is capped by GPU box capacity,
not by API rate limits or budget.

| Scenario | Parallel WCs | Effective rate | ~230–280 cycles → |
|---|---|---|---|
| **Conservative** | 3–4 concurrent, slow compile-debug loops | ~8–12 cycles/wk | **~6–9 months** |
| **Moderate** | 6–8 concurrent | ~20–30 cycles/wk | **~3–4 months** |
| **Aggressive** | 12+ concurrent, high lemma-reuse | ~40–50 cycles/wk | **~6–10 weeks** |

**The wildcard is the phase transition.** Core hypothesis: lemma-reuse rate jumps
discontinuously past a critical mass. If it fires during Stacks (Phase 3, the
tail), the aggressive column becomes realistic and the back ~180 cycles go much
faster than the front. If it never fires (ratchet failure), conservative holds.
**Phase 3 is where both the science and the schedule are decided.**

Local-first caveat on the schedule: if the local model is materially weaker than
Opus, expect *more* compile-debug iterations per cycle (slower wall-clock) and
more escape-hatch routing on hard statements. The shakedown will quantify this
penalty directly — it's the first thing its metrics will show.

## Critical path

```
INFRA-01 ─→ ANT shakedown ─→ Shared kernel (spectral seq) ─→ ART+CNF ─→ Stacks (85%, the tail)
[local serve]  [calibrates]      [unblocks all 3]                        [phase transition?]
                    │
   genome: INFRA serving → SPG-01 → SPG-02 gate ─→ evolution   (parallel, off critical path)
```

- **Nearest hard dependency:** spectral sequences (zero Mathlib coverage) gates
  all three texts — first real math risk after the shakedown.
- **Queue early (async):** OCR of `cnf_2nd.pdf` — blocks the CNF half of Phase 2.
- **Not the constraint:** money. **The constraints are wall-clock throughput, the
  reuse phase-transition, and local-model capability** (escape hatch absorbs the last).

## Pre-locked Sprint 8 — Gate B + Phase C (starts 2027-01-04)

> **Re-labelled at the Sprint 6 close (2026-12-12).** Sprint 7 became the
> accepted-results sprint, so this moved from 7 to 8. `26Q4-HARN-32`, `-33` and
> `-20` merged in Sprint 6; the new `-34` is Sprint 7's. The entry
> condition below now also needs a harness that verifies: the freeze waits on
> Sprint 7.

> **Re-labelled at the Sprint 5 close (2026-12-08).** Sprint 6 became the
> slice decision and the freeze, carried from Sprint 5, so this moved from 6
> to 7. `26Q4-HARN-13`, `-15`, `-19` and `-24` merged in Sprint 5;
> `26Q4-HARN-32`, `-33` and `-20` are Sprint 6's. `26Q3-HARN-25` and `-28`
> carry here.
>
> **Re-labelled again at the Sprint 4 close (2026-11-13).** Sprint 5 became
> the slice decision and the harness freeze, so this moved from 5 to 6.
> `26Q4-HARN-13`, `-15` and `-19` below are now Sprint 5's; `-14` merged
> (#92); `26Q3-HARN-03`, `-27`, `26Q4-HARN-03` and `-04` merged in Sprints 3
> and 4. `26Q3-HARN-25` and `-28` carry here from Sprint 4.
>
> **Re-labelled at the Sprint 3 close (2026-10-09).** This was Sprint 4's
> pre-lock. Sprint 4 became the Sprint 3 server runs, so this content moved
> here unchanged. Dates inside it, such as the 2026-09-07 harness freeze and
> Phase D opening 2026-09-21, are from the old calendar and get re-set at the
> re-plan.

Back to normal sprint length. Carries the Gate B work Sprint 3's 10-point ceiling
could not fit, then runs the calibration itself. Detail in
`calibration-program.md` §3, Phase C; the committed form lands in
`current-sprint.md` at the Sprint 6 close.

- **`26Q3-HARN-03`** (5) — T2/T4 machine gates, cut from Sprint 3. **Gate B
  cannot go green without it**, so it comes first.
- **Gate B** — one artifact through all five machine gates, end-to-end on the box.
  Was Sprint 3's goal; moved here by the capacity re-scope of 2026-08-12.
- **`26Q4-HARN-13`** (2) and **`26Q4-HARN-14`** (2) — before the harness freezes:
  what a decisive N1 means at Gate 4, and telling an exhausted `exact?` from a
  miss. Both change the number Phase C reads. (`-13` decided 2026-11-18: during
  calibration no N1 counts without D4; CVFN and the arm comparison count only
  statements D4 signed off in each run's review log.)
- **`26Q4-HARN-15`** (3) — also before the freeze: a matching name stops being
  enough to read N0. All 10 control N0s at the 2026-11-04 run came from name
  search, so this also changes what the control can show.
- **`26Q4-HARN-19`** (3) — also before the freeze: a statement can change meaning
  once merged, with the merged file still compiling. CVFN counts what's in the
  foundation, so this bears on the number Phase C reads.
- **Slice**: ~20-statement contiguous arc from Neukirch ANT Ch. I, chosen from
  Sprint 3's **measured** N1 density over both candidate arcs. See §4 — the
  currently-decided Ch. I core arc is probably the wrong choice, because
  Minkowski, class-number finiteness and Dirichlet units are all in Mathlib.
- **Configs (amended 2026-09-04, `decisions/0001-*.md`)**: two arms, same
  slice, same harness (frozen at the 2026-09-07 state of `main`), same
  accounting. *Local arm*: Qwen3.6-27B-FP8 at 1 and 9 agents. *Control arm*:
  one frontier API model at 9 agents, then 1 if budget remains. Yields CVFN,
  the population-size comparison, and the model-vs-harness attribution.
- **Budget**: 2M tokens per local config (4M, hard-capped); the control arm is
  capped at $300 with tokens recorded. A config that exhausts its budget at
  zero verified statements is a result — record and stop.
- **`26Q4-HARN-38`** (1) — carded 2026-12-17: a run's progress leaves out withheld
  tags, so `status.json` counts track B's 37 statements as the write-ups do, and
  #146's past-500 tests pin the second error. Its Outcome Demo is the first track B
  round on main, which also checks #146's merged repair-error text.
- **`26Q3-HARN-25`** (5) — proof sketches: a group's conditional proof becomes
  open leaves with exact statements in the task graph instead of a failed
  artifact. **Candidate, not committed**: Phase C's harness is frozen at
  2026-09-07; if this is not merged by then it is the first harness variant
  measured *after* the calibration, not a reason to delay it.
- **The DAG phase** (`dag-phase.md`, 2026-09-05) — the Prove2Me/Stacks
  statement-DAG model, three cards in order:
  - **`26Q3-HARN-27`** (3) — source-anchored dependency edges. Every goal's
    graph today is a *chain* (one AVAILABLE task at a time, measured on all
    seven registered goals), so no committee run has ever had two distinct
    tasks to allocate and the 9-agent arm would measure one large group on
    one statement. **Decision for the user**: land it before the 2026-09-07
    freeze (recommended — a defect repair, data plus one `from_goal` branch)
    or hold it with the rest of the phase.
  - **`26Q3-HARN-28`** (5) — theorem cards and statement pinning; includes the
    ANT arc → goal converter Phase C's slice file needs.
  - **`26Q3-HARN-26`** (5) — closing leaves and parent auto-resolution, Part 2
    of `-25`.
  `-28` and `-26` are the post-freeze **harness variant**: the same slice and
  budget run a third time, giving the model × harness cell the Prove2Me paper
  defers. `-29` (agent-authored cards) and `-30` (search-before-propose) are
  named in `dag-phase.md` and not carded.
- **Gate C**: ≥1 statement clears all five machine gates in at least one config.
  If zero across all three, the finding is "the pipeline cannot produce novel
  verified Lean at current capability" — skip to Phase E and publish that. A
  legitimate go/no-go outcome, not a failure of the plan.
- Carries `26Q3-HARN-06` (D4 side-by-side review view) — Phase D opens
  2026-09-21 under the revised calendar, and a bad review format would make
  Phase D measure the wrong thing.
- **Amended 2026-10-30 (`decisions/0003-*.md`, Accepted)** — Phase C's local
  arm becomes S1 / C9 / I9 / R9 at 2M each (8M, up from 4M), run sequentially.
  Two cards enter this pre-lock:
  - **`26Q4-HARN-03`** (3) — arm-comparison report: pooled isolated arm,
    distinct-statement denominators, paired per-statement tests. Report-only.
  - **`26Q4-HARN-04`** (2) — `--reset-each-generation`, producing R9. Defaults
    off, so the other arms run the frozen behaviour.
  Queued behind Phase C, not in this pre-lock: the organization sweep's cards
  `26Q4-HARN-05` (best-of-k), `-06` (coordinator–worker), `-07` (swarm, 2
  parts) and `-08` (provider pool), staged in `org-structures.md`.
  Card amendments the same day, not Phase C blockers: `26Q4-EVO-03`
  (survivors re-evaluated; winner vs control on fresh confirmation runs;
  repeatability gate) and `26Q3-HARN-06` (blinded D4 decoys and a
  per-statement correspondence record).

**Sizing note**: `26Q3-HARN-03` + Gate B + Phase C exceeds a lighter-sprint budget.
The 3-agent local config is already cut (ADR 0001) — 1 and 9 test the
population-size hypothesis at its extremes. Decide any further cut at Sprint 8
planning with Sprint 6's slice decision in hand.

**Entry condition**: the written slice decision (Sprint 6's DoD 1, carried) and
the harness frozen at a named commit (Sprint 6's DoD 3, after Sprint 7 restores
the accepted count). Sprint 4 measured the densities. If the
slice decision reads ~zero, **do not start Phase C**; go straight to Phase E
and write up "CVFN undefined at current scope."

**The 2026-08-21 API-fallback pre-commitment is resolved (2026-09-04,
`decisions/0001-phase-c-model-harness-control.md`).** It does not fire as a
swap; the $300 funds the frontier control arm above.

## After Sprint 10 (proposed 2026-11-05, renumbered 2026-12-12)

Provisional: the order depends on Phase E's verdict, and no dates are set. Phase
C now compares model and organization; this adds the prompt as a third factor.

| Sprint | Work | Server run | Why here |
|---|---|---|---|
| 11 | `26Q4-HARN-11` probe set (5), `26Q4-HARN-12` committee prompts (2), `26Q4-SPG-01` washout probe (3) | Hand-written prompt on every probe, including Yoneda; washout probe | Several experiments score on the probes, and the washout probe can stop the soft-prompt arm cheaply |
| 12 | `26Q4-HARN-05` K9 (3), `26Q4-HARN-06` W9 (5) | Stage 1 of `org-structures.md` | Cheap, and retries that Lean selects among may explain much of any gain |
| 13 | `26Q4-EVO-02` (3), `26Q4-EVO-03` (5) | Repeatability gate, first breeding generations | Needs the probes |
| 14 | Hand-written vs bred prompt × S1 vs best organization | The 2×2 comparison | What a better prompt buys compared with better structure |
| 15+ | `26Q2-SPG-03`, `26Q4-SPG-02`, `26Q2-SPG-01`, `26Q2-SPG-02`, `26Q4-SPG-03`; optionally `26Q4-SPG-04` | Serving, diversity, then evolution on the probes | Reuses the probes and fitness harness |

Fixed so far:
- **Probes come from the Stacks category chapter.** This does not settle Phase
  C's slice.
- **The token cap comes from Sprint 11's baseline.**
- **The breeder is the strongest open model that fits on the server, with a
  documented training cutoff before 2026-11-04,** the day Axiom's Stacks library
  was released. The rule covers evaluated models on Stacks slices too. A release
  date alone does not establish a cutoff.
- **Evolution is the main soft-prompt experiment.** Gradient tuning
  (`26Q4-SPG-04`) is an optional comparison and start population, not a gate.

Branches:
- **If Gate C is zero:** that may only mean nothing novel was verified. Probes
  need no novelty, so Sprint 11 can still run. If even easy probes fail, stop as
  `calibration-program.md` §7 says.
- **If C9 does not beat I9:** P9 moves up beside K9, per `org-structures.md`.
- **If the washout probe fails:** the soft-prompt arm stops before serving work,
  and the choice is per-layer prompts, steering vectors or a write-up.

Later, on results: the budget ladder, population studies, P9, H9, islands, and
the text × soft comparison.

**Merging soft prompts** (`scripts/research/soft_prompt_merge_sim.py`, synthetic
embeddings): repeated averaging collapses unrelated parents to one point but
holds its size among relatives, and in a toy search 3–5 parents beat 2. Genome
size mattered more than any operator: at 32,768 values, 500 noisy evaluations
found essentially nothing. Detail in `26Q4-SPG-02`.

### Superseded pre-lock (Sprint 2 — draft) — ✅ RESOLVED 2026-07-24

This section offered three branches. **The third one fired.**

> *"If shakedown reveals a pipeline problem → a fix-the-pipeline sprint instead;
> do not advance to the shared kernel until metrics are healthy."*

The audit found the pipeline problem before the shakedown ran: verification
itself was not trustworthy, so "metrics are healthy" could not have been assessed.
Sprint 2 was therefore the fix-the-pipeline sprint — see
[`archive/sprint-02-26Q3-01.md`](archive/sprint-02-26Q3-01.md). Credit where due:
this file's own gating logic called it correctly.

Deferred branches, unchanged and still queued behind a green calibration:

- Phase 1 shared kernel: `SK-01` spectral sequences (acid test), `SK-02` fibred
  categories + descent, `SK-03` core algebra — 3-way parallel.
- Genome arm `SPG-01/02/03` — pushed to Q4. Its fitness function *is* proof
  success; evolving against a signal that is ~0 for every genome is a flat
  landscape by construction.
  **Update 2026-08-28**: the evolution arm now starts in *text space* —
  `26Q4-EVO-01/02/03` (prompt override hook: landed; fitness harness;
  promptbreeder loop with a strong breeder model, one LMS run per
  evaluation). Rationale: no serving-side work, works against any provider,
  genomes are readable, and an LLM mutation operator is far more
  sample-efficient per (expensive) evaluation than Gaussian noise on a
  simplex. SPG stays queued behind it as the continuous-genome successor;
  the flat-landscape caveat applies to both, which is why EVO-02's fitness
  carries partial credit and EVO-03 has an explicit stop-and-report gate.

## Bottom line — ⚠️ REPLACED 2026-07-24

~~If the shakedown proves the pipeline on local LLMs and the reuse transition fires,
**~3–4 months** is the realistic target for the full three-text program, with a
credible path to ~6–10 weeks and a downside of ~6–9 months if reuse stays linear
or the local model needs heavy escape-hatch support.~~

**Current bottom line**: there is no defensible timeline for the three-text
program, because there is not yet a single measured data point on the cost of a
verified *novel* statement. The Q3 calibration program exists to produce exactly
one number (CVFN) by **2026-09-30**. *That date passed with Phases C–E not
started; the re-plan waits on Sprint 6's slice decision.* Three outcomes, all
acceptable:

| Outcome | Consequence |
|---|---|
| CVFN decent | Re-derive this file's rates from real inputs and restart the program |
| CVFN bad but finite | Pipeline works, is uneconomic → scope to one tractable target, publish the calibration |
| CVFN undefined (zero N1) | Thesis untestable at current capability → write it up and shelve |

Until then this file forecasts nothing. See `docs/planning/calibration-program.md`.
