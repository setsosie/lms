### 26Q4-HARN-34: The goal preamble names modules and declarations that exist

**User Story**: As the researcher reading Phase C, I want the goal's preamble to name only Mathlib modules and declarations that exist at the pin, so that a group that follows it gets verified work rather than an import or namespace error.

| Field | Value |
|-------|-------|
| **Story Points** | 2 |
| **Priority** | HIGH |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-34-goal-preamble-names-what-exists` |
| **Dependencies** | None (#123, which exposed the preamble, is merged) |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

> Drafted 2026-12-12 from round `lms-26Q4-r01` (write-up: `docs/results/2026-12-12-lms-26Q4-r01.md`, PR #141). Before the freeze.
>
> Revised 2026-12-13 after the confirmation round `lms-26Q4-r02` read NOT FIXED (write-up: `docs/results/2026-12-13-lms-26Q4-r02-r04.md`, PR #147). Ghosts fell from 48% to 10% (bar 5%), and 2 of 180 artifacts verified. 42% of artifacts called a preamble declaration bare (`IsFibered`, unresolved under `open CategoryTheory`) or with its arguments in the wrong roles (`p.IsCartesian (p.map f)`). The user decided the fix stays in this card (#144): track B's preamble opens `CategoryTheory.Functor` and gives each declaration's signature, taken from the pinned Mathlib source (`fe3134f0`), and a second confirmation round follows.
>
> Read 2026-12-17: the second confirmation round, `lms-26Q4-r06` at `84dbd09e`, read **PREAMBLE FIXED, GAP REMAINS** (write-up: `docs/results/2026-12-17-lms-26Q4-r06.md`). Ghosts went to 0 of 180 and misuse to 5% (from 43%), and 3 of 180 verified (bar 2.1%; q5 at the same seeds 7 of 180). The third decision gate below applies. The user decided on 2026-12-17 to merge as it stands. The Outcome Demo is met on ghosts but not on the verified rate, and the remaining gap goes to separate cards, starting with the scheduler no longer offering 02XK and 0040.

**Current State**:
- Track A's and track B's goals carry the same preamble: `goals/stacks_kernel_track_b.json:424` and `goals/stacks_kernel_track_a.json:198`, generated from `PREAMBLE_KERNEL` in `scripts/goals/extract_stacks_goal.py:266-276`. It reads:
  `- Extend what exists (e.g. CategoryTheory.FiberedCategory.*) instead of redefining it.`
- Track B's description repeats it: `Build ON Mathlib (extend CategoryTheory.FiberedCategory.*)` (`extract_stacks_goal.py:293`, and the JSON's `description`).
- Since #123, `Goal.header_context` (`lms/goals.py:192`) puts the description and preamble in front of planning panels, working groups and reviewers. Before #123 no committee group saw them (2 of q5's 1,440 artifacts mentioned the API).
- In `lms-26Q4-r01` (main `dda35b9`) the groups read the example literally:
  - as a module path: `Mathlib.CategoryTheory.FiberedCategory.Basic` (does not exist) is the first missing module in 247 of 1,056 artifacts, and `FiberedCategory.*` modules in 331 in all;
  - as a namespace: `open CategoryTheory.FiberedCategory` and `FiberedCategory.IsCartesian` name nothing, which accounts for 158 more first failures;
  - in total, 46% of artifacts against 2 of 1,440 in q5. 1 of 1,056 artifacts verified (q5: 56 of 1,440).
- Modules under `FiberedCategory/` that **did** pass #122's import check on the box: `.Fibered`, `.Cartesian`, `.Fiber`, `.HasFibers`, `.HomLift` and `.BasedCategory`. The declaration names (`Functor.IsStronglyCartesian`, `Functor.IsFibered`, `Functor.IsHomLift`) come from batch q4's reading and are **not yet checked at the pin**.
- Track A is spectral sequences. Its fibred-category example is irrelevant there.

**Investigation**:
```bash
grep -n "FiberedCategory" goals/*.json scripts/goals/extract_stacks_goal.py lms/*.py
# 4 hits: both preambles, the extractor's PREAMBLE_KERNEL and track B's description
grep -n "header_context" lms/*.py
# goals.py builds it; planning.py, working_group.py, society.py send it
```

---

#### Acceptance Criteria

- [ ] Neither goal's preamble or description names a wildcard path (`.*`), a module that does not exist, or a namespace that does not exist. Every Mathlib module the text names is written out in full as an `import` line.
- [ ] Track B's preamble names the real fibred-category entry points: the modules it imports, and the declarations to extend, each checked at the pin.
- [ ] Track A's preamble no longer carries the fibred-category example. It names its own substrate (the homology API) or no example at all.
- [ ] `PREAMBLE_KERNEL` and track B's description in `scripts/goals/extract_stacks_goal.py` match the JSON, so a regeneration doesn't bring the old text back.
- [ ] `tests/test_goal_preamble.py::test_preamble_names_no_wildcard_module` passes. It runs everywhere and checks the JSON and the extractor constant.
- [ ] `tests/test_goal_preamble.py::test_preamble_modules_resolve` (Lean-marked) passes on the box: every module the preamble imports resolves through `lms.lean.imports.ModuleResolver` at the pinned Mathlib.
- [ ] Track B's preamble opens `CategoryTheory.Functor` and gives each declaration it names its signature (`IsCartesian p f φ : Prop`, with `f` in the base and `φ` above it). `tests/test_goal_preamble.py::test_track_b_preamble_signatures_elaborate` (Lean-marked) passes on the box: one use of each signature elaborates after the preamble at the pinned Mathlib.
- [ ] A small round on the box (track B, carried, committee 3×3, 10 generations, 4 seeds) verifies at least near q5's rate (q5's arm c: 20 of 480 artifacts), and at most a few artifacts fail on a `FiberedCategory` path or name — accepted via Outcome Demo

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `goals/stacks_kernel_track_b.json` | MODIFY | Preamble and description name real modules and declarations |
| `goals/stacks_kernel_track_a.json` | MODIFY | Drop the fibred-category example |
| `scripts/goals/extract_stacks_goal.py` | MODIFY | `PREAMBLE_KERNEL` (split per track if needed) and track B's description |
| `tests/test_goal_preamble.py` | CREATE | The two tests above |
| `goals/README.md` | MODIFY | Only if it quotes the preamble |

---

#### Implementation Notes

- Edit the JSON by hand to match the new extractor text. A full regeneration needs the Stacks clone, which this laptop lacks, and would also pull in the pending 026E/026D swap (a separate open choice in `current-sprint.md`).
- The Lean-marked test mirrors the existing Lean-marked tests (skipped where no Mathlib build exists). Use `ModuleResolver` rather than reimplementing the path lookup.
- Keep the preamble short. Write the imports as real `import` lines the agent can copy, not prose.
- Check the declaration names at the pin by asking the user to run a `#check` file on the box (runbook), or through a Lean-marked test. Do not write names from memory.

---

#### Decision Gates

- If a declaration named here doesn't exist at the pin under that name → stop, report what does exist, and do not guess a replacement.
- If fixing the text means changing `Goal.header_context` or what #123 sends to whom → stop. That is a prompt-shape change with its own card.
- If the confirmation round still verifies far below q5 with the `FiberedCategory` failures gone → stop and write it up. The remaining gap (126 arm c artifacts, about 7 expected and 0 verified) is then a separate finding, not this card's.

---

#### Out of Scope

- The 026E-before-026D swap in track B (open choice, needs the Stacks clone).
- `26Q4-HARN-33` (#139, #140) and `26Q4-HARN-20` (#137). Leave their code alone.
- The reviewers' statement context from #123. The REJECT rise is intended.
- Any change to the import check (`lms/lean/imports.py`) beyond calling it from the test.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-34.sh`.

---

#### Outcome Demo

**Where**: the 4× H100 box, through a round runbook (`/rounds new lms`). Claude builds it; the user runs it.
**Run**: the round's `RUN_THIS.txt`: four track B carried runs at the PR's head, then `arms.py`/`summary.py` on the laptop after the pull.
**Expect**: verified artifacts back near q5's 4% (q5 arm c: 20 of 480); `FiberedCategory` paths or names the first failure in a handful of artifacts, not 46%; no new failure class at the top of the table.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-34.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator
