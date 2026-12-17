### 26Q4-HARN-36: The scheduler stops offering 02XK, which Mathlib has, and 0040, which never verifies

**User Story**: As the researcher reading accepted results, I want a goal to say which statements Mathlib already provides and which are withheld, so that groups spend their attempts on statements that can produce new verified work, and the statements past them open.

| Field | Value |
|-------|-------|
| **Story Points** | 2 |
| **Priority** | HIGH |
| **Status** | 🔲 PENDING |
| **Branch** | `26Q4-HARN-36-scheduler-skips-mathlib-and-sink-tags` |
| **Dependencies** | `26Q4-HARN-34` (#144, merged 2026-12-17 as `fa5fed0`), which edits the same goal file |
| **Gate** | full |
| **PR Size Target** | <500 lines (max 1000) |
| **Parts** | single PR |

---

#### Context

> Drafted 2026-12-17 from round `lms-26Q4-r06` (write-up: `docs/results/2026-12-17-lms-26Q4-r06.md`, PR #148). The user decided the same day to merge HARN-34 as it stands and to have the scheduler stop offering 02XK and 0040 as the first card on the remaining gap.

**Current State** (`main` @ `fa5fed0`, after #144):
- `DependencyGraph.available_tasks()` (`lms/dependency.py:201`) offers every AVAILABLE task, sorted by `priority_score()`, the number of tasks it unlocks (`lms/dependency.py:65`). The planning panel (`lms/planning.py:192`) and the default assignments (`lms/society.py:1895`) both take from that list, so the top of it gets the groups.
- In track B, the three statements with the most unlocks are 02XN (6), 02XK (3) and 0040 (2). They took 166 of r06's 180 attempts and 147 of q5's 180, at seeds 5001–5006.
- **02XK** (strongly cartesian morphism) is in Mathlib as `CategoryTheory.Functor.IsStronglyCartesian`, tagged `@[stacks 02XK]` in `Mathlib/CategoryTheory/FiberedCategory/Cartesian.lean`. It is the only `@[stacks]` tag in that folder. The preamble already says a statement Mathlib has is calibration only (N0). In r06, 54 attempts produced 2 verified artifacts, both aliases of Mathlib's declaration, and one of them states the wrong property. 02XK unlocks 02XL, 02XO and 03WQ, and 02XO leads to 003V and most of the rest of the graph. **So withholding 02XK without marking it done would block 12 statements for the whole run (02XL, 02XO, 03WQ, 003V and the 8 past them).**
- **0040** (2-fibre product of categories over C) verified 0 times in 147 attempts at these seeds (q5 59, r02 36, r06 52), and 0 in 452 across all of q5. It unlocks 02XQ and 0041.
- The goal already has a pattern for statements given rather than earned: `Goal.seeded_tags` (`lms/goals.py:150`), marked formalized with artifact id `"seed"` by `Goal.mark_seeded()` (`lms/goals.py:153`), called once at run start (`lms/society.py:441`). The run prints them as "given by the seed (not earned)".

**Investigation**:
```bash
grep -n "def available_tasks\|def priority_score" lms/dependency.py      # 201, 65
grep -rn "available_tasks()" lms/*.py                                    # planning.py:192, society.py:1895
grep -n "seeded_tags\|def mark_seeded" lms/goals.py lms/society.py      # the pattern to mirror
grep -rn "@\[stacks" <mathlib>/Mathlib/CategoryTheory/FiberedCategory/  # 02XK only
```

---

#### Acceptance Criteria

- [ ] A goal can name **tags Mathlib provides**, each with the Mathlib declaration (`"mathlib_tags": {"02XK": "CategoryTheory.Functor.IsStronglyCartesian"}`). At run start these are marked formalized with artifact id `"mathlib"`, the way `seeded_tags` are, and the run prints them as given by Mathlib, not earned. Their dependents open as for any DONE tag.
- [ ] A goal can name **withheld tags**, each with a reason (`"withheld_tags": {"0040": "..."}`). A withheld tag is never in `available_tasks()`, so neither the planning panel nor the default assignments are offered it. Its dependents stay blocked. The run prints the withheld tags at start.
- [ ] Both fields round-trip through `Goal.save()` / `Goal.load()`, default to empty, and leave goals without them unchanged. A withheld node keeps its status through `DependencyGraph.save()` / `load()`, so a resumed run doesn't offer it.
- [ ] A tag named in either field that the goal doesn't contain, or a tag named in both, raises `ValueError` when the `Goal` is built, like a dependency cycle does.
- [ ] Track B's goal (`goals/stacks_kernel_track_b.json`) names 02XK as provided by Mathlib and withholds 0040. (Added 2026-12-17: it names 02XM too, Mathlib's `Functor.IsFibered`, which has no `@[stacks]` attribute but is proved equivalent to Stacks' definition both ways, `IsFibered.isStronglyCartesian_of_isCartesian` and `IsFibered.of_exists_isStronglyCartesian`; 02XR opens.) At the start of a run, 02XL, 03WQ and the other dependents of 02XK open only as their other prerequisites allow, and 0040, 02XQ and 0041 are never offered.
- [ ] A Mathlib-provided tag isn't counted as closed by the run. `lms.arms.statement_outcomes` reads verified artifacts, not the goal's `formalized` flag, so a tag whose only artifact id is `"mathlib"` doesn't appear (`tests/test_goal_mathlib_tags.py`).
- [ ] Added 2026-12-17, the user's choice at the first Decision Gate: **excluded**. No progress figure counts a Mathlib tag, in numerator or denominator: `Goal.progress()` and `status.json` count over `Goal.counted_definitions()`, and the end-of-run line, `metadata.json` and every prompt's `Progress:` line read `progress()`. Seeded tags still count. `DependencyGraph.progress()` and `progress_summary()` are unchanged; nothing in a run calls them (`tests/test_goal_mathlib_tags.py`).
- [ ] `tests/test_goal_mathlib_tags.py` and the new cases in `tests/test_dependency.py` pass: `uv run pytest tests/test_goal_mathlib_tags.py tests/test_dependency.py -v`
- [ ] `uv run ruff check lms/ tests/` and `uv run mypy lms/` are clean.
- [ ] A round on the box at the PR's head (arm c, track B carried, committee 3×3, 10 generations, seeds 5001–5006, against r06) shows 0 attempts on 02XK, 02XM and 0040, attempts spread over more statements, and accepted artifacts on the other statements read against r06's and q5's at the same seeds (1 each; revised 2026-12-17, as most of q5's were 02XK) — accepted via Outcome Demo

---

#### Files to Create/Modify

| File | Action | Purpose |
|------|--------|---------|
| `lms/goals.py` | MODIFY | `mathlib_tags`, `withheld_tags`: fields, `mark_mathlib()`, the checks, `save`/`load`; `counted_definitions()` and `progress()` over it (added 2026-12-17) |
| `lms/run.py` | MODIFY | `status.json`'s goal counts over `counted_definitions()` (added 2026-12-17) |
| `lms/dependency.py` | MODIFY | `from_goal` carries withheld tags; `available_tasks()` never offers them |
| `lms/society.py` | MODIFY | Call `mark_mathlib()` beside `mark_seeded()` at run start; print both lists |
| `goals/stacks_kernel_track_b.json` | MODIFY | `mathlib_tags` (02XK, 02XM) and `withheld_tags` (0040) |
| `tests/test_goal_mathlib_tags.py` | CREATE | Goal fields, round-trip, load-time errors, the closed count |
| `tests/test_dependency.py` | MODIFY | Withheld tags never offered; dependents of a Mathlib tag open |
| `scripts/goals/extract_stacks_goal.py` | MODIFY | Added 2026-12-17 during green: `goals/README.md` says the kernel goals are regenerated from the extractor, never hand-edited, so the two fields are written there too |
| `goals/README.md` | MODIFY | Added 2026-12-17: documents the two fields |

---

#### Implementation Notes

- Mirror `seeded_tags` / `mark_seeded()` exactly for `mathlib_tags`: same place in `Goal`, the same call site in `society.py`, and the same "not earned" print. Use the artifact id `"mathlib"` so the existing `"seed"` checks (for example `read.py`'s `if not mine or "seed" in …`) have an obvious neighbour to extend.
- Put the withheld status in the graph, not in the planner. A `withheld: bool` on `DependencyNode`, set in `from_goal` and serialised in `to_dict`/`from_dict`, keeps it across a checkpoint resume. `available_tasks()` filters it out. Neither `planning.py` nor `create_default_assignments` changes.
- Don't change `priority_score()` or the sort. Ranking by unlocks is why 02XK and 0040 got the groups, but changing the ranking is a different lever, and this round should show the effect of removing the two tags alone.
- Keep `to_prompt_context()` honest: a withheld tag should not be listed as AVAILABLE. A Mathlib tag shows as DONE, which is what the preamble already says.

---

#### Decision Gates

- If a run's metrics (`progress()`, the summary, `arms.py`) count a Mathlib-provided tag as earned work → stop and list each place. Don't patch each reader silently. The choice between "given" and "excluded" is the user's.
- If `Goal.from_dict` is used anywhere that can't take the new fields (an older checkpoint, a fixture) → stop and report it. Default the fields to empty rather than migrating files.
- If withholding 0040 leaves a statement the user expects to be reachable unreachable (02XQ, 0041) → say so in the PR. That is expected and accepted here.
- If the change grows into a general rule (withdraw any tag after N failed offers) → stop. That is a separate lever (the "scheduler stops offering tags that never verify" candidate) with its own card.

---

#### Out of Scope

- A general, adaptive withdrawal rule for tags that keep failing. This card withholds two named tags only.
- Changing `priority_score()`, the planning panel's prompt (its chair is told to "prioritize tasks that unblock the most downstream work", `lms/planning.py`), or how many groups a tag can take.
- The track B preamble (`26Q4-HARN-34`, #144) and the repair prompt (`26Q4-HARN-35`, #146). Leave their text alone.
- Track A's goal. It has no `@[stacks]` tag in Mathlib that this card knows of.
- Any other tag Mathlib may provide. Add one only from an `@[stacks]` attribute read at the pin, never from memory.

---

#### Verification Script

See `scripts/verify/26Q4-01/verify_26Q4-HARN-36.sh`.

---

#### Outcome Demo

**Where**: the 4× H100 box, through a round runbook (`/rounds new lms`). Claude builds it; the user runs it.
**Run**: the round's `RUN_THIS.txt`: arm c, track B carried, 6 seeds (5001–5006) on MTP at the PR's head, then `read.py` on the laptop after the pull, beside r06's runs.
**Expect**: no artifact for 02XK, 02XM or 0040; each run prints "given by Mathlib" with 02XK and 02XM, and the withheld list with 0040, at start; attempts spread past 02XN, and 02XL, 02XO, 02XR or 03WQ attempted in some runs; accepted artifacts on statements other than 02XK, 02XM and 0040 read against r06 and q5 at the same seeds (1 each). The round's `read.py` fixes the verdict.

---

#### Definition of Done

- [ ] All acceptance criteria checked off
- [ ] `scripts/verify/26Q4-01/verify_26Q4-HARN-36.sh` exits 0
- [ ] `uv run ruff format`, `uv run ruff check`, `uv run mypy` clean
- [ ] PR opened with <500 lines changed (target) / <1000 (max)
- [ ] Tests included with implementation
- [ ] Outcome Demo run by a human validator
