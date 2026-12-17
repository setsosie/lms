"""LMS Society - orchestrates agents across generations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lms.accounting import AttemptRecord, CostLedger, GateRecord, statement_key
from lms.agent import (
    Agent,
    AgentResponse,
    IterativeResponse,
    ReviewResult,
    TokenBudget,
    _clean_lean_code,
)
from lms.artifacts import (
    ArtifactLibrary,
    ReviewQueue,
    PendingReview,
    Artifact,
    ArtifactType,
)
from lms.coverage import statement_parts
from lms.crash_log import atomic_write_text
from lms.dependency import DependencyGraph, TaskStatus
from lms.foundation import FoundationFile, FoundationSnapshot
from lms.gates import GateOutcome, default_gate_runner
from lms.gates.lean_source import named_declarations
from lms.gates.novelty import apply_novelty_gate, default_novelty_classifier
from lms.lean.interface import (
    LeanVerifier,
    VerificationResult,
    VerificationStatus,
)
from lms.planning import PlanningPanel, create_default_assignments
from lms.providers.base import BaseLLMProvider, scoped
from lms.seed import load_seed
from lms.textbook import Textbook
from lms.traces import TraceStore
from lms.working_group import Role, WorkingGroup, WorkingGroupConfig

if TYPE_CHECKING:
    from lms.goals import Goal


#: Shared Lean corpus a Society writes to when no `foundation_path` is given.
DEFAULT_FOUNDATION_PATH = (
    Path(__file__).parent.parent / "lean" / "LMS" / "Foundation.lean"
)

#: A checkpoint's copy of the foundation, inside the run directory. The Lean
#: file itself cannot live there (see `reset_foundation`), and the project copy
#: does not outlast the job, so this is what a resume restores from.
FOUNDATION_SNAPSHOT = "foundation.json"

# For `_derive_references`: top-level names a piece of Lean code declares,
# and the comment forms to strip before scanning it for foundation names.
_DECL_NAME_RE = re.compile(
    r"^\s*(?:noncomputable\s+)?(?:private\s+|protected\s+)?"
    r"(?:structure|def|theorem|lemma|class|inductive|abbrev|instance)\s+"
    r"([A-Za-z_][A-Za-z0-9_.']*)",
    re.MULTILINE,
)
_LINE_COMMENT_RE = re.compile(r"--.*$", re.MULTILINE)
_BLOCK_COMMENT_RE = re.compile(r"/-.*?-/", re.DOTALL)
_FOUNDATION_IMPORT_RE = re.compile(
    r"^[ \t]*import[ \t]+LMS\.Foundation\b", re.MULTILINE
)


def _uses_name(code: str, name: str) -> bool:
    """Whether `name` appears in `code` as a whole identifier."""
    pattern = rf"(?<![A-Za-z0-9_']){re.escape(name)}(?![A-Za-z0-9_'])"
    return re.search(pattern, code) is not None


# For `tag_name_matches`. Kind words and short function words say nothing
# about which statement a tag is; everything else in its name does.
_TAG_KIND_WORDS = frozenset(
    {"definition", "lemma", "theorem", "proposition", "corollary", "remark", "example"}
)
_TAG_STOP_WORDS = _TAG_KIND_WORDS | frozenset(
    {"of", "the", "a", "an", "and", "for", "to", "in", "is", "with", "by"}
)
_TAG_PREFIX_RE = re.compile(r"^\s*(?:MILESTONE\s*:\s*)?(?:[A-Za-z]+\s*:\s*)?")
_TAG_SECTION_TITLE_RE = re.compile(r"\s*\([^()]*\)\s*$")
_CAMEL_WORD_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def _tag_words(tag_name: str) -> set[str]:
    """The words of a tag's name that identify its statement.

    Drops a `MILESTONE:` marker, the kind (`Definition:`), and a trailing
    parenthetical, which in the kernel tracks is the section title and names
    the neighbourhood, not the statement.
    """
    text = _TAG_SECTION_TITLE_RE.sub("", _TAG_PREFIX_RE.sub("", tag_name, count=1))
    return {
        w
        for w in re.split(r"[^a-z0-9]+", text.lower())
        if len(w) > 1 and w not in _TAG_STOP_WORDS
    }


def _declared_words(lean_code: str) -> set[str]:
    """Words of the names an artifact declares, split on dots, `_` and case."""
    words: set[str] = set()
    for decl in named_declarations(lean_code):
        for part in re.split(r"[._]+", decl.name or ""):
            words.update(w.lower() for w in _CAMEL_WORD_RE.findall(part))
    return words


def _words_match(a: str, b: str) -> bool:
    """One word is a prefix of the other (3+ letters), or they share 5."""
    short, long_ = sorted((a, b), key=len)
    if len(short) >= 3 and long_.startswith(short):
        return True
    return len(short) >= 5 and short[:5] == long_[:5]


def tag_name_matches(tag_name: str, lean_code: str) -> bool:
    """Whether an artifact declares a name that is its tag's statement.

    The match is on words, not on whole names: `NatTrans` matches "Natural
    Transformation" and `comp_cartesian` matches "lemma composition cartesian".
    A verified artifact that matches nothing still compiled and may be useful,
    but it is not evidence the tag's statement exists.

    A name left with no words after the drops (`Lemma 4.2.1`) has nothing to
    match against, like a tag with no known name, and closes as that one
    does. Read as "no pair matches", it could never close, and every tag
    that requires it would stay locked for the rest of the run.
    """
    tag_words = _tag_words(tag_name)
    if not tag_words:
        return True
    return any(
        _words_match(t, a) for t in tag_words for a in _declared_words(lean_code)
    )


def _committee_artifact_type(raw: str | None) -> ArtifactType:
    """The scribe's `type:`, or a definition when it names no artifact type.

    `ArtifactType("structure")` raises, and the scribe's word went straight
    into it, so one unexpected word ended the whole generation.
    """
    try:
        return ArtifactType(raw or "definition")
    except ValueError:
        return ArtifactType.DEFINITION


class BudgetExceeded(Exception):
    """Raised when token budget is exceeded."""

    pass


@dataclass
class GenerationResult:
    """Results from running a single generation.

    Attributes:
        generation: Generation number
        artifacts_created: Artifacts that actually entered the library this
            generation. Iterative mode used to count every attempt here,
            inflating the denominator of any per-artifact rate by the retry
            count; attempts are now reported separately
        artifacts_verified: Artifacts that passed LEAN verification
        artifacts_referenced: Artifacts that reference existing work
        fresh_creations: Artifacts created without references
        tokens_used: Total tokens used this generation
        attempts_total: Total verification attempts made this generation
            (iterative mode; 0 in flat mode where there is one proposal pass)
        wall_clock_s: Wall-clock seconds for this generation, including
            foundation persistence
        reviews_total: Total peer reviews performed
        reviews_approved: Artifacts approved by peer review
        reviews_rejected: Artifacts rejected by peer review
        reviews_modified: Artifacts modified during peer review
        budget_stopped: The run's token cap was reached during this
            generation and at least one LLM call was not issued because of it
    """

    generation: int
    artifacts_created: int
    artifacts_verified: int
    artifacts_referenced: int
    fresh_creations: int
    tokens_used: int = 0
    attempts_total: int = 0
    wall_clock_s: float = 0.0
    # Peer review stats
    reviews_total: int = 0
    reviews_approved: int = 0
    reviews_rejected: int = 0
    reviews_modified: int = 0
    budget_stopped: bool = False


class Society:
    """Orchestrates a society of LLM agents doing mathematics.

    The society maintains a shared artifact library and runs agents
    through multiple generations, tracking knowledge accumulation
    and cultural transmission. Like a correspondence network of
    18th century mathematicians.
    """

    #: Entries rendered into a committee prompt's foundation summary. The
    #: agent-facing context is unbounded on purpose -- an agent needs the whole
    #: API it is being asked to build on -- but a committee prompt carries this
    #: alongside the goal, the roster and the round history, so it needs a
    #: ceiling. Matches the `entries[:10]` the previous renderer used.
    COMMITTEE_SUMMARY_MAX_ENTRIES = 10

    def __init__(
        self,
        n_agents: int,
        provider: BaseLLMProvider | None = None,
        verifier: LeanVerifier | None = None,
        max_tokens: int | None = None,
        providers: list[BaseLLMProvider] | None = None,
        goal: Goal | None = None,
        foundation_path: Path | None = None,
        seed_source: str | None = None,
    ) -> None:
        """Initialize the society.

        Args:
            n_agents: Number of agents in the society
            provider: Single LLM provider for all agents (use this OR providers)
            verifier: LEAN verifier for checking proofs
            max_tokens: Maximum tokens to use (None = unlimited)
            providers: List of providers, one per agent (for heterogeneous societies)
            goal: Optional goal to work towards (enables goal-directed mode)
            foundation_path: Path to Foundation.lean for accumulated definitions
            seed_source: Generation-0 axiom layer. `None` uses the shipped
                default; pass `""` for a genuinely bare foundation, which is
                the pre-26Q3-HARN-23 behaviour and what a bootstrapping
                experiment wants.
        """
        self.n_agents = n_agents
        self.verifier = verifier
        self.library = ArtifactLibrary()
        self.results: list[GenerationResult] = []
        self.max_tokens = max_tokens
        self.total_tokens_used = 0
        # Cost of record: every generation call attributed per statement,
        # including failed attempts. `total_tokens_used` stays as the running
        # aggregate; the ledger is what CVFN reads.
        self.ledger = CostLedger()
        self.current_generation = 0
        self.goal = goal
        self.tokens_by_agent: dict[str, int] = {}  # Track per-agent token usage
        self.artifacts_by_agent: dict[
            str, dict[str, int]
        ] = {}  # Track created/verified/referenced per agent
        self.reviews_by_agent: dict[
            str, dict[str, int]
        ] = {}  # Track reviews given per agent
        self.use_peer_review: bool = True  # Enable/disable peer review phase
        self.textbook = Textbook()  # Accumulated wisdom
        self.iterative_mode: bool = (
            False  # Enable iterative proposals (5 attempts per agent)
        )
        self.max_attempts: int = 5  # Max attempts per agent in iterative mode
        self.trace_store = TraceStore()  # Full conversation logs and reasoning traces
        # T4/T2 machine gates (faithfulness protocol §4), run after
        # verification on every successfully verified artifact.
        self.gate_runner = default_gate_runner(verifier)
        # Last foundation state that compiled, to roll back to when a
        # generation's additions break the merged module (26Q3-HARN-22).
        self._last_good_foundation: FoundationSnapshot | None = None
        # ADR 0003's R9 arm: put the foundation back to its seed before every
        # generation after the first. Off, a run carries it as it always has.
        self.reset_foundation_each_generation: bool = False
        # The seeded state `reset_foundation` installed, which that reset restores.
        self._seed_foundation: FoundationSnapshot | None = None
        # Generation-0 axiom layer, installed by `reset_foundation`
        # (26Q3-HARN-23). Explicit argument wins; then the goal's choice; then
        # the shipped default. A goal setting `seed=""` gets a bare foundation,
        # which is what a bootstrapping experiment wants.
        if seed_source is not None:
            self.seed_source: str = seed_source
        elif goal is not None and goal.seed is not None:
            self.seed_source = load_seed(goal.seed) if goal.seed else ""
        else:
            self.seed_source = load_seed()
        # Gate 4 (novelty). None on mock/projectless runs, where "absent from
        # Mathlib" could not be checked and must not be asserted.
        self.novelty_classifier = default_novelty_classifier(verifier)

        # Working Group settings
        self.use_working_groups: bool = False  # Enable working group mode
        self.n_working_groups: int = 3  # Number of parallel groups
        self.max_turns_per_group: int = 5  # Max turns per group
        # Scribe repair turns after a failed verify. 2, not 5: every error
        # class in committee_real_a was single-retry-fixable, and the group
        # already spent a whole session converging on the approach.
        self.max_repair_attempts: int = 2
        self.use_planning_panel: bool = True  # Use planning panel for allocation
        self.dependency_graph: DependencyGraph | None = None  # Task dependencies

        # Foundation file for accumulated verified definitions
        if foundation_path:
            self.foundation = FoundationFile(foundation_path)
        else:
            # Anchored to the package, not the cwd. As a relative path this
            # resolved to whatever directory the process happened to start in,
            # so a run launched from the repo root wrote into the tracked
            # corpus at lean/LMS/Foundation.lean.
            self.foundation = FoundationFile(DEFAULT_FOUNDATION_PATH)

        # Handle provider(s)
        if providers is not None:
            if len(providers) != n_agents:
                raise ValueError(
                    f"providers list length ({len(providers)}) must match n_agents ({n_agents})"
                )
            self.providers = providers
            self.provider = providers[0]  # Keep for backwards compatibility
        elif provider is not None:
            self.provider = provider
            self.providers = [provider] * n_agents
        else:
            raise ValueError("Must provide either 'provider' or 'providers'")

        # Create agents with their respective providers
        self.agents = [
            Agent(
                id=f"agent-{i}-{self.providers[i].name}",
                provider=self.providers[i],
                generation=0,
            )
            for i in range(n_agents)
        ]

    async def run_generation(self, generation: int) -> GenerationResult:
        """Run one generation, then make its verified work importable.

        Dispatches on `use_working_groups`: committee mode (planning panel →
        working groups → review committee → verify) when set, the flat
        propose/review/verify pipeline otherwise. This is the only entry point
        `lms/run.py` calls, so the dispatch has to live here — the flag was
        previously declared and never read, which is how committee mode stayed
        unreachable (26Q3-HARN-12).

        Persisting the foundation is part of finishing a generation, not part
        of checkpointing. `Society.save()` only runs every `checkpoint_interval`
        generations (default 10), so on any shorter run the foundation stayed
        in memory for the whole experiment and every later generation imported
        a `Foundation.lean` that predated the run. Agents cited prior artifacts
        correctly and got an empty module back.

        With `reset_foundation_each_generation`, every generation after the
        first starts from the seed instead (`_reset_foundation_to_seed`).

        Args:
            generation: Current generation number

        Returns:
            GenerationResult with metrics for this generation
        """
        gen_start = time.monotonic()
        if self.reset_foundation_each_generation and generation > 0:
            await self._reset_foundation_to_seed(generation)
        if self.use_working_groups:
            result = await self.run_generation_with_groups(generation)
        else:
            result = await self._run_generation_impl(generation)

        if result.artifacts_verified > 0:
            await self.persist_foundation()
            self._reopen_tags_without_foundation_work(generation)

        result.wall_clock_s = time.monotonic() - gen_start
        return result

    async def persist_foundation(self) -> bool:
        """Write the foundation to disk and recompile it.

        Both halves are required. Writing without rebuilding leaves a stale
        `.olean`, and `import LMS.Foundation` keeps resolving to the previous
        contents -- silently, because an import that succeeds against an old
        module looks exactly like one that succeeds against a current one.

        Returns:
            True if the foundation is on disk and compiled (or if there is
            nothing to persist, or no real project to build against).
        """
        if len(self.foundation) == 0:
            return True

        return await self._write_and_build_foundation()

    async def reset_foundation(self) -> bool:
        """Start a run from an empty foundation, on disk and compiled.

        The foundation cannot live under the experiment directory: `import
        LMS.Foundation` resolves through Lake's `LEAN_PATH`, so the file has to
        sit inside the Lean project. That makes it shared mutable state across
        every run, and it was never reset.

        The consequences were real. The copy committed to the repo is the
        output of a December *mock-verified* run -- its own header reads
        "Verified by: 15x Gemini 3 Flash Preview agents" -- so agents have been
        importing a `Category` that Lean never checked. And each run inherited
        whatever the previous one left behind, which means no run was
        independent of the one before it.

        Writing the empty foundation rather than deleting it keeps `import
        LMS.Foundation` resolving from the first generation; an empty module is
        valid, a missing one is not.

        "Empty" now means "seed only" (26Q3-HARN-23). The generation-0 axiom
        layer is hand-written, so the single most load-bearing decision in a
        run -- how `Category` is represented -- is made once by a human rather
        than by whichever agent happens to submit first. In
        `committee_fix_c` that decision landed on a parameterized `structure`,
        and every generation from 5 on died writing `[C : Category]` against
        it.

        Returns:
            True if the seeded foundation is on disk and compiled.
        """
        if self.seed_source:
            claimed = self.foundation.set_seed(self.seed_source)
            print(f"  Seeded foundation: {', '.join(claimed) or '(no declarations)'}")
            if self.goal is not None:
                seeded = self.goal.mark_seeded()
                if seeded:
                    # Say it out loud: these count toward `progress()` and were
                    # not earned by the collective.
                    print(f"  Tags given by the seed (not earned): {', '.join(seeded)}")
        if self.goal is not None:
            self._mark_given_and_withheld(self.goal)
        self._seed_foundation = self.foundation.snapshot()
        return await self._write_and_build_foundation()

    def _mark_given_and_withheld(self, goal: Goal) -> None:
        """Mark the goal's Mathlib tags done and name the tags it withholds.

        Both happen before generation 1 plans anything. A Mathlib tag counts
        toward `progress()` like a seeded one and was not earned either. The
        graph, if already built, is told too, so the tag's dependents open.
        """
        given = goal.mark_mathlib()
        if given:
            print(f"  Tags given by Mathlib (not earned): {', '.join(given)}")
            if self.dependency_graph is not None:
                for tag in given:
                    self.dependency_graph.update_status(tag, TaskStatus.DONE, "mathlib")
        if goal.withheld_tags:
            withheld = ", ".join(
                f"{t} ({why})" for t, why in goal.withheld_tags.items()
            )
            print(f"  Tags withheld, never offered: {withheld}")

    async def _reset_foundation_to_seed(self, generation: int) -> None:
        """Put the foundation back to the state `reset_foundation` seeded.

        ADR 0003's R9 arm: C9 against R9 prices what carrying the foundation
        is worth. Restored and rebuilt like a rollback. The seed banner and
        `goal.mark_seeded()` belong to run start and are not repeated; the
        textbook, the goal's statuses and the library carry in both arms.

        Raises:
            RuntimeError: If there is no seed state, or the seed no longer
                builds. Going on would leave the last generation's module
                compiled where Lean imports it, which is the carried
                foundation this arm exists to remove.
        """
        # The generation will stop on the budget before it does anything, so
        # leave the run's last checkpoint the foundation it actually ended on.
        if self.max_tokens and self.total_tokens_used >= self.max_tokens:
            return
        seed = self._seed_foundation
        if seed is None:
            raise RuntimeError(
                "reset_foundation_each_generation needs the seed state that "
                "reset_foundation() keeps; call it before the first generation"
            )
        dropped = self.foundation.restore(seed)
        print(
            f"  [foundation] reset to seed for generation {generation + 1}: "
            f"dropped {len(dropped)} entr{'y' if len(dropped) == 1 else 'ies'}"
        )
        # Before the build, so a failed one rolls back to the seed rather
        # than to the state the reset just removed.
        self._last_good_foundation = seed
        if not await self._write_and_build_foundation():
            raise RuntimeError(
                f"the seed foundation did not rebuild before generation "
                f"{generation + 1}; stopping rather than let it import the "
                "previous generation's module"
            )

    async def restore_foundation(self) -> bool:
        """Put a resumed run's foundation back where Lean imports it.

        `Society.load` rebuilds the foundation in memory from the checkpoint.
        The project's file is whatever the last job left, which the batch
        script resets to the tracked corpus on exit, so a resumed generation
        would otherwise import that instead of its own run's work.

        Returns:
            True if the restored foundation is on disk and compiled.
        """
        restored = await self._write_and_build_foundation()
        if not restored:
            # The failed build rolled back to the generation boundary `load`
            # marked as good and rebuilt that. Whether it compiled decides the
            # resume; `_write_and_build_foundation` reports False either way.
            project = getattr(self.verifier, "project", None)
            restored = project is not None and await project.rebuild_changed_sources()
        self._reopen_tags_without_foundation_work(self.current_generation)
        return restored

    def _reopen_tags_without_foundation_work(
        self, generation: int | None = None
    ) -> None:
        """Reopen goal tags backed only by artifacts the foundation doesn't hold.

        Every promotion path marks a tag as it processes results, and the build
        that can undo them runs afterwards, so this runs once after it. An
        artifact counts as withdrawn only if the library knows it: seeded tags
        and tags a goal starts with name artifacts this run never saw.

        With `reset_foundation_each_generation`, work from before `generation`
        left the foundation through the reset, not a failed build, so it still
        backs its tags: ADR 0003 carries the goal's and the graph's statuses in
        both arms.
        """
        if self.goal is None:
            return
        withdrawn = {
            artifact_id
            for defn in self.goal.definitions
            for artifact_id in defn.artifact_ids
            if artifact_id in self.library and not self.foundation.holds(artifact_id)
        }
        if self.reset_foundation_each_generation and generation is not None:
            withdrawn = {
                artifact_id
                for artifact_id in withdrawn
                if self.library.artifacts[artifact_id].generation >= generation
            }
        touched = [
            defn
            for defn in self.goal.definitions
            if withdrawn.intersection(defn.artifact_ids)
        ]
        reopened = self.goal.withdraw(withdrawn)
        if reopened:
            print(
                f"  [goal] reopened, nothing in the foundation: {', '.join(reopened)}"
            )
        for defn in touched:
            if self.dependency_graph is not None:
                self.dependency_graph.revert_done(defn.tag)
            # What is left decides the statement again: an artifact that
            # completed it may be gone while the partial one it extended stays.
            kept, defn.artifact_ids = defn.artifact_ids, []
            defn.formalized, defn.partial, defn.missing = False, False, []
            for artifact_id in kept:
                backing = self.library.artifacts.get(artifact_id)
                if backing is not None:
                    self._close_or_partial(defn.tag, backing)
                    continue
                # The seed, or an artifact from before this run: it closed
                # the statement and nothing here can say otherwise.
                self.goal.mark_formalized(defn.tag, artifact_id)
                if self.dependency_graph is not None:
                    self.dependency_graph.update_status(
                        defn.tag, TaskStatus.DONE, artifact_id
                    )

    async def _write_and_build_foundation(self) -> bool:
        """Write the foundation and recompile so imports see current contents.

        On a failed build the additions since the last good state are rolled
        back and the foundation is rebuilt from that state (26Q3-HARN-22).

        Every artifact here already passed the verifier *individually*. The
        merged module can still fail: two entries that each compile alone can
        collide, shadow a name, or depend on an ordering the merge does not
        preserve. Left in place, a broken `LMS.Foundation` fails every
        subsequent generation's `import` -- one bad artifact ends the run,
        and the errors point at the importer rather than the cause.

        The artifacts are then retried one at a time, in order, and each that
        builds stays. That costs one `lake build` per artifact, but only after a
        failed merged build, and keeping a single bad artifact from discarding the
        rest of a generation is worth it: in the team simulation, two of three
        generations lost everything to one artifact each.

        Returns:
            True if everything added since the last good state is on disk and
            compiled. False if anything was dropped, or nothing could be built.
        """
        self.foundation.save()

        # MockLeanVerifier has no project; nothing to compile against.
        project = getattr(self.verifier, "project", None)
        if project is None:
            return True

        if await project.rebuild_changed_sources():
            self._last_good_foundation = self.foundation.snapshot()
            return True

        if self._last_good_foundation is None:
            # Nothing known-good to return to -- the very first build failed,
            # which for `reset_foundation` means an empty module did not
            # compile. That is an environment fault, not a bad artifact.
            print("  [foundation] build FAILED and there is no good state to restore")
            return False

        good = self._last_good_foundation
        attempted = self.foundation.artifacts_since(good)
        dropped = self.foundation.restore(good)
        kept: list[str] = []
        on_disk = False
        # With one artifact, the failed build has already named the culprit.
        if len(attempted) > 1:
            dropped = []
            for entries in attempted:
                self.foundation.reinstate(entries)
                self.foundation.save()
                on_disk = await project.rebuild_changed_sources()
                if on_disk:
                    good = self.foundation.snapshot()
                    kept.append(entries[0].artifact_id)
                else:
                    self.foundation.restore(good)
                    dropped.extend(entry.name for entry in entries)
        self._last_good_foundation = good

        if kept and not dropped:
            print(
                "  [foundation] build FAILED, then passed on retry; "
                f"kept all {len(kept)}"
            )
            return True

        print(
            f"  [foundation] build FAILED; rolled back {len(dropped)} "
            f"entr{'y' if len(dropped) == 1 else 'ies'}: {', '.join(dropped) or '(none)'}; "
            f"kept {len(kept)} artifact{'' if len(kept) == 1 else 's'}"
            f"{': ' + ', '.join(kept) if kept else ''}"
        )
        if not on_disk:
            self.foundation.save()
            if not await project.rebuild_changed_sources():
                print("  [foundation] WARNING: rebuild after rollback also failed")
        return False

    async def _run_generation_impl(self, generation: int) -> GenerationResult:
        """Run a single generation of the society using three phases.

        Phase 1 (PROPOSE): All agents propose artifacts in parallel
        Phase 2 (REVIEW): Each agent reviews another agent's work in parallel
        Phase 3 (VERIFY): Approved artifacts are verified with LEAN in parallel

        Args:
            generation: Current generation number

        Returns:
            GenerationResult with metrics for this generation

        Raises:
            BudgetExceeded: If token budget would be exceeded
        """
        # Check budget before starting
        if self.max_tokens and self.total_tokens_used >= self.max_tokens:
            raise BudgetExceeded(
                f"Token budget exceeded: {self.total_tokens_used}/{self.max_tokens}"
            )

        # Update agent generations
        for agent in self.agents:
            agent.generation = generation

        # Initialize counters
        artifacts_created = 0
        artifacts_verified = 0
        artifacts_referenced = 0
        fresh_creations = 0
        generation_tokens = 0
        reviews_total = 0
        reviews_approved = 0
        reviews_rejected = 0
        reviews_modified = 0

        review_queue = ReviewQueue()

        # ===== ITERATIVE MODE: Each agent gets multiple verification attempts =====
        if self.iterative_mode and self.verifier:
            return await self._run_generation_iterative(
                generation,
                artifacts_created,
                artifacts_verified,
                artifacts_referenced,
                fresh_creations,
                generation_tokens,
            )

        budget = self._generation_budget()
        # Every proposal enters the library exactly once. Its references are
        # settled from its final code (after any reviewer MODIFY) as it does,
        # and the generation's reference counts are taken from those.
        admitted: list[Artifact] = []

        def admit(artifact: Artifact) -> None:
            self._settle_references(artifact)
            self.library.add(artifact)
            admitted.append(artifact)

        # ===== PHASE 1: PROPOSE (parallel) =====
        async def timed_propose(agent: Agent) -> tuple[AgentResponse, float]:
            start = time.monotonic()
            response = await agent.propose(
                self.library,
                goal=self.goal,
                textbook=self.textbook,
                foundation=self.foundation,
                trace_store=self.trace_store,
            )
            return response, time.monotonic() - start

        # Each concurrent task gets its own request scope, so its sampling
        # seeds depend on the run seed and its own turns, not on which reply
        # came back first.
        propose_tasks = [
            scoped(f"g{generation}:propose:{agent.id}", timed_propose(agent))
            for agent in self.agents
        ]
        timed_responses: list[tuple[AgentResponse, float]] = await asyncio.gather(
            *propose_tasks
        )

        # Process propose results and queue for review
        for agent, (response, propose_elapsed) in zip(self.agents, timed_responses):
            # Track tokens
            if response.tokens_used:
                tokens = response.tokens_used.total_tokens
                generation_tokens += tokens
                self.total_tokens_used += tokens
                if agent.id not in self.tokens_by_agent:
                    self.tokens_by_agent[agent.id] = 0
                self.tokens_by_agent[agent.id] += tokens

            # Attribute the spend per statement (overhead if nothing parsed)
            self._ledger_propose_response(agent, response, propose_elapsed, generation)

            # Initialize per-agent stats
            if agent.id not in self.artifacts_by_agent:
                self.artifacts_by_agent[agent.id] = {
                    "created": 0,
                    "verified": 0,
                    "referenced": 0,
                }

            # Queue artifacts for review
            for artifact in response.proposed_artifacts:
                artifacts_created += 1
                self.artifacts_by_agent[agent.id]["created"] += 1

                # Only queue artifacts with LEAN code for review
                if artifact.lean_code and self.verifier:
                    review_queue.add(artifact)
                else:
                    # No code to verify, add directly to library
                    admit(artifact)

        # ===== PHASE 2: REVIEW (parallel) =====
        if self.use_peer_review and review_queue.pending:
            # Shuffle pending items for random assignment, reproducibly when
            # the run has a seed.
            self._review_rng(generation).shuffle(review_queue.pending)

            # Assign reviews - each agent gets items from other agents
            review_tasks = []
            review_assignments: list[tuple[Agent, PendingReview]] = []

            for agent in self.agents:
                # Initialize review stats
                if agent.id not in self.reviews_by_agent:
                    self.reviews_by_agent[agent.id] = {
                        "given": 0,
                        "approved": 0,
                        "rejected": 0,
                        "modified": 0,
                    }

                # Get an artifact to review (not own work)
                pending = review_queue.get_for_review(exclude_agent=agent.id)
                if pending:
                    review_assignments.append((agent, pending))
                    review_tasks.append(
                        scoped(
                            f"g{generation}:review:{agent.id}",
                            self._timed_review(agent, pending, budget),
                        )
                    )

            # Run reviews in parallel
            if review_tasks:
                review_results: list[
                    tuple[ReviewResult | None, float]
                ] = await asyncio.gather(*review_tasks)

                # Process review results
                for (agent, pending), (review_result, review_elapsed) in zip(
                    review_assignments, review_results
                ):
                    if review_result is None:
                        # The token cap stopped this review: it goes on to
                        # verification unreviewed, like an item no reviewer
                        # could be assigned.
                        pending.review_approved = True
                        review_queue.reviewed.append(pending)
                        continue
                    reviews_total += 1
                    self.reviews_by_agent[agent.id]["given"] += 1

                    # Track tokens from review
                    if review_result.tokens_used:
                        tokens = review_result.tokens_used.total_tokens
                        generation_tokens += tokens
                        self.total_tokens_used += tokens
                        self.tokens_by_agent[agent.id] += tokens

                    # Review spend belongs to the reviewed statement's cost
                    self.ledger.record(
                        AttemptRecord(
                            statement_key=statement_key(
                                pending.artifact.stacks_tag,
                                pending.artifact.lean_code,
                                pending.artifact.natural_language,
                            ),
                            agent_id=agent.id,
                            generation=generation,
                            prompt_tokens=review_result.tokens_used.input_tokens
                            if review_result.tokens_used
                            else 0,
                            completion_tokens=review_result.tokens_used.output_tokens
                            if review_result.tokens_used
                            else 0,
                            wall_clock_s=review_elapsed,
                            outcome="review",
                        )
                    )

                    # Mark as reviewed
                    approved = review_result.decision in ("APPROVE", "MODIFY")
                    review_queue.mark_reviewed(
                        pending=pending,
                        reviewer=agent.id,
                        approved=approved,
                        notes=review_result.reasoning,
                        modified_code=self._adopted_rewrite(
                            agent.id,
                            pending.artifact.lean_code,
                            review_result.modified_code,
                        ),
                        tokens_used=review_result.tokens_used.total_tokens
                        if review_result.tokens_used
                        else 0,
                    )

                    if review_result.decision == "APPROVE":
                        reviews_approved += 1
                        self.reviews_by_agent[agent.id]["approved"] += 1
                    elif review_result.decision == "MODIFY":
                        reviews_modified += 1
                        self.reviews_by_agent[agent.id]["modified"] += 1
                    else:
                        reviews_rejected += 1
                        self.reviews_by_agent[agent.id]["rejected"] += 1

            # Any remaining pending items (couldn't be assigned) go straight to verify
            for pending in review_queue.pending:
                pending.review_approved = True  # Auto-approve unreviewed items
                review_queue.reviewed.append(pending)
                review_queue.pending = []

        else:
            # No peer review - all items auto-approved
            for pending in review_queue.pending:
                pending.review_approved = True
                review_queue.reviewed.append(pending)
            review_queue.pending = []

        # ===== PHASE 3: VERIFY (parallel) =====
        approved_items = review_queue.get_approved()

        if approved_items and self.verifier:
            # Get code to verify (possibly modified by reviewer)
            # First, check import restrictions if goal has them
            verify_tasks = []
            items_to_verify = []

            for pending in approved_items:
                code = pending.get_code_for_verification()
                if not code:
                    continue

                # Check import restrictions before running expensive verification
                if self.goal and (
                    self.goal.allowed_imports or self.goal.forbidden_imports
                ):
                    valid, error = self.goal.validate_code(code)
                    if not valid:
                        # Reject immediately - forbidden import
                        pending.artifact.status = VerificationStatus.FAILED
                        pending.artifact.verification_error = (
                            f"Import restriction violated: {error}"
                        )
                        admit(pending.artifact)
                        continue

                verify_tasks.append(self._verify_admissible(code))
                items_to_verify.append(pending)

            # Replace approved_items with only those that passed import check
            approved_items = items_to_verify

            # Run verifications in parallel
            verify_results = await asyncio.gather(*verify_tasks)

            # Process verification results
            to_read: list[tuple[int, Artifact, str | None]] = []
            to_close: list[tuple[str, Artifact]] = []
            for turn, (pending, verification) in enumerate(
                zip(approved_items, verify_results)
            ):
                artifact = pending.artifact

                # If code was modified by reviewer, update the artifact
                if pending.modified_code:
                    artifact.lean_code = pending.modified_code
                    artifact.notes = (
                        artifact.notes or ""
                    ) + f"\n[Modified by {pending.reviewed_by}]"

                artifact.status = verification.status
                await self._apply_gates(artifact)
                if verification.success:
                    artifacts_verified += 1
                    creator_id = artifact.created_by
                    if creator_id in self.artifacts_by_agent:
                        self.artifacts_by_agent[creator_id]["verified"] += 1
                    rewriter = pending.reviewed_by if pending.modified_code else None
                    to_read.append((turn, artifact, rewriter))

                    # Add to foundation for future generations to import,
                    # unless a gate failed: the next generation imports this
                    # file, so anything the gates rejected must not reach it.
                    if self._blocked_by_gates(artifact):
                        self._note_gate_block(artifact)
                    else:
                        self._promote_to_foundation(artifact)

                    # Add successful insights to textbook
                    if artifact.notes:
                        topics = [artifact.stacks_tag] if artifact.stacks_tag else []
                        topics.append(artifact.type.value)
                        # Use artifact name as title basis
                        title = f"[VERIFIED] {artifact.natural_language[:60]}"
                        self.textbook.add(
                            content=artifact.notes,  # Full notes
                            author=artifact.created_by,
                            generation=artifact.generation,
                            topics=topics,
                            title=title,
                            entry_type="success",
                        )
                else:
                    artifact.verification_error = verification.error
                    # Also add failed attempts to textbook - learning from failures
                    if artifact.notes and verification.error:
                        topics = [artifact.stacks_tag] if artifact.stacks_tag else []
                        topics.append("error")
                        # Extract error type for title
                        error_summary = verification.error.split("\n")[0][:50]
                        title = f"[ERROR] {error_summary}"
                        self.textbook.add(
                            content=f"{artifact.notes}\n\n---\nError: {verification.error}",
                            author=artifact.created_by,
                            generation=artifact.generation,
                            topics=topics,
                            title=title,
                            entry_type="error",
                        )

                # Add to library
                admit(artifact)

                # Update reference tracking
                for ref_id in artifact.references:
                    if ref_id in self.library:
                        self.library.add_reference(artifact.id, ref_id)

                # Track goal progress
                if (
                    self.goal
                    and artifact.stacks_tag
                    and artifact.verified
                    and self._closes_tag(artifact.stacks_tag, artifact)
                ):
                    to_close.append((artifact.stacks_tag, artifact))

            # Coverage is read last. Everything Lean accepted is already kept
            # and counted, so a read that fails loses none of it: the tags
            # still close, on whatever was read.
            try:
                for turn, artifact, rewriter in to_read:
                    generation_tokens += await self._read_coverage(
                        artifact, turn, generation, budget, rewriter
                    )
            finally:
                for tag, artifact in to_close:
                    self._close_or_partial(tag, artifact)

        # Add rejected items to library (unverified, with rejection reason)
        for pending in review_queue.get_rejected():
            artifact = pending.artifact
            artifact.verification_error = (
                f"Rejected by {pending.reviewed_by}: {pending.review_notes}"
            )
            admit(artifact)

        artifacts_referenced, fresh_creations = self._tally_references(admitted)
        self.current_generation = generation + 1

        result = GenerationResult(
            generation=generation,
            artifacts_created=artifacts_created,
            artifacts_verified=artifacts_verified,
            artifacts_referenced=artifacts_referenced,
            fresh_creations=fresh_creations,
            tokens_used=generation_tokens,
            reviews_total=reviews_total,
            reviews_approved=reviews_approved,
            reviews_rejected=reviews_rejected,
            reviews_modified=reviews_modified,
            budget_stopped=self._report_budget_stop(budget, generation),
        )
        self.results.append(result)
        return result

    async def _apply_gates(self, artifact: Artifact) -> None:
        """Attach T4/T2 gate verdicts to a successfully verified artifact.

        Gates run post-compile by design (`26Q3-HARN-03`): they judge what the
        verifier accepted, they do not re-verify. Verification status is left
        untouched — "Lean accepted it" and "it passed the gates" are separate
        facts, and collapsing them is how a trivial `example` came to count.
        """
        if not artifact.lean_code:
            return
        if artifact.status not in (
            VerificationStatus.VERIFIED_LEAN,
            VerificationStatus.VERIFIED_HEURISTIC,
        ):
            return
        artifact.gate_results = await self.gate_runner.run(artifact.lean_code)
        await self._apply_novelty_gate(artifact)
        # The one point every mode passes with the verdicts in hand. Flat and
        # committee attempts carry no Lean outcome and no attempt in any mode
        # sees the gates, so without this the ledger cannot say which
        # statements verified or why one was blocked.
        self.ledger.record_gates(
            GateRecord(
                statement_key=statement_key(
                    artifact.stacks_tag, artifact.lean_code, artifact.natural_language
                ),
                artifact_id=artifact.id,
                generation=artifact.generation,
                status=artifact.status.value,
                failed_gates=[
                    r.gate
                    for r in artifact.gate_results
                    if r.outcome is GateOutcome.FAILED
                ],
            )
        )

    async def _apply_novelty_gate(self, artifact: Artifact) -> None:
        """Stamp the N0/N1 classification onto `artifact` (Gate 4).

        Kept out of `gate_runner` because `NoveltyClassifier.classify` is
        synchronous and talks to Loogle/LeanSearch over the network; running it
        inline would stall every other group's generation for the duration.
        `to_thread` keeps the event loop free.

        A search that raises is a hole in the audit, not a failed artifact:
        the run continues and `novelty_level` stays None, which reads as
        "never classified" rather than as a novelty claim. That distinction is
        the whole point of Gate 4 — `committee_fix_c` shipped 71 artifacts with
        `novelty_level` None and no way to tell that from a checked verdict.
        """
        if self.novelty_classifier is None:
            return
        try:
            await asyncio.to_thread(
                apply_novelty_gate, artifact, self.novelty_classifier
            )
        except Exception as exc:  # noqa: BLE001 - audit hole, not a run-ender
            artifact.novelty_evidence = [f"novelty gate errored: {exc}"[:300]]

    def _blocked_by_gates(self, artifact: Artifact) -> bool:
        """True when some gate positively failed on an otherwise-verified artifact.

        Only `FAILED` blocks. `INCONCLUSIVE` must not: `T2.duplicate` is
        inconclusive by construction whenever no duplicate checker is injected,
        so treating it as blocking would stop every artifact from ever being
        promoted.

        Blocking governs *promotion* — foundation admission and closing a task
        in the dependency graph — never `status`. "Lean accepted it" and "it is
        safe to build on" are separate facts; collapsing them is what let a
        file containing only `-- Your LEAN 4 code here` close the Yoneda
        milestone in `committee_fix_c`.
        """
        return any(r.outcome is GateOutcome.FAILED for r in artifact.gate_results)

    def _promote_to_foundation(self, artifact: Artifact) -> None:
        """Add a verified artifact to the foundation, and say so if it's refused."""
        try:
            self.foundation.add_artifact(artifact)
        except ValueError:
            return  # Skip if artifact has issues
        reason = self.foundation.rejection_reason(artifact.id)
        if reason:
            artifact.notes = (
                artifact.notes or ""
            ) + f"\n[Not promoted to foundation — {reason}]"
            print(f"  [foundation] refused {artifact.id}: {reason}")

    def _tag_name(self, tag: str) -> str | None:
        """The name of a tag's statement, from the goal, else the task graph."""
        normalized = tag.strip("\"'")
        if self.goal:
            for defn in self.goal.definitions:
                if defn.tag == normalized:
                    return defn.name
        graph = self.dependency_graph
        if graph is not None and normalized in graph.nodes:
            return graph.nodes[normalized].name
        return None

    def _closes_tag(self, tag: str, artifact: Artifact) -> bool:
        """Whether a verified artifact closes `tag`: it must declare its statement.

        A tag with no known name has nothing to match against and closes as
        before; `mark_formalized` ignores a tag the goal doesn't have anyway.
        """
        name = self._tag_name(tag)
        code = artifact.lean_code or ""
        if name is None or tag_name_matches(name, code):
            return True
        declared = ", ".join(d.name for d in named_declarations(code) if d.name)
        print(
            f"  [goal] {tag} not closed by {artifact.id}: "
            f'declares {declared or "nothing"}, none matches "{name}"'
        )
        return False

    def _close_or_partial(self, tag: str, artifact: Artifact) -> None:
        """Close `tag` on an artifact that declares its statement, as far as it covers it.

        The one place closure is decided, after promotion, the name rule and
        the coverage read. Every part covered closes the tag, and so does an
        artifact nobody read. Some parts missing leaves the tag partial, with
        the artifact kept for the next group to extend. No part covered means
        the artifact is some other statement, and it closes nothing.
        """
        graph = self.dependency_graph
        coverage = artifact.coverage or {}
        missing = [label for label, covered in coverage.items() if not covered]
        name = re.sub(r"-[0-9a-f]{8}$", "", artifact.id)
        if not missing:
            if artifact.coverage is None:
                print(f"  [goal] {tag} closed without a coverage read")
            if graph is not None:
                graph.update_status(tag, TaskStatus.DONE, artifact.id)
            if self.goal:
                self.goal.mark_formalized(tag, artifact.id)
            return
        if len(missing) == len(coverage):
            print(
                f"  [goal] {tag} not closed by {name}: covers no part of the statement"
            )
        elif self.goal and self.goal.mark_partial(tag, artifact.id, missing):
            covered = ", ".join(label for label in coverage if label not in missing)
            print(
                f"  [goal] {tag} partial: {name} covers {covered}; "
                f"missing {', '.join(missing)}"
            )
            if graph is not None:
                graph.mark_partial(tag, artifact.id)
            return
        # Nothing new: the tag goes back to what it was, open or partial.
        if graph is not None:
            graph.update_status(tag, TaskStatus.AVAILABLE)

    def _partial_brief(self, tag: str) -> str | None:
        """What a group assigned a partly covered statement is told, or None.

        Built from data: the foundation entries of the artifact to extend, its
        coverage read and the statement's own parts. Without it a group
        redeclares the name the foundation already holds and is refused.
        """
        defn = next(
            (d for d in (self.goal.definitions if self.goal else []) if d.tag == tag),
            None,
        )
        if defn is None or not defn.partial or not defn.artifact_ids:
            return None
        artifact = self.library.artifacts.get(defn.artifact_ids[-1])
        if artifact is None:
            return None
        entries = [e for e in self.foundation.entries if e.artifact_id == artifact.id]
        if not entries:
            return None
        named = [e for e in entries if tag_name_matches(defn.name, e.lean_code)]
        name = (named or entries)[-1].name
        covered = [label for label, ok in (artifact.coverage or {}).items() if ok]
        parts = dict(statement_parts(defn.content))
        return "\n".join(
            [
                "This statement is already formalized in part. The foundation holds:",
                *(f"  {entry.declaration_header()}" for entry in entries),
                f"It covers: {', '.join(covered)}.",
                "It is missing:",
                *(f"  {label}: {parts.get(label, '')}" for label in defn.missing),
                f"Do not declare `{name}` again: the foundation refuses a name it "
                "already holds.",
                f"Declare a new name that builds on `{name}` and adds what is "
                f"missing, for example `structure <NewName> extends {name} where …` "
                "when it is a structure.",
            ]
        )

    def _release_gate_blocked_task(self, tag: str, artifact: Artifact) -> None:
        """Offer a task again after a gate kept its artifact out.

        Left in progress it's never offered again and its dependents stay locked,
        which on a goal with one available task ends the run's progress for good.
        A task another group finished stays done.
        """
        self._note_gate_block(artifact)
        graph = self.dependency_graph
        if graph is None or tag not in graph.nodes:
            return
        graph.update_status(tag, TaskStatus.AVAILABLE)
        if graph.nodes[tag].status is TaskStatus.AVAILABLE:
            print(f"  [graph] {tag} offered again: a gate kept {artifact.id} out")

    def _note_gate_block(self, artifact: Artifact) -> None:
        """Record on the artifact why it was verified but not promoted.

        `gate_results` already carries the verdicts for `artifacts.json`; this
        puts the reason where a human reading the notes will see it, so a
        verified-but-unpromoted artifact does not look like a bookkeeping bug.
        """
        failed = "; ".join(
            f"{r.gate}: {r.reason}"
            for r in artifact.gate_results
            if r.outcome is GateOutcome.FAILED
        )
        artifact.notes = (
            artifact.notes or ""
        ) + f"\n[Not promoted to foundation — gate failure: {failed}]"

    def _content_violation(self, code: str) -> str | None:
        """Why `code` is not a formalization attempt at all, or None if it is.

        A file of comments compiles with zero errors and zero sorries, so the
        verifier reports success and the artifact is promoted. That is not a
        hypothetical: in `committee_fix_c` three artifacts contained exactly
        the scribe's own prompt scaffold, `-- Your LEAN 4 code here`, and one
        of them closed the Yoneda Lemma milestone.

        Checked before Lean runs, alongside the import restrictions, because a
        submission introducing nothing should never reach the verifier, enter
        the foundation, or consume a Lean invocation.
        """
        if not code or not code.strip():
            return "Empty submission: no Lean code was produced."
        if not named_declarations(code):
            return (
                "Contentless submission: no named declaration. Comments, "
                "imports and `example`s alone are not a formalization — "
                "emit a `theorem`, `def`, `structure` or `class`."
            )
        return None

    async def _verify_admissible(self, code: str) -> VerificationResult:
        """Verify `code`, rejecting inadmissible submissions before Lean runs.

        The single funnel for every verification in the class, so the standard,
        iterative and committee paths cannot drift on what they will accept.

        Two failures Lean reports without naming the fix are named here. An
        import of a module the project's packages don't have is refused before
        Lean runs, with the nearest real module names; only a module certainly
        absent is (see `ModuleResolver`). When Lean fails on code using
        Mathlib's scoped category notation without `open CategoryTheory`, a
        line saying so follows Lean's own error.
        """
        from dataclasses import replace

        from lms.lean.imports import missing_import_error, scoped_notation_hint
        from lms.lean.interface import LEAN_GRADE_KINDS

        blocked = self._content_violation(code)
        if blocked is not None:
            return self._rejected(code, blocked)
        if self.verifier is None:
            return self._rejected(code, "No verifier configured")

        def allows(module: str) -> bool:
            """Whether the goal's import policy accepts `module`."""
            return self.goal is None or self.goal.validate_code(f"import {module}")[0]

        project = getattr(self.verifier, "project", None)
        project_dir = getattr(project, "project_dir", None)
        if isinstance(project_dir, Path):
            missing = missing_import_error(code, project_dir, permitted=allows)
            if missing is not None:
                return self._rejected(code, missing)
        result = await self.verifier.verify(code)
        if result.success or result.verifier_kind not in LEAN_GRADE_KINDS:
            return result
        foundation = [self.foundation.seed_source]
        foundation.extend(entry.lean_code for entry in self.foundation.entries)
        hint = scoped_notation_hint(
            code,
            foundation_source="\n".join(foundation),
            # Under a goal that forbids it, the notation can only be the
            # foundation's, and `open CategoryTheory` would name nothing.
            category_theory_importable=allows("Mathlib.CategoryTheory.Category.Basic"),
        )
        if hint is None:
            return result
        error = f"{result.error}\n{hint}" if result.error else hint
        return replace(result, error=error)

    def _rejected(self, code: str, error: str) -> VerificationResult:
        """A failure decided before the verifier ran (e.g. import restrictions).

        Still stamped with the configured verifier's provenance so that every
        result in a run reports which machinery the run was using.
        """
        return VerificationResult(
            success=False,
            code=code,
            error=error,
            verifier_kind=self.verifier.verifier_kind if self.verifier else "mock",
            verifier_id=self.verifier.verifier_id if self.verifier else "none",
        )

    def verifier_metadata(self) -> dict[str, Any]:
        """Provenance block recorded with every experiment.

        Without this, a run's artifacts cannot be told apart from any other
        run's after the fact — which is exactly how a mock run came to
        calibrate the three-text roadmap.
        """
        if self.verifier is None:
            return {"kind": None, "id": None, "lean_version": None, "mathlib_rev": None}
        return {
            "kind": self.verifier.verifier_kind,
            "id": self.verifier.verifier_id,
            **self.verifier.toolchain_info(),
        }

    async def _timed_review(
        self, agent: Agent, pending: PendingReview, budget: TokenBudget | None = None
    ) -> tuple[ReviewResult | None, float]:
        """Run one review and measure its wall-clock.

        The reviewer gets the goal's header and the goal's own text of the
        statement the artifact claims, in every mode. Returns no result when
        the token cap stopped the review before it was asked for.
        """
        if budget is not None and not budget.allow():
            return None, 0.0
        start = time.monotonic()
        result = await agent.review(
            pending,
            trace_store=self.trace_store,
            goal_context=self._goal_header(),
            source_statement=self._statement_for_review(pending.artifact.stacks_tag),
            foundation_context=self.foundation.get_context_for_agent(),
        )
        if budget is not None:
            budget.charge(result.tokens_used)
        return result, time.monotonic() - start

    def _adopted_rewrite(
        self, reviewer_id: str, original: str | None, rewrite: str | None
    ) -> str | None:
        """A reviewer's MODIFY code, or None when it must not replace the original.

        A rewrite that removes the foundation import from code that imports
        the foundation and names something in it, seed included, no longer
        compiles and undoes the reuse this project measures. The original
        goes to Lean instead.
        """
        if rewrite is None or not _FOUNDATION_IMPORT_RE.search(original or ""):
            return rewrite
        if _FOUNDATION_IMPORT_RE.search(rewrite):
            return rewrite
        if not self._names_foundation_entry(original or ""):
            return rewrite
        print(
            f"  [review] MODIFY by {reviewer_id} not adopted: "
            f"drops {self.foundation.get_import_statement()}"
        )
        return None

    def _names_foundation_entry(self, lean_code: str) -> bool:
        """Whether the code uses a name the foundation holds, seed included.

        `_derive_references` leaves the seed out on purpose: reuse is measured
        against what agents built. Code that uses the seed's `Category` still
        needs the foundation's import. Comments and names the code declares
        itself do not count, as there.
        """
        code = _LINE_COMMENT_RE.sub("", _BLOCK_COMMENT_RE.sub("", lean_code))
        own = set(_DECL_NAME_RE.findall(code))
        held = (*self.foundation.seed_entries, *self.foundation.entries)
        return any(
            entry.name and entry.name not in own and _uses_name(code, entry.name)
            for entry in held
        )

    async def _read_coverage(
        self,
        artifact: Artifact,
        turn: int,
        generation: int,
        budget: TokenBudget,
        rewritten_by: str | None = None,
    ) -> int:
        """Have an agent that did not write a verified artifact read its coverage.

        The reader sees the statement's parts and the code Lean accepted, and
        its read is stored on the artifact. The read is a record only: it does
        not change whether the artifact is promoted or its tag closes.

        Neither the artifact's author nor the reviewer whose MODIFY it
        adopted (`rewritten_by`) reads it: both wrote the code under read.
        The artifact stays "not read" when its tag names no goal statement,
        when no other agent is left, or when the token cap refuses the call.
        Readers are taken in turn, as the review committee's are.

        Returns:
            The tokens the read cost, already added to the run's totals.
        """
        tag = (artifact.stacks_tag or "").strip("\"'")
        definitions = self.goal.definitions if self.goal else []
        statement = next((d for d in definitions if d.tag == tag), None)
        wrote_it = {artifact.created_by, rewritten_by}
        outside = [agent for agent in self.agents if agent.id not in wrote_it]
        if statement is None or not outside or not budget.allow():
            return 0
        reader = outside[turn % len(outside)]
        start = time.monotonic()
        artifact.coverage, usage = await scoped(
            f"g{generation}:coverage-{turn}:{reader.id}",
            reader.read_coverage(
                artifact, statement_parts(statement.content), self.trace_store
            ),
        )
        budget.charge(usage)
        tokens = usage.total_tokens if usage else 0
        self.total_tokens_used += tokens
        self.tokens_by_agent[reader.id] = (
            self.tokens_by_agent.get(reader.id, 0) + tokens
        )
        self.ledger.record(
            AttemptRecord(
                statement_key=statement_key(
                    artifact.stacks_tag, artifact.lean_code, artifact.natural_language
                ),
                agent_id=reader.id,
                generation=generation,
                prompt_tokens=usage.input_tokens if usage else 0,
                completion_tokens=usage.output_tokens if usage else 0,
                wall_clock_s=time.monotonic() - start,
                outcome="coverage",
            )
        )
        return tokens

    def _review_rng(self, generation: int) -> random.Random:
        """The generator that assigns this generation's peer reviews.

        Derived from the run's sampling seed when there is one, so a re-run at
        the same seed hands each reviewer the same artifact; the process-wide
        `random` made the assignment differ from run to run.
        """
        seed = self.provider.config.seed if self.provider else None
        if seed is None:
            return random.Random()
        return random.Random(f"{seed}:review:{generation}")

    def _generation_budget(self) -> TokenBudget:
        """The cap every call in one generation is checked against.

        A cap of 0 is no cap, as it is for the check between generations.
        """
        return TokenBudget(limit=self.max_tokens or None, used=self.total_tokens_used)

    def _report_budget_stop(self, budget: TokenBudget, generation: int) -> bool:
        """Log a generation the cap cut short; True if it was."""
        if not budget.refused:
            return False
        print(
            f"  [budget] token cap reached during generation {generation} "
            f"({budget.used:,}/{budget.limit or 0:,}); {budget.refused} LLM "
            f"call{'' if budget.refused == 1 else 's'} not issued"
        )
        return True

    def _goal_header(self) -> str:
        """The goal as flat and iterative agents see it, minus its statements.

        Name, source, description, progress, import policy and required
        preamble: the same `Goal.header_context` that opens agents'
        `Goal.to_prompt_context`, so committees, reviewers and agents cannot
        be told different things about the goal.
        Committee agents used to get none of it: in batch q5 no committee
        agent saw the Track B preamble naming Mathlib's fibred-category API.
        """
        if self.goal is None:
            return ""
        return self.goal.header_context()

    def _statement_for_review(self, tag: str | None) -> str:
        """The goal's text of the statement tagged `tag`, for its reviewer."""
        if self.goal is None or not tag:
            return "Not available: the artifact names no goal statement."
        normalized = tag.strip("\"'")
        for defn in self.goal.definitions:
            if defn.tag == normalized:
                return f"{defn.tag}: {defn.name}\n\n{defn.content}"
        return f"Not available: the goal has no statement tagged {tag!r}."

    def _settle_references(self, artifact: Artifact) -> None:
        """Add the foundation entries the artifact's code uses to its references.

        Reuse is the ratchet measure, so every mode records it the same way:
        what the code uses, whatever the author cited. Self-report only ever
        adds to what the code shows.
        """
        derived = self._derive_references(
            artifact.lean_code or "", generation=artifact.generation
        )
        merged = (set(artifact.references) | derived) - {artifact.id}
        artifact.references = sorted(merged)

    def _tally_references(self, artifacts: list[Artifact]) -> tuple[int, int]:
        """(referencing, fresh) over artifacts with settled references.

        Each referencing artifact is also credited to its creator's
        per-agent stats, where it has them.
        """
        referencing = 0
        for artifact in artifacts:
            if artifact.references:
                referencing += 1
                stats = self.artifacts_by_agent.get(artifact.created_by)
                if stats is not None:
                    stats["referenced"] += 1
        return referencing, len(artifacts) - referencing

    def _committee_provider(self, seat: int) -> BaseLLMProvider:
        """The provider for one committee seat: 0 is the planning panel and
        group `k` (1-based, in assignment order) is seat `k`.

        A mixed society gives agent `i` provider `i`. Committee seats map onto
        the same list the same way, instead of every seat running on the
        first provider. With one provider every seat gets it.
        """
        return self.providers[seat % len(self.providers)]

    def _ledger_propose_response(
        self,
        agent: Agent,
        response: AgentResponse,
        elapsed: float,
        generation: int,
    ) -> None:
        """Attribute one propose() response's spend across its artifacts.

        Tokens split across the parsed artifacts with the division remainder
        going to the first, so conservation against the society total is
        exact. A response that parses to zero artifacts is pure overhead —
        recorded, never dropped: at low success rates that spend is most of
        the bill.
        """
        usage = response.tokens_used
        prompt = usage.input_tokens if usage else 0
        completion = usage.output_tokens if usage else 0
        artifacts = response.proposed_artifacts
        if not artifacts:
            self.ledger.record_overhead(
                agent_id=agent.id,
                generation=generation,
                prompt_tokens=prompt,
                completion_tokens=completion,
                wall_clock_s=elapsed,
                outcome="no_artifact",
            )
            return
        n = len(artifacts)
        for i, artifact in enumerate(artifacts):
            p, c = prompt // n, completion // n
            if i == 0:
                p += prompt % n
                c += completion % n
            self.ledger.record(
                AttemptRecord(
                    statement_key=statement_key(
                        artifact.stacks_tag,
                        artifact.lean_code,
                        artifact.natural_language,
                    ),
                    agent_id=agent.id,
                    generation=generation,
                    prompt_tokens=p,
                    completion_tokens=c,
                    wall_clock_s=elapsed / n,
                    outcome="proposed",
                )
            )

    async def _run_generation_iterative(
        self,
        generation: int,
        artifacts_created: int,
        artifacts_verified: int,
        artifacts_referenced: int,
        fresh_creations: int,
        generation_tokens: int,
    ) -> GenerationResult:
        """Run a generation in iterative mode (each agent gets multiple attempts).

        In iterative mode:
        - Each agent calls propose_iterative with the verifier
        - No separate peer review phase (verification happens in the loop)
        - Agents write up their learnings which go to textbook
        """

        # Create verify function for agents
        async def verify_fn(code: str) -> VerificationResult:
            # Check import restrictions first
            if self.goal and (self.goal.allowed_imports or self.goal.forbidden_imports):
                valid, error = self.goal.validate_code(code)
                if not valid:
                    return self._rejected(code, f"Import restriction: {error}")
            # Run LEAN verification
            return await self._verify_admissible(code)

        # Run all agents in parallel with iterative proposals
        budget = self._generation_budget()
        iterative_tasks = [
            scoped(
                f"g{generation}:iterative:{agent.id}",
                agent.propose_iterative(
                    library=self.library,
                    verify_fn=verify_fn,
                    goal=self.goal,
                    textbook=self.textbook,
                    max_attempts=self.max_attempts,
                    foundation=self.foundation,
                    ledger=self.ledger,
                    trace_store=self.trace_store,
                    budget=budget,
                ),
            )
            for agent in self.agents
        ]
        responses: list[IterativeResponse] = await asyncio.gather(*iterative_tasks)
        attempts_total = 0

        # Process results
        for agent, response in zip(self.agents, responses):
            # Track tokens
            generation_tokens += response.total_tokens
            self.total_tokens_used += response.total_tokens
            if agent.id not in self.tokens_by_agent:
                self.tokens_by_agent[agent.id] = 0
            self.tokens_by_agent[agent.id] += response.total_tokens

            # Initialize per-agent stats
            if agent.id not in self.artifacts_by_agent:
                self.artifacts_by_agent[agent.id] = {
                    "created": 0,
                    "verified": 0,
                    "referenced": 0,
                }

            # Attempts are attempts, not artifacts. Counting every retry as
            # "created" inflated the denominator of any per-artifact rate by
            # the retry count; only what actually enters the library counts.
            attempts_total += len(response.attempts)

            # Process final artifact
            if response.final_artifact:
                artifact = response.final_artifact
                await self._apply_gates(artifact)
                artifacts_created += 1
                self.artifacts_by_agent[agent.id]["created"] += 1

                self._settle_references(artifact)
                if artifact.references:
                    artifacts_referenced += 1
                    self.artifacts_by_agent[agent.id]["referenced"] += 1
                else:
                    fresh_creations += 1

                if artifact.verified:
                    artifacts_verified += 1
                    self.artifacts_by_agent[agent.id]["verified"] += 1

                    # Add to foundation for future generations to import,
                    # unless a gate failed (see the standard path).
                    if self._blocked_by_gates(artifact):
                        self._note_gate_block(artifact)
                    else:
                        self._promote_to_foundation(artifact)

                    # Add successful insights to textbook
                    if artifact.notes:
                        topics = [artifact.stacks_tag] if artifact.stacks_tag else []
                        topics.append(artifact.type.value)
                        title = f"[VERIFIED] {artifact.natural_language[:60]}"
                        self.textbook.add(
                            content=artifact.notes,  # Full notes
                            author=artifact.created_by,
                            generation=artifact.generation,
                            topics=topics,
                            title=title,
                            entry_type="success",
                        )

                    # Track goal progress
                    if (
                        self.goal
                        and artifact.stacks_tag
                        and self._closes_tag(artifact.stacks_tag, artifact)
                    ):
                        self._close_or_partial(artifact.stacks_tag, artifact)

                # Add to library
                self.library.add(artifact)

                # Link references so reuse is measurable. This call existed
                # only in the flat pipeline, so every --iterative run before
                # it reported Reuse Rate 0.0% by construction — including runs
                # where reuse demonstrably happened (shakedown_3x3_d).
                for ref_id in artifact.references:
                    if ref_id in self.library:
                        self.library.add_reference(artifact.id, ref_id)

            # Add writeup to textbook (valuable whether success or failure)
            if response.writeup:
                topics = ["writeup", "iterative"]
                if self.goal:
                    # Add the goal tags that are still pending
                    pending = [d.tag for d in self.goal.definitions if not d.formalized]
                    topics.extend(pending[:2])  # Add up to 2 pending tags

                # Use agent-provided title if available, otherwise generate one
                status = "SUCCESS" if response.success else "FAILED"
                if response.writeup_title:
                    title = f"[{status}] {response.writeup_title}"
                else:
                    # Fallback: extract first sentence or first 80 chars
                    first_line = response.writeup.split("\n")[0].strip()
                    if len(first_line) > 80:
                        first_line = first_line[:77] + "..."
                    title = f"[{status}] {first_line}"

                self.textbook.add(
                    content=response.writeup,  # Full content, no truncation
                    author=agent.id,
                    generation=generation,
                    topics=topics,
                    title=title,
                    entry_type="success" if response.success else "writeup",
                )

        self.current_generation = generation + 1

        result = GenerationResult(
            generation=generation,
            artifacts_created=artifacts_created,
            artifacts_verified=artifacts_verified,
            artifacts_referenced=artifacts_referenced,
            fresh_creations=fresh_creations,
            tokens_used=generation_tokens,
            attempts_total=attempts_total,
            reviews_total=0,  # No peer review in iterative mode
            reviews_approved=0,
            reviews_rejected=0,
            reviews_modified=0,
            budget_stopped=self._report_budget_stop(budget, generation),
        )
        self.results.append(result)
        return result

    async def run_generation_with_groups(self, generation: int) -> GenerationResult:
        """Run a generation using the Working Group (committee) architecture.

        This method uses:
        1. PlanningPanel to allocate tasks to groups
        2. WorkingGroups for synchronous agent collaboration
        3. A review committee that screens group output before verification
        4. LEAN verification of surviving artifacts
        5. Foundation.lean accumulation of verified code

        Prefer calling `run_generation` with `use_working_groups = True`; that
        wrapper also persists the foundation after a verifying generation.

        Args:
            generation: Current generation number

        Returns:
            GenerationResult with metrics for this generation

        Raises:
            ValueError: If there is no goal and no pre-built dependency graph —
                committee mode has nothing to allocate without one.
        """
        # Check budget before starting
        if self.max_tokens and self.total_tokens_used >= self.max_tokens:
            raise BudgetExceeded(
                f"Token budget exceeded: {self.total_tokens_used}/{self.max_tokens}"
            )

        # Agents serve as the review committee here, and a reviewer stamps
        # its records with its own generation.
        for agent in self.agents:
            agent.generation = generation

        # Initialize dependency graph from goal if not already done
        if self.dependency_graph is None and self.goal:
            self.dependency_graph = DependencyGraph.from_goal(self.goal)

        if self.dependency_graph is None:
            # This used to silently fall back to flat mode, so a misconfigured
            # committee run produced a plausible-looking flat run with no error
            # and no log line. A committee run without a task graph is a
            # configuration error, not a preference.
            raise ValueError(
                "Committee mode requires a goal: the planning panel allocates "
                "tasks from the goal's dependency graph. Pass a goal (--goal) "
                "or disable use_working_groups."
            )

        # Initialize counters
        artifacts_created = 0
        artifacts_verified = 0
        generation_tokens = 0
        reviews_total = 0
        reviews_approved = 0
        reviews_rejected = 0
        reviews_modified = 0

        # Get Foundation summary for context
        foundation_summary = self._get_foundation_summary()
        goal_header = self._goal_header()
        budget = self._generation_budget()
        # Every artifact built this generation, its references settled.
        built: list[Artifact] = []

        # ===== PHASE 1: PLANNING =====
        if self.use_planning_panel:
            panel = PlanningPanel(
                provider=self._committee_provider(0),
                graph=self.dependency_graph,
                textbook=self.textbook,
                foundation_summary=foundation_summary,
                n_groups=self.n_working_groups,
                ledger=self.ledger,
                trace_store=self.trace_store,
                goal_context=goal_header,
                budget=budget,
            )
            assignments = await panel.run_session(generation)
            # Panel spend used to be dropped on the floor: not in the ledger,
            # not in the society totals, not counted against the budget.
            generation_tokens += panel.tokens_used
            self.total_tokens_used += panel.tokens_used
        else:
            # Use default assignments without LLM
            available = self.dependency_graph.available_tasks()
            assignments = create_default_assignments(available, self.n_working_groups)

        if not assignments:
            # No tasks available; the planning spend is still real
            result = GenerationResult(
                generation=generation,
                artifacts_created=0,
                artifacts_verified=0,
                artifacts_referenced=0,
                fresh_creations=0,
                tokens_used=generation_tokens,
                budget_stopped=self._report_budget_stop(budget, generation),
            )
            self.results.append(result)
            return result

        # Mark assigned tasks as in progress. A group given a partly covered
        # statement is told what is there and what is missing.
        for assignment in assignments:
            brief = self._partial_brief(assignment.task_tag)
            if brief:
                assignment.guidance = f"{brief}\n\n{assignment.guidance}"
            self.dependency_graph.update_status(
                assignment.task_tag, TaskStatus.IN_PROGRESS
            )

        # ===== PHASE 2: WORKING GROUPS (parallel) =====
        groups = []
        for seat, assignment in enumerate(assignments, start=1):
            task_content = self._get_task_content(assignment.task_tag)
            config = WorkingGroupConfig(
                group_id=assignment.group_id,
                task_tag=assignment.task_tag,
                task_name=assignment.task_name,
                task_content=task_content,
                guidance=assignment.guidance,
                max_turns=self.max_turns_per_group,
                members_per_role=self._committee_members_per_role(),
            )
            group = WorkingGroup(
                config=config,
                provider=self._committee_provider(seat),
                foundation_summary=foundation_summary,
                ledger=self.ledger,
                generation=generation,
                trace_store=self.trace_store,
                goal_context=goal_header,
                budget=budget,
            )
            groups.append(group)

        # Run all groups in parallel
        # Scoped by position: group ids come from the panel's reply and need
        # not be unique.
        group_results = await asyncio.gather(
            *[
                scoped(f"g{generation}:group-{i}", g.run_session())
                for i, g in enumerate(groups)
            ]
        )

        # Group-session spend used to be dropped like the panel's; it is the
        # bulk of a committee generation's bill.
        for group in groups:
            generation_tokens += group.tokens_used
            self.total_tokens_used += group.tokens_used

        # ===== PHASE 3: BUILD ARTIFACTS =====
        pending_reviews: list[tuple[PendingReview, WorkingGroup]] = []
        for group_result, group in zip(group_results, groups):
            if not group_result:
                # Group failed to produce artifact
                self.dependency_graph.update_status(
                    group.config.task_tag, TaskStatus.AVAILABLE
                )
                continue

            # Extract lean code from group result. The scribe's payload can
            # carry a YAML block-scalar header and per-line indentation (the
            # HARN-02 leak, seen again on the 2026-08-19 smoke: code starting
            # with '|\n  import ...'), so clean before Lean ever sees it and
            # keep the raw capture on the artifact record.
            lean_code_raw = group_result.get("lean", group_result.get("blackboard", ""))
            lean_code = _clean_lean_code(lean_code_raw) or ""
            if not lean_code:
                self.dependency_graph.update_status(
                    group.config.task_tag, TaskStatus.AVAILABLE
                )
                continue
            # Counted only once there is an artifact: a session that produced
            # no code adds nothing to the library.
            artifacts_created += 1

            # Create artifact
            artifact_name = group_result.get("name", f"group_{group.config.group_id}")
            artifact_id = (
                f"{artifact_name}-{hashlib.sha1(lean_code.encode()).hexdigest()[:8]}"
            )
            artifact = Artifact(
                id=artifact_id,
                type=_committee_artifact_type(group_result.get("type")),
                natural_language=group_result.get(
                    "description", group.config.task_name
                ),
                lean_code=lean_code,
                lean_code_raw=lean_code_raw,
                references=list(group_result.get("references") or []),
                # Always the validated assignment tag. The scribe stamps its
                # own (smoke_c/d wrote "CAT-0013" for task 0013), and goal
                # progress keys on this field — a decorated tag makes
                # mark_formalized silently no-op.
                stacks_tag=group.config.task_tag,
                created_by=f"group-{group.config.group_id}",
                generation=generation,
                notes=group_result.get("notes"),
            )
            pending_reviews.append((PendingReview(artifact=artifact), group))

            # The transcript is the record of the session; it goes to the
            # textbook whatever the review or the verifier later decide.
            self.textbook.add(
                content=group.get_transcript(),
                author=f"group-{group.config.group_id}",
                generation=generation,
                topics=[group.config.task_tag, "transcript"],
                title=f"[GROUP {group.config.group_id}] {group.config.task_name}",
                entry_type="transcript",
            )

        # ===== PHASE 4: REVIEW COMMITTEE =====
        # The stage the pipeline always intended and never had: committee
        # output is reviewed before it reaches the verifier. Reviewers are the
        # society's agents — idle in committee mode — through the same tested
        # `Agent.review` path the flat pipeline uses. MODIFY is honored, so a
        # reviewer can repair code rather than only veto it.
        rewriters: dict[str, str] = {}
        if self.use_peer_review and pending_reviews and self.agents:
            reviewers = [
                self.agents[i % len(self.agents)] for i in range(len(pending_reviews))
            ]
            review_results: list[
                tuple[ReviewResult | None, float]
            ] = await asyncio.gather(
                *[
                    # By item as well as reviewer: one agent can review several.
                    scoped(
                        f"g{generation}:review-{i}:{reviewer.id}",
                        self._timed_review(reviewer, pending, budget),
                    )
                    for i, (reviewer, (pending, _)) in enumerate(
                        zip(reviewers, pending_reviews)
                    )
                ]
            )

            surviving: list[tuple[PendingReview, WorkingGroup]] = []
            for (pending, group), reviewer, (review, review_elapsed) in zip(
                pending_reviews, reviewers, review_results
            ):
                if review is None:
                    # The token cap stopped this review: on to verification
                    # unreviewed, as with use_peer_review off.
                    surviving.append((pending, group))
                    continue
                reviews_total += 1
                if reviewer.id not in self.reviews_by_agent:
                    self.reviews_by_agent[reviewer.id] = {
                        "given": 0,
                        "approved": 0,
                        "rejected": 0,
                        "modified": 0,
                    }
                self.reviews_by_agent[reviewer.id]["given"] += 1

                if review.tokens_used:
                    tokens = review.tokens_used.total_tokens
                    generation_tokens += tokens
                    self.total_tokens_used += tokens
                    self.tokens_by_agent[reviewer.id] = (
                        self.tokens_by_agent.get(reviewer.id, 0) + tokens
                    )

                # Review spend belongs to the reviewed statement's cost
                self.ledger.record(
                    AttemptRecord(
                        statement_key=statement_key(
                            pending.artifact.stacks_tag,
                            pending.artifact.lean_code,
                            pending.artifact.natural_language,
                        ),
                        agent_id=reviewer.id,
                        generation=generation,
                        prompt_tokens=review.tokens_used.input_tokens
                        if review.tokens_used
                        else 0,
                        completion_tokens=review.tokens_used.output_tokens
                        if review.tokens_used
                        else 0,
                        wall_clock_s=review_elapsed,
                        outcome="review",
                    )
                )

                if review.decision == "REJECT":
                    reviews_rejected += 1
                    self.reviews_by_agent[reviewer.id]["rejected"] += 1
                    artifact = pending.artifact
                    artifact.verification_error = (
                        f"Rejected by review committee ({reviewer.id}): "
                        f"{review.reasoning}"
                    )
                    self._settle_references(artifact)
                    built.append(artifact)
                    self.library.add(artifact)
                    self.dependency_graph.update_status(
                        group.config.task_tag, TaskStatus.AVAILABLE
                    )
                    continue

                if review.decision == "MODIFY" and review.modified_code:
                    reviews_modified += 1
                    self.reviews_by_agent[reviewer.id]["modified"] += 1
                    rewrite = self._adopted_rewrite(
                        reviewer.id, pending.artifact.lean_code, review.modified_code
                    )
                    if rewrite is not None:
                        rewriters[pending.artifact.id] = reviewer.id
                        pending.artifact.lean_code = rewrite
                        pending.artifact.notes = (
                            pending.artifact.notes or ""
                        ) + f"\n[Modified by {reviewer.id}]"
                else:
                    reviews_approved += 1
                    self.reviews_by_agent[reviewer.id]["approved"] += 1

                surviving.append((pending, group))

            pending_reviews = surviving

        # ===== PHASE 5: VERIFICATION =====
        to_read: list[tuple[int, Artifact, str | None]] = []
        to_close: list[tuple[str, Artifact]] = []
        for turn, (pending, group) in enumerate(pending_reviews):
            artifact = pending.artifact
            lean_code = artifact.lean_code or ""

            # Verify with LEAN
            if self.verifier:
                # An import violation never reaches Lean, but it enters the
                # same repair loop a compile error does. The previous
                # hard-fail spent zero repair turns on the one error class
                # whose message names the exact fix.
                verify_result: VerificationResult | None = None
                last_error = self._import_violation(lean_code)
                if last_error is None:
                    verify_result = await self._verify_admissible(lean_code)
                    last_error = verify_result.error

                # A failed verify goes back to the group's scribe with the
                # Lean error, up to max_repair_attempts times. One-shot
                # committee groups burned a whole ~30K-token session per
                # failure while the iterative path fixed the same error
                # classes with a single feedback turn (committee_real_a).
                repair_tokens_before = group.tokens_used
                attempts_used = 0
                while (
                    verify_result is None or not verify_result.success
                ) and attempts_used < self.max_repair_attempts:
                    attempts_used += 1
                    repaired = await group.repair(
                        lean_code, last_error or "unknown error"
                    )
                    new_code = _clean_lean_code((repaired or {}).get("lean", "")) or ""
                    # The artifact parser falls back to the blackboard, which
                    # can hand back the code that just failed — stop rather
                    # than re-verify it.
                    if not new_code or new_code == lean_code:
                        break
                    blocked = self._import_violation(new_code)
                    if blocked is not None:
                        # Burns an attempt; the restriction is the error
                        # the next repair turn sees. The offending code is
                        # never adopted and never reaches Lean.
                        last_error = blocked
                        continue
                    lean_code = new_code
                    artifact.lean_code = new_code
                    artifact.notes = (
                        artifact.notes or ""
                    ) + f"\n[Repaired by scribe, attempt {attempts_used}]"
                    verify_result = await self._verify_admissible(lean_code)
                    last_error = verify_result.error

                # Phase 2 summed session spend before repairs existed; the
                # repair delta would otherwise vanish from the totals.
                repair_tokens = group.tokens_used - repair_tokens_before
                generation_tokens += repair_tokens
                self.total_tokens_used += repair_tokens

                # verify_result stays None when every draft was blocked on
                # imports — Lean never ran, and the artifact fails with the
                # restriction message as its error.
                artifact.status = (
                    verify_result.status
                    if verify_result is not None
                    else VerificationStatus.FAILED
                )
                await self._apply_gates(artifact)

                if verify_result is not None and verify_result.success:
                    artifacts_verified += 1
                    to_read.append((turn, artifact, rewriters.get(artifact.id)))

                    # A gate failure blocks promotion but not the count: Lean
                    # did accept it. Leaving the task un-DONE is the point --
                    # `committee_fix_c` closed the Yoneda milestone with a
                    # file containing only the scribe's prompt scaffold, and
                    # the graph then released everything downstream of it.
                    promoted = not self._blocked_by_gates(artifact)
                    if not promoted:
                        self._release_gate_blocked_task(group.config.task_tag, artifact)
                    else:
                        self._promote_to_foundation(artifact)

                        # Promotion and closure are separate: the artifact
                        # compiled and may be useful whatever it declares,
                        # but only the tag's own statement closes the tag.
                        if self._closes_tag(group.config.task_tag, artifact):
                            to_close.append((group.config.task_tag, artifact))
                        else:
                            self.dependency_graph.update_status(
                                group.config.task_tag, TaskStatus.AVAILABLE
                            )

                    # Add to textbook
                    self.textbook.add(
                        content=f"Verified: {artifact.natural_language}\n\n{artifact.notes or ''}",
                        author=artifact.created_by,
                        generation=generation,
                        topics=[group.config.task_tag, "verified"],
                        title=f"[VERIFIED] {group.config.task_name}",
                        entry_type="success",
                    )
                else:
                    artifact.verification_error = last_error
                    self.dependency_graph.update_status(
                        group.config.task_tag, TaskStatus.AVAILABLE
                    )

                    # Add failure to textbook for learning
                    self.textbook.add(
                        content=f"Failed: {artifact.natural_language}\n\nError: {last_error}",
                        author=artifact.created_by,
                        generation=generation,
                        topics=[group.config.task_tag, "error"],
                        title=f"[FAILED] {group.config.task_name}",
                        entry_type="error",
                    )

            # Add to library
            self.library.add(artifact)

            # References are derived from the code, not trusted to the
            # scribe. committee_yolo_a ran with the citation prompt live for
            # all 100 generations and 0 of 266 artifacts carried one — while
            # ~97 failures were reuse *attempts* and one verified artifact
            # (0014) demonstrably built on another (0013).
            self._settle_references(artifact)
            built.append(artifact)

            # Link references so reuse is measurable on committee runs too.
            # This call existed only on the flat and iterative paths, so
            # committee_real_b printed "Ratchet failure detected" on a run
            # whose groups demonstrably built on the foundation.
            for ref_id in artifact.references:
                if ref_id in self.library:
                    self.library.add_reference(artifact.id, ref_id)

        # Coverage is read last, as in flat mode: a read that fails loses
        # nothing Lean accepted, and the tags still close on whatever was read.
        try:
            for turn, artifact, rewriter in to_read:
                generation_tokens += await self._read_coverage(
                    artifact, turn, generation, budget, rewriter
                )
        finally:
            for tag, artifact in to_close:
                self._close_or_partial(tag, artifact)

        # These were initialised to 0 and never incremented, so every
        # committee generation reported no reuse and no fresh work.
        artifacts_referenced, fresh_creations = self._tally_references(built)
        self.current_generation = generation + 1

        result = GenerationResult(
            generation=generation,
            artifacts_created=artifacts_created,
            artifacts_verified=artifacts_verified,
            artifacts_referenced=artifacts_referenced,
            fresh_creations=fresh_creations,
            tokens_used=generation_tokens,
            reviews_total=reviews_total,
            reviews_approved=reviews_approved,
            reviews_rejected=reviews_rejected,
            reviews_modified=reviews_modified,
            budget_stopped=self._report_budget_stop(budget, generation),
        )
        self.results.append(result)
        return result

    def _committee_members_per_role(self) -> dict[Role, int]:
        """Working-group cast scaled by society size.

        committee_6x10 (2026-08-20): `--agents 6` produced the same cast
        and token spend as `--agents 3` — every group seated a fixed
        chair + scribe + one researcher, and society agents only ever
        reviewed. Researchers now scale with the society: floor
        (n_agents / n_groups) per group, never below one, so 6 agents
        over 3 groups seat 2 researchers each and 3 agents reproduce the
        old cast exactly. Chair and scribe stay fixed overhead.
        """
        researchers = max(1, self.n_agents // max(1, self.n_working_groups))
        return {Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: researchers}

    def _import_violation(self, code: str) -> str | None:
        """The goal's import-restriction message for `code`, or None if legal.

        One decision for both the first draft and every repair; the two call
        sites previously duplicated the condition and could drift.
        """
        if self.goal and (self.goal.allowed_imports or self.goal.forbidden_imports):
            valid, error = self.goal.validate_code(code)
            if not valid:
                return f"Import restriction: {error}"
        return None

    def _derive_references(
        self, lean_code: str, generation: int | None = None
    ) -> set[str]:
        """Artifact ids of foundation entries whose names this code uses.

        Comments are stripped first: "-- unlike Category in Mathlib" is
        prose, not reuse. A name the code *declares itself* is excluded —
        redefining `Category` is what T2.duplicate exists to flag, not a
        citation of the entry it shadows.

        With `generation`, only entries from earlier generations count. Code
        from generation `g` was written against the foundation as generation
        `g` began; a sibling promoted earlier in the same generation was not
        importable, so a shared name is a coincidence, not reuse.
        """
        if not self.foundation or not lean_code:
            return set()
        code = _BLOCK_COMMENT_RE.sub("", lean_code)
        code = _LINE_COMMENT_RE.sub("", code)
        own = set(_DECL_NAME_RE.findall(code))
        refs: set[str] = set()
        for entry in self.foundation.entries:
            name = entry.name
            if not name or name in own:
                continue
            if generation is not None and entry.generation >= generation:
                continue
            if _uses_name(code, name):
                refs.add(entry.artifact_id)
        return refs

    def _get_foundation_summary(self) -> str:
        """Get a summary of what's in Foundation.lean, for committee prompts.

        This used to be a second, weaker renderer: `- {tag}: {name}` for the
        first ten entries. It never ran -- `FoundationFile.entries` is a list,
        not a dict, and `FoundationEntry` has no `tag`, so both lines raised
        `AttributeError` on any non-empty foundation. Committee mode is
        unreachable today (26Q3-HARN-12), which is the only reason nobody saw
        it.

        Rather than repair the weaker renderer, defer to the one agents get.
        A work committee was being told strictly less than the agent that
        already failed on API shape; two renderers that must stay in sync is
        how that happened.

        Bounded, unlike the agent-facing call. This string is interpolated
        into the chair and planning-panel prompts alongside much else, and the
        old `entries[:10]` cap went away with nothing replacing it. At the
        measured ~118 chars/entry, a multi-thousand-statement foundation would
        push the prompt past the served `max_model_len` -- and the truncation
        would silently remove the section the prompt tells the committee to
        rely on. The count of what was left out is rendered, not hidden.
        """
        if not self.foundation or len(self.foundation) == 0:
            return "Foundation.lean is empty. You must define everything from scratch."

        return self.foundation.get_context_for_agent(
            max_entries=self.COMMITTEE_SUMMARY_MAX_ENTRIES
        )

    def _get_task_content(self, task_tag: str) -> str:
        """Get the full content for a task from the goal."""
        if not self.goal:
            return f"Define {task_tag}"

        for defn in self.goal.definitions:
            if defn.tag == task_tag:
                return defn.content

        # The silent fallback here ("Define <tag>") is how the 2026-08-19
        # smoke turned hallucinated panel tags into contentless tasks. The
        # panel now validates tags against the graph, so reaching this line
        # means a bypass — fail loudly rather than invent a task.
        raise ValueError(
            f"Task tag {task_tag!r} is not in goal '{self.goal.name}'. "
            "Committee assignments must use tags from the goal's task graph."
        )

    async def run(self, n_generations: int) -> list[GenerationResult]:
        """Run the society for multiple generations.

        Args:
            n_generations: Number of generations to run

        Returns:
            List of GenerationResult for each generation
        """
        results = []
        for gen in range(n_generations):
            result = await self.run_generation(gen)
            results.append(result)
        return results

    def save(self, output_dir: Path) -> None:
        """Save society state and results to disk (checkpoint).

        Args:
            output_dir: Directory to save files to
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save artifacts (includes correspondence and total_tokens)
        self.library.save(output_dir / "artifacts.json")

        # Save textbook (accumulated wisdom)
        self.textbook.save(output_dir / "textbook.json")

        # Save conversation logs and reasoning traces
        self.trace_store.save(output_dir)

        # Save foundation (accumulated verified definitions)
        # Only save if we have entries and verifier is available
        if len(self.foundation) > 0:
            self.foundation.save()
            # Verify the foundation compiles (if verifier available)
            if self.verifier and self.foundation.path.exists():
                # TODO: Add compilation check in future iteration
                # For now, we trust that individually verified artifacts compile together
                pass
        # Always, even with no entries: a seed-only foundation is still state
        # a resume has to rebuild.
        self.foundation.save_metadata(output_dir / FOUNDATION_SNAPSHOT)

        # Save the cost ledger — per-statement attribution incl. failed
        # attempts. This is what cvfn_report reads.
        self.ledger.save(output_dir / "attempts.json")

        # Save per-agent stats for accurate resumption
        stats_data = {
            "tokens_by_agent": self.tokens_by_agent,
            "artifacts_by_agent": self.artifacts_by_agent,
            "reviews_by_agent": self.reviews_by_agent,
        }
        atomic_write_text(
            output_dir / "agent_stats.json", json.dumps(stats_data, indent=2)
        )

        # Save results and checkpoint data
        results_data = {
            "n_agents": self.n_agents,
            "generations": [asdict(r) for r in self.results],
            "checkpoint": {
                "current_generation": self.current_generation,
                "total_tokens_used": self.total_tokens_used,
                "max_tokens": self.max_tokens,
            },
        }
        atomic_write_text(
            output_dir / "results.json", json.dumps(results_data, indent=2)
        )

    @classmethod
    def load(
        cls,
        output_dir: Path,
        provider: BaseLLMProvider,
        verifier: LeanVerifier,
        goal: "Goal | None" = None,
    ) -> "Society":
        """Load a society from a checkpoint to resume.

        Args:
            output_dir: Directory with saved state
            provider: LLM provider for agents
            verifier: LEAN verifier for checking proofs
            goal: Optional goal (if None, loaded from checkpoint if available)

        Returns:
            Society restored from checkpoint

        Raises:
            ValueError: If the checkpoint has no foundation snapshot. Such a
                run would resume on an empty foundation while its library
                still lists the verified work that foundation held.
        """
        # Load results and checkpoint
        results_data = json.loads((output_dir / "results.json").read_text())
        checkpoint = results_data.get("checkpoint", {})

        snapshot_path = output_dir / FOUNDATION_SNAPSHOT
        if not snapshot_path.exists():
            raise ValueError(
                f"{output_dir} has no {FOUNDATION_SNAPSHOT}; it was checkpointed "
                "before runs kept their foundation, so a resume would import "
                "none of its verified work. Start a new run instead."
            )

        # Load goal from checkpoint if not provided and file exists
        goal_path = output_dir / "goal.json"
        if goal is None and goal_path.exists():
            from lms.goals import Goal

            goal = Goal.load(goal_path)

        # Create society with same config
        society = cls(
            n_agents=results_data["n_agents"],
            provider=provider,
            verifier=verifier,
            max_tokens=checkpoint.get("max_tokens"),
            goal=goal,
        )

        # Restore state
        society.library = ArtifactLibrary.load(output_dir / "artifacts.json")
        society.results = [
            GenerationResult(**gen_data) for gen_data in results_data["generations"]
        ]
        society.current_generation = checkpoint.get("current_generation", 0)
        society.total_tokens_used = checkpoint.get("total_tokens_used", 0)

        # Load textbook if it exists
        textbook_path = output_dir / "textbook.json"
        if textbook_path.exists():
            society.textbook = Textbook.load(textbook_path)

        # Load traces if they exist
        conversations_path = output_dir / "conversations.json"
        if conversations_path.exists():
            society.trace_store = TraceStore.load(output_dir)

        # Rebuilt from the run directory, but kept at the project path the
        # constructor chose: `import LMS.Foundation` only resolves there.
        society.foundation = FoundationFile.load(
            society.foundation.path, metadata_path=snapshot_path
        )
        # A walltime kill checkpoints mid-generation. The boundary state
        # compiled in the original run; the interrupted generation's entries
        # never went through a build together.
        society._last_good_foundation = society.foundation.snapshot_before(
            society.current_generation
        )
        # What `reset_foundation` would have kept: a resume takes the reset
        # flag from its command line, so the seed state has to exist anyway.
        society._seed_foundation = society.foundation.snapshot_before(0)

        # Load per-agent stats if they exist
        stats_path = output_dir / "agent_stats.json"
        if stats_path.exists():
            stats = json.loads(stats_path.read_text())
            society.tokens_by_agent = stats.get("tokens_by_agent", {})
            society.artifacts_by_agent = stats.get("artifacts_by_agent", {})
            society.reviews_by_agent = stats.get("reviews_by_agent", {})

        # Restore the cost ledger so a resumed run keeps appending to it
        attempts_path = output_dir / "attempts.json"
        if attempts_path.exists():
            society.ledger = CostLedger.load(attempts_path)

        return society

    async def run_from_checkpoint(
        self, target_generation: int
    ) -> list[GenerationResult]:
        """Continue running from current checkpoint to target generation.

        Args:
            target_generation: Generation to run until

        Returns:
            List of new GenerationResults
        """
        new_results = []
        for gen in range(self.current_generation, target_generation):
            try:
                result = await self.run_generation(gen)
                new_results.append(result)
            except BudgetExceeded:
                print(f"Budget exceeded at generation {gen}")
                break
        return new_results
