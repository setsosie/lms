"""CLI entry point for LMS experiments."""

import argparse
import asyncio
import json
import math
import os
import re
import secrets
import signal
from collections.abc import Coroutine
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any, NoReturn, TypeVar

from lms.agent import Agent
from lms.artifacts import Artifact, ArtifactLibrary
from lms.config import SEED_SPACE, Config, ProviderConfig
from lms.coverage import coverage_marks
from lms.crash_log import CrashRecoveryLog, atomic_write_text
from lms.goals import get_goal, list_goals, Goal
from lms.lean.interface import LeanVerifier
from lms.lean.mock import MockLeanVerifier
from lms.lean.mcp import MCPLeanVerifier
from lms.lean.real import RealLeanVerifier
from lms.metrics import analyze_library, print_analysis
from lms.prompts import (
    active_overrides,
    apply_prompt_overrides,
    get_all_versions,
    load_prompt_overrides,
)
from lms.providers import create_provider
from lms.providers.base import BaseLLMProvider
from lms.society import Society, BudgetExceeded

_MOCK_VERIFIER_BANNER = """
================================================================================
  MOCK VERIFIER — RESULTS ARE NOT PROOFS
  Artifacts are matched against a regex, not checked by Lean. Nothing this run
  produces can count as verified, and its numbers must not be used to forecast
  or calibrate anything. Re-run with --verifier real for Lean-backed results.
================================================================================
"""


def goal_progress_lines(goal: Goal) -> list[str]:
    """The end-of-run listing: the progress figure, then one line a statement.

    A Mathlib tag is marked `[MATHLIB]`, not `[DONE]`: `progress()` leaves it
    out, so a listing that called it done would disagree with the figure. The
    other marks are padded to its width only when the goal has Mathlib tags,
    so other goals list as before.
    """
    width = len("[MATHLIB]") if goal.mathlib_tags else len("[DONE]")
    lines = [f"Progress: {goal.progress():.0%}"]
    for defn in goal.definitions:
        if defn.tag in goal.mathlib_tags:
            status = "[MATHLIB]"
        else:
            status = "[DONE]" if defn.formalized else "[    ]"
        milestone = "MILESTONE: " if "MILESTONE" in defn.name else ""
        name = defn.name.split(":")[-1].strip()[:40]
        lines.append(f"  {status:<{width}} {milestone}{defn.tag}: {name}")
    return lines


def write_status(
    output_dir: Path,
    society: Society,
    current_gen: int,
    target_gen: int,
    goal: Goal | None = None,
    start_time: datetime | None = None,
) -> None:
    """Write status.json for remote monitoring.

    Args:
        output_dir: Experiment directory
        society: Society instance
        current_gen: Current generation number
        target_gen: Target generation to reach
        goal: Optional goal being worked on
        start_time: When the experiment started
    """
    now = datetime.now()
    elapsed = (now - start_time).total_seconds() if start_time else 0
    gens_per_hour = (current_gen / elapsed * 3600) if elapsed > 60 else 0

    status = {
        "updated": now.isoformat(),
        "generation": {
            "current": current_gen,
            "target": target_gen,
            "progress": f"{100 * current_gen / target_gen:.1f}%"
            if target_gen > 0
            else "0%",
        },
        "tokens": {
            "used": society.total_tokens_used,
            "max": society.max_tokens,
        },
        "artifacts": {
            "total": len(society.library),
            "verified": len(society.library.get_verified()),
        },
        "timing": {
            "elapsed_hours": round(elapsed / 3600, 2),
            "gens_per_hour": round(gens_per_hour, 1),
            "eta_hours": round((target_gen - current_gen) / gens_per_hour, 1)
            if gens_per_hour > 0
            else None,
        },
    }

    if goal:
        status["goal"] = {
            "name": goal.name,
            "progress": f"{goal.progress():.0%}",
            "formalized": sum(1 for d in goal.counted_definitions() if d.formalized),
            "total": len(goal.counted_definitions()),
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output_dir / "status.json", json.dumps(status, indent=2))


_T = TypeVar("_T")

#: How long a generation cancelled by a signal gets to unwind before the
#: checkpoint is written regardless. Inside the 20 s a pack gives a run between
#: SIGTERM and SIGKILL (`STOP_GRACE`), with room left to write the checkpoint.
SHUTDOWN_UNWIND_S = 5.0


class ShutdownRequest:
    """A SIGINT or SIGTERM, acted on by the run loop instead of in the signal frame.

    The handler used to write the checkpoint itself. A signal frame can open
    anywhere, including inside `Society.save` writing the periodic checkpoint
    or a generation halfway through updating the library, so the checkpoint
    it wrote could be a mix of two states. Delivered through the event loop,
    the request is only seen between steps of the running code.

    The run loop cannot simply wait for the generation in flight to finish:
    one can run for longer than Slurm waits between SIGTERM and SIGKILL. `run`
    cancels it at the `await` it is parked on, and the caller checkpoints.
    """

    def __init__(self, society: Society, output_dir: Path, goal: Goal | None) -> None:
        self.society = society
        self.output_dir = output_dir
        self.goal = goal
        self.signal_name: str | None = None
        self._event = asyncio.Event()

    @property
    def requested(self) -> bool:
        return self._event.is_set()

    def request(self, signum: int) -> None:
        """Signal callback: note the request; the run loop does the rest."""
        self.signal_name = signal.Signals(signum).name
        print(f"\n[{self.signal_name}] Graceful shutdown requested...")
        self._event.set()

    async def run(self, coro: Coroutine[Any, Any, _T]) -> _T | None:
        """`coro`'s result, or None if a shutdown was requested before it finished.

        The coroutine is cancelled then, and given `SHUTDOWN_UNWIND_S` to
        unwind; the state it leaves is what the checkpoint records, as it was
        when the handler saved mid-generation. Its exceptions propagate as if
        it had been awaited directly.
        """
        if self.requested:
            coro.close()
            return None
        task = asyncio.ensure_future(coro)
        stop = asyncio.ensure_future(self._event.wait())
        try:
            await asyncio.wait({task, stop}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            task.cancel()
            raise
        finally:
            stop.cancel()
        if task.done():
            return task.result()
        task.cancel()
        await asyncio.wait({task}, timeout=SHUTDOWN_UNWIND_S)
        if task.done() and not task.cancelled():
            task.exception()  # retrieved, so asyncio does not log it as lost
        return None

    def checkpoint_and_exit(self, crash_log: CrashRecoveryLog) -> NoReturn:
        """Write the checkpoint the old handler wrote, then exit 0 as it did."""
        print(f"Saving checkpoint to {self.output_dir}...")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.society.save(self.output_dir)
        if self.goal:
            self.goal.save(self.output_dir / "goal.json")
        # `current_generation` is the next to run; the log wants the last done.
        crash_log.log_shutdown(
            f"signal {self.signal_name}", self.society.current_generation - 1
        )
        print("Checkpoint saved. Exiting.")
        raise SystemExit(0)


def setup_signal_handlers(
    society: Society,
    output_dir: Path,
    goal: Goal | None = None,
) -> ShutdownRequest:
    """Route SIGINT/SIGTERM to a `ShutdownRequest` for the run loop.

    Through the running event loop, so the callback runs between steps of the
    code it interrupts rather than inside one. The loop removes the handlers
    when it closes.

    Args:
        society: Society instance to save
        output_dir: Directory to save checkpoint
        goal: Optional goal to save
    """
    shutdown = ShutdownRequest(society, output_dir, goal)
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, shutdown.request, sig)
    return shutdown


def _exit_with_error(*lines: str) -> NoReturn:
    """Print an error as the CLI always has, then exit 1.

    The batch scripts tell a failed run from a finished one by its exit
    status; printing and returning made every refusal exit 0.
    """
    for line in lines:
        print(line)
    raise SystemExit(1)


def _sampling_seed(given: int | None) -> int:
    """The seed this run samples from: the one given, else a fresh draw."""
    return given if given is not None else secrets.randbelow(SEED_SPACE)


def _for_run(
    config: ProviderConfig, seed: int, thinking_budget: int | None
) -> ProviderConfig:
    """A provider config carrying this run's seed and thinking budget."""
    return replace(config, seed=seed, thinking_budget=thinking_budget)


def _request_settings(provider: BaseLLMProvider) -> dict[str, Any]:
    """What bounds each request, as metadata.json keys. `max_tokens` there is
    the run's budget, so the per-request cap goes under its own name.

    `settings_not_sent` names the run settings this provider's API cannot
    carry (a seed to Claude, a thinking budget to Gemini): the record holds
    them, the requests did not.
    """
    config = provider.config
    return {
        "request_max_tokens": config.max_tokens,
        "request_timeout_s": config.request_timeout_s,
        "max_retries": config.max_retries,
        "settings_not_sent": provider.settings_not_sent(),
    }


def print_coverage_summary(verified: list[Artifact]) -> None:
    """Print how each verified artifact was read against its statement.

    One line per artifact that was read, with a mark per part of the
    statement, then the number of verified artifacts that were not read.
    """
    if not verified:
        return
    read = [a for a in verified if a.coverage is not None]
    print("\nCoverage (verified artifacts, read against their statements)")
    for artifact in read:
        name = re.sub(r"-[0-9a-f]{8}$", "", artifact.id)
        marks = coverage_marks(artifact.coverage or {})
        print(f"  {artifact.stacks_tag} {name}: {marks}")
    print(f"  not read: {len(verified) - len(read)}")


def print_partial_summary(goal: Goal | None, library: ArtifactLibrary) -> None:
    """Print the statements covered in part, and how many closed without a read.

    A partial statement shows the artifact to extend with what it covers and
    what is missing. A statement closed by an artifact nobody read against it
    counts as closed without a coverage read.
    """
    if goal is None:
        return
    lines = []
    unread = 0
    for defn in goal.definitions:
        backing = [
            library.artifacts[a] for a in defn.artifact_ids if a in library.artifacts
        ]
        if defn.partial and backing:
            artifact = backing[-1]
            name = re.sub(r"-[0-9a-f]{8}$", "", artifact.id)
            covered = [label for label, ok in (artifact.coverage or {}).items() if ok]
            lines.append(
                f"  {defn.tag} {name}: covers {', '.join(covered)}; "
                f"missing {', '.join(defn.missing)}"
            )
        elif defn.formalized and backing:
            unread += all(a.coverage is None for a in backing)
    if not lines and not unread:
        return
    print("\nStatements covered in part")
    for line in lines:
        print(line)
    print(f"  closed without a coverage read: {unread}")


async def run_experiment(
    n_agents: int,
    n_generations: int,
    provider_name: str,
    output_dir: Path,
    config: Config,
    max_tokens: int | None = None,
    use_real_verifier: bool = False,
    mixed_providers: bool = False,
    goal: Goal | None = None,
    verifier_type: str = "mock",
    iterative_mode: bool = False,
    max_attempts: int = 5,
    checkpoint_interval: int = 10,
    use_working_groups: bool = False,
    n_working_groups: int = 3,
    max_repair_attempts: int = 2,
    reset_each_generation: bool = False,
    sampling_seed: int | None = None,
    thinking_budget: int | None = None,
) -> None:
    """Run an LMS experiment.

    Args:
        n_agents: Number of agents
        n_generations: Number of generations
        provider_name: LLM provider name (ignored if mixed_providers=True)
        output_dir: Directory to save results
        config: Configuration object
        max_tokens: Maximum tokens to use (None = unlimited)
        use_real_verifier: Use real LEAN 4 verifier instead of mock (deprecated, use verifier_type)
        mixed_providers: Use all available providers (one agent per provider)
        goal: Optional goal to work towards
        verifier_type: Verifier to use: "mock", "real", or "mcp"
        iterative_mode: If True, each agent gets multiple verification attempts
        max_attempts: Max attempts per agent in iterative mode
        checkpoint_interval: Save checkpoint every N generations
        use_working_groups: If True, run committee mode (planning panel →
            working groups → review committee → verify). Requires a goal.
        n_working_groups: Number of parallel working groups in committee mode
        max_repair_attempts: Scribe repair turns after a failed verify in
            committee mode (0 = one-shot)
        sampling_seed: Seed every request is derived from. None draws one;
            either way it is recorded in metadata.json
        thinking_budget: Most thinking tokens any one reply may spend, sent
            with every request. None leaves a local model's thinking
            unbounded and keeps Claude from thinking. Recorded in
            metadata.json with the per-request limits
        reset_each_generation: Put the foundation back to its seed before
            every generation after the first (ADR 0003's R9 arm)
    """
    print("\nStarting LMS Experiment")
    print(f"  Agents: {n_agents}")
    print(f"  Generations: {n_generations}")

    # Choose verifier
    # Path to the Lean project for auto-rebuild on new imports
    lean_project_dir = Path(__file__).parent.parent / "lean"

    verifier: LeanVerifier
    if use_real_verifier or verifier_type == "real":
        verifier = RealLeanVerifier(
            project_dir=lean_project_dir,
            timeout=RealLeanVerifier.RUN_TIMEOUT_S,
        )
        verifier_name = "LEAN 4 (direct)"
    elif verifier_type == "mcp":
        verifier = MCPLeanVerifier()
        verifier_name = "LEAN 4 (MCP)"
    else:
        verifier = MockLeanVerifier()
        verifier_name = "Mock"
        print(_MOCK_VERIFIER_BANNER)

    # Show goal if present
    if goal:
        print(f"  Goal: {goal.name}")
        print(f"  Definitions: {len(goal.definitions)} items")

    seed = _sampling_seed(sampling_seed)
    print(f"  Sampling seed: {seed}")
    print(
        f"  Thinking budget: {'none set' if thinking_budget is None else thinking_budget}"
    )

    # Create providers
    if mixed_providers:
        available = config.available_providers()
        if len(available) < n_agents:
            raise ValueError(
                f"Mixed mode requires {n_agents} providers but only {len(available)} configured: {available}"
            )
        # Use first n_agents providers
        provider_names = available[:n_agents]
        providers = [
            create_provider(
                name,
                _for_run(config.get_provider_config(name), seed, thinking_budget),
            )
            for name in provider_names
        ]

        # Create society with multiple providers
        society = Society(
            n_agents=n_agents,
            providers=providers,
            verifier=verifier,
            max_tokens=max_tokens,
            goal=goal,
        )
        provider_name = "mixed"  # For metadata
    else:
        # Single provider mode
        provider_config = _for_run(
            config.get_provider_config(provider_name), seed, thinking_budget
        )
        provider = create_provider(provider_name, provider_config)

        # Create society
        society = Society(
            n_agents=n_agents,
            provider=provider,
            verifier=verifier,
            max_tokens=max_tokens,
            goal=goal,
        )

    # Enable iterative mode if requested
    if iterative_mode:
        society.iterative_mode = True
        society.max_attempts = max_attempts

    # Enable committee mode if requested. The fail-fast lives in main(), but
    # callers of run_experiment get the same loud error from run_generation
    # if they ask for committees without a goal.
    if use_working_groups:
        society.use_working_groups = True
        society.n_working_groups = n_working_groups
        society.max_repair_attempts = max_repair_attempts
    society.reset_foundation_each_generation = reset_each_generation

    # Clear the shared foundation before generation 1 proposes anything.
    # It lives inside the Lean project (imports must resolve through Lake), so
    # it persists between runs unless something clears it. Left alone, this
    # run's agents build on the previous run's leftovers -- or, on a fresh
    # clone, on the December mock-verified corpus checked into the repo.
    # A seed that does not compile is an environment fault: every generation
    # would import a stale or missing module, so stop before spending tokens.
    if not await society.reset_foundation():
        _exit_with_error(
            "Error: the seed foundation did not compile; not starting the run."
        )

    # Setup signal handlers for graceful shutdown
    shutdown = setup_signal_handlers(society, output_dir, goal)

    # Print society members (agents)
    print("  Society Members:")
    for i, agent in enumerate(society.agents):
        print(f"    - {agent.id}: {society.providers[i].config.model}")

    print(f"  Output: {output_dir}")
    if max_tokens:
        print(f"  Budget: {max_tokens:,} tokens")
    print(f"  Verifier: {verifier_name}")
    if use_working_groups:
        print(f"  Mode: COMMITTEE ({n_working_groups} groups)")
    elif iterative_mode:
        print(f"  Mode: ITERATIVE ({max_attempts} attempts/agent)")
    if reset_each_generation:
        print("  Foundation: reset to seed every generation")
    print()

    # Written now as well as at the end: a job killed at its walltime never
    # reaches the end, and `--resume` reads this file before anything else.
    metadata: dict[str, Any] = {
        "timestamp": datetime.now().isoformat(),
        "n_agents": n_agents,
        "n_generations": n_generations,
        "generations_completed": 0,
        "provider": provider_name,
        "prompt_versions": get_all_versions(),
        # None unless --prompt-file / LMS_PROMPT_FILE was applied; then the
        # source path and the exact override versions that ran.
        "prompt_overrides": active_overrides(),
        # ADR 0003's R9 arm: the foundation went back to its seed every
        # generation. Recorded either way, so an arm is never inferred.
        "reset_each_generation": reset_each_generation,
        "total_tokens_used": 0,
        "max_tokens": max_tokens,
        # Every request's seed derives from this one: with it, runs against
        # freshly started servers no longer repeat one another.
        "sampling_seed": seed,
        # How much each reply could think. None is unbounded, which is not
        # the same arm as any number, so it is recorded either way.
        "thinking_budget": thinking_budget,
        # Which machinery produced this run's results. Without it, a mock run
        # is indistinguishable from a real one after the fact.
        "verifier": society.verifier_metadata(),
    }
    # Add provider details. The per-request limits belong to each provider,
    # so a mixed society records them per provider.
    if mixed_providers:
        metadata["providers"] = [
            {"name": p.name, "model": p.config.model, **_request_settings(p)}
            for p in society.providers
        ]
    else:
        metadata["model"] = society.provider.config.model
        metadata.update(_request_settings(society.provider))
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_text(output_dir / "metadata.json", json.dumps(metadata, indent=2))

    # Initialize crash recovery log
    crash_log = CrashRecoveryLog(output_dir)
    start_time = datetime.now()

    # Run experiment
    print(f"Running generations (checkpoint every {checkpoint_interval})...")
    if use_working_groups:
        mode = "committee"
    elif iterative_mode:
        mode = "iterative"
    else:
        mode = "standard"
    crash: Exception | None = None
    try:
        for gen in range(n_generations):
            crash_log.log_generation_start(gen, mode)
            print(f"  Generation {gen + 1}/{n_generations}...", end=" ", flush=True)
            result = await shutdown.run(society.run_generation(gen))
            if result is None:
                break
            crash_log.log_generation_end(
                gen,
                artifacts_created=result.artifacts_created,
                artifacts_verified=result.artifacts_verified,
                tokens_used=result.tokens_used,
            )
            # Basic stats
            score = (
                math.sqrt(result.artifacts_created * result.artifacts_verified)
                if result.artifacts_verified > 0
                else 0
            )
            output = (
                f"Created: {result.artifacts_created}, "
                f"Verified: {result.artifacts_verified}, "
                f"Score: {score:.1f}"
            )
            # Add review stats if peer review was used
            if result.reviews_total > 0:
                output += f", Reviews: {result.reviews_approved}A/{result.reviews_modified}M/{result.reviews_rejected}R"
            output += f", Tokens: {result.tokens_used:,}"
            print(output)

            # Update status file for remote monitoring
            write_status(output_dir, society, gen + 1, n_generations, goal, start_time)

            # Periodic checkpoint
            if (gen + 1) % checkpoint_interval == 0:
                output_dir.mkdir(parents=True, exist_ok=True)
                society.save(output_dir)
                # A committee resume cannot allocate without its goal.
                if goal:
                    goal.save(output_dir / "goal.json")
                metadata["generations_completed"] = society.current_generation
                metadata["total_tokens_used"] = society.total_tokens_used
                atomic_write_text(
                    output_dir / "metadata.json", json.dumps(metadata, indent=2)
                )
                crash_log.log_checkpoint(gen)
                print(f"    [Checkpoint saved at gen {gen + 1}]")
    except BudgetExceeded as e:
        crash_log.log_error("budget_exceeded", str(e), society.current_generation)
        print(f"\n  Budget exceeded: {e}")
        print("  Saving checkpoint for later resumption...")
    except Exception as e:
        crash_log.log_error("exception", str(e), society.current_generation)
        print(f"\n  Error: {e}")
        print("  Saving checkpoint before exit...")
        output_dir.mkdir(parents=True, exist_ok=True)
        society.save(output_dir)
        # Raised again once the run is written up, so the exit status says
        # the run crashed: the batch scripts read nothing else.
        crash = e

    if shutdown.requested and crash is None:
        shutdown.checkpoint_and_exit(crash_log)

    # Analyze results
    analysis = analyze_library(society.library, society.results)
    print_analysis(analysis)
    print_coverage_summary(society.library.get_verified())
    print_partial_summary(society.goal, society.library)

    # Print cumulative score
    total_created = len(society.library)
    total_verified = len(society.library.get_verified())
    cumulative_score = (
        math.sqrt(total_created * total_verified) if total_verified > 0 else 0
    )
    print(f"\nCollective Score: {cumulative_score:.1f}")
    print(f"  (sqrt({total_created} created × {total_verified} verified))")

    # Print goal progress if applicable
    if goal:
        print(f"\n{'=' * 50}")
        print("Goal Progress")
        print(f"{'=' * 50}")
        print("\n".join(goal_progress_lines(goal)))
        print(f"{'=' * 50}")

    # Print token summary
    print(f"\nToken Usage: {society.total_tokens_used:,} total")
    if max_tokens:
        print(
            f"  Budget: {max_tokens:,} ({100 * society.total_tokens_used / max_tokens:.1f}% used)"
        )
    # Per-agent breakdown
    if society.artifacts_by_agent:
        print("  Per-agent breakdown:")
        for agent_id in sorted(society.artifacts_by_agent.keys()):
            stats = society.artifacts_by_agent[agent_id]
            tokens = society.tokens_by_agent.get(agent_id, 0)
            ver_rate = (
                100 * stats["verified"] / stats["created"]
                if stats["created"] > 0
                else 0
            )
            reviews = society.reviews_by_agent.get(agent_id, {})
            print(f"    {agent_id}:")
            line = f"      Created: {stats['created']:>2}  Verified: {stats['verified']:>2} ({ver_rate:>4.0f}%)  Referenced: {stats['referenced']:>2}"
            if reviews:
                line += f"  Reviews: {reviews.get('given', 0)} given"
            line += f"  Tokens: {tokens:,}"
            print(line)

    # Save results (checkpoint)
    output_dir.mkdir(parents=True, exist_ok=True)
    society.save(output_dir)

    # Save experiment metadata
    metadata["timestamp"] = datetime.now().isoformat()
    metadata["generations_completed"] = society.current_generation
    metadata["total_tokens_used"] = society.total_tokens_used
    metadata["analysis"] = {
        "total_artifacts": analysis.total_artifacts,
        "verified_artifacts": analysis.verified_artifacts,
        "artifacts_by_status": society.library.count_by_status(),
        "reuse_rate": analysis.reuse_rate,
        "fresh_creation_rate": analysis.fresh_creation_rate,
        "verification_rate": analysis.verification_rate,
        "growth_rate": analysis.growth_rate,
        "potential_ratchet_failure": analysis.potential_ratchet_failure,
    }

    # Add per-agent breakdowns
    if society.tokens_by_agent:
        metadata["tokens_by_agent"] = society.tokens_by_agent
    if society.artifacts_by_agent:
        metadata["artifacts_by_agent"] = society.artifacts_by_agent
    if society.reviews_by_agent:
        metadata["reviews_by_agent"] = society.reviews_by_agent

    # Add goal info if present
    if goal:
        metadata["goal"] = {
            "name": goal.name,
            "source": goal.source,
            "progress": goal.progress(),
            "definitions": [
                {
                    "tag": d.tag,
                    "name": d.name,
                    "formalized": d.formalized,
                    "artifact_ids": d.artifact_ids,
                }
                for d in goal.definitions
            ],
        }
        # Save goal state separately for potential resumption
        goal.save(output_dir / "goal.json")

    atomic_write_text(output_dir / "metadata.json", json.dumps(metadata, indent=2))

    print(f"\nResults saved to: {output_dir}")
    if society.current_generation < n_generations:
        print(f"  To resume: uv run python -m lms.run --resume {output_dir}")
    if crash is not None:
        raise crash


async def resume_experiment(
    checkpoint_dir: Path,
    target_generations: int,
    config: Config,
    max_tokens: int | None = None,
    use_real_verifier: bool = False,
    verifier_type: str = "mock",
    iterative_mode: bool = False,
    max_attempts: int = 5,
    checkpoint_interval: int = 10,
    use_working_groups: bool = False,
    n_working_groups: int = 3,
    max_repair_attempts: int = 2,
    reset_each_generation: bool = False,
    sampling_seed: int | None = None,
    thinking_budget: int | None = None,
) -> None:
    """Resume an experiment from a checkpoint.

    Args:
        checkpoint_dir: Directory with saved checkpoint
        target_generations: Total generations to reach
        config: Configuration object
        max_tokens: New max tokens (None = use from checkpoint)
        use_real_verifier: Use real LEAN 4 verifier (deprecated, use verifier_type)
        verifier_type: Verifier to use: "mock", "real", or "mcp"
        iterative_mode: If True, each agent gets multiple verification attempts
        max_attempts: Max attempts per agent in iterative mode
        checkpoint_interval: Save checkpoint every N generations
        use_working_groups: If True, run committee mode; the checkpoint must
            carry a goal for the planning panel to allocate from
        n_working_groups: Number of parallel working groups in committee mode
        max_repair_attempts: Scribe repair turns after a failed verify in
            committee mode (0 = one-shot)
        reset_each_generation: As for `run_experiment`. Taken from this
            command line; the checkpoint does not keep it
        sampling_seed: As for `run_experiment`. A resume samples afresh
            unless given one, and records it as `sampling_seed_resume`
        thinking_budget: As for `run_experiment`. Taken from this command
            line, like the per-request limits, and recorded under `_resume`
            keys
    """
    # Load metadata to get provider info
    metadata = json.loads((checkpoint_dir / "metadata.json").read_text())
    provider_name = metadata["provider"]
    n_agents = metadata["n_agents"]

    print("\nResuming LMS Experiment from checkpoint")
    print(f"  Checkpoint: {checkpoint_dir}")
    print(f"  Completed generations: {metadata['generations_completed']}")
    print(f"  Target generations: {target_generations}")
    print(f"  Tokens used so far: {metadata['total_tokens_used']:,}")
    if iterative_mode:
        print(f"  Mode: ITERATIVE ({max_attempts} attempts/agent)")
    print()

    seed = _sampling_seed(sampling_seed)
    print(f"  Sampling seed: {seed}")
    print(
        f"  Thinking budget: {'none set' if thinking_budget is None else thinking_budget}"
    )

    # Handle mixed provider mode
    if provider_name == "mixed":
        available = config.available_providers()
        if len(available) < n_agents:
            raise ValueError(
                f"Mixed mode requires {n_agents} providers but only {len(available)} configured"
            )
        providers = [
            create_provider(
                name,
                _for_run(config.get_provider_config(name), seed, thinking_budget),
            )
            for name in available[:n_agents]
        ]
        provider = providers[0]  # For Society.load compatibility
    else:
        provider_config = _for_run(
            config.get_provider_config(provider_name), seed, thinking_budget
        )
        provider = create_provider(provider_name, provider_config)
        providers = None

    # Choose verifier
    lean_project_dir = Path(__file__).parent.parent / "lean"

    verifier: LeanVerifier
    if use_real_verifier or verifier_type == "real":
        verifier = RealLeanVerifier(
            project_dir=lean_project_dir,
            timeout=RealLeanVerifier.RUN_TIMEOUT_S,
        )
    elif verifier_type == "mcp":
        verifier = MCPLeanVerifier()
    else:
        verifier = MockLeanVerifier()

    # Load society from checkpoint
    try:
        society = Society.load(checkpoint_dir, provider, verifier)
    except ValueError as e:
        _exit_with_error(f"Error: {e}")

    # If mixed mode, update the providers list
    if providers:
        society.providers = providers
        society.agents = [
            Agent(
                id=f"agent-{i}-{providers[i].name}",
                provider=providers[i],
                generation=society.current_generation,
            )
            for i in range(n_agents)
        ]

    # Update max_tokens if specified
    if max_tokens:
        society.max_tokens = max_tokens

    # Enable iterative mode if requested
    if iterative_mode:
        society.iterative_mode = True
        society.max_attempts = max_attempts

    # Enable committee mode if requested
    if use_working_groups:
        if society.goal is None:
            _exit_with_error(
                "Error: --groups requires a goal, and this checkpoint has none. "
                "Committee mode allocates tasks from the goal's dependency graph."
            )
        society.use_working_groups = True
        society.n_working_groups = n_working_groups
        society.max_repair_attempts = max_repair_attempts
    society.reset_foundation_each_generation = reset_each_generation
    # Under its own key, like `prompt_overrides_resume`: the original run's
    # value stays as it was, and a mismatch between the two is visible.
    metadata["reset_each_generation_resume"] = reset_each_generation
    metadata["sampling_seed_resume"] = seed
    metadata["thinking_budget_resume"] = thinking_budget
    if providers:
        metadata["providers_resume"] = [
            {"name": p.name, "model": p.config.model, **_request_settings(p)}
            for p in providers
        ]
    else:
        for key, value in _request_settings(provider).items():
            metadata[f"{key}_resume"] = value
    if reset_each_generation:
        print("  Foundation: reset to seed every generation")

    # The resume counterpart of run_experiment's reset: the project's
    # Foundation.lean is whatever the last job left behind, not this run's.
    if not await society.restore_foundation():
        _exit_with_error(
            "Error: the checkpoint's foundation did not compile; not resuming."
        )

    # Setup signal handlers for graceful shutdown
    shutdown = setup_signal_handlers(society, checkpoint_dir, society.goal)

    # Initialize crash recovery log (appends to existing log)
    crash_log = CrashRecoveryLog(checkpoint_dir)
    if use_working_groups:
        mode = "committee"
    elif iterative_mode:
        mode = "iterative"
    else:
        mode = "standard"
    start_time = datetime.now()

    # Continue running with periodic checkpoints
    print(
        f"Continuing from generation {society.current_generation} (checkpoint every {checkpoint_interval})..."
    )
    try:
        for gen in range(society.current_generation, target_generations):
            crash_log.log_generation_start(gen, mode)
            result = await shutdown.run(society.run_generation(gen))
            if result is None:
                break
            crash_log.log_generation_end(
                gen,
                artifacts_created=result.artifacts_created,
                artifacts_verified=result.artifacts_verified,
                tokens_used=result.tokens_used,
            )
            print(
                f"  Generation {result.generation + 1}: "
                f"Created: {result.artifacts_created}, "
                f"Verified: {result.artifacts_verified}, "
                f"Tokens: {result.tokens_used:,}"
            )

            # Update status file for remote monitoring
            write_status(
                checkpoint_dir,
                society,
                gen + 1,
                target_generations,
                society.goal,
                start_time,
            )

            # Periodic checkpoint
            if (gen + 1) % checkpoint_interval == 0:
                society.save(checkpoint_dir)
                if society.goal:
                    society.goal.save(checkpoint_dir / "goal.json")
                metadata["generations_completed"] = society.current_generation
                metadata["total_tokens_used"] = society.total_tokens_used
                atomic_write_text(
                    checkpoint_dir / "metadata.json", json.dumps(metadata, indent=2)
                )
                crash_log.log_checkpoint(gen)
                print(f"    [Checkpoint saved at gen {gen + 1}]")
    except BudgetExceeded as e:
        crash_log.log_error("budget_exceeded", str(e), society.current_generation)
        print(f"\n  Budget exceeded: {e}")

    if shutdown.requested:
        shutdown.checkpoint_and_exit(crash_log)

    # Analyze and save
    analysis = analyze_library(society.library, society.results)
    print_analysis(analysis)
    print_coverage_summary(society.library.get_verified())
    print_partial_summary(society.goal, society.library)

    print(f"\nToken Usage: {society.total_tokens_used:,} total")

    # Save updated checkpoint
    society.save(checkpoint_dir)

    # Save updated goal progress
    if society.goal:
        society.goal.save(checkpoint_dir / "goal.json")

    # Update metadata
    metadata["timestamp"] = datetime.now().isoformat()
    metadata["generations_completed"] = society.current_generation
    metadata["total_tokens_used"] = society.total_tokens_used
    # A resume can run under different prompts than the original process;
    # record that under its own key so the original provenance stays intact.
    if active_overrides() is not None:
        metadata["prompt_overrides_resume"] = active_overrides()
    metadata["analysis"] = {
        "total_artifacts": analysis.total_artifacts,
        "verified_artifacts": analysis.verified_artifacts,
        "reuse_rate": analysis.reuse_rate,
        "fresh_creation_rate": analysis.fresh_creation_rate,
        "verification_rate": analysis.verification_rate,
        "growth_rate": analysis.growth_rate,
        "potential_ratchet_failure": analysis.potential_ratchet_failure,
    }
    atomic_write_text(checkpoint_dir / "metadata.json", json.dumps(metadata, indent=2))

    print(f"\nCheckpoint updated: {checkpoint_dir}")


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser (module-level so tests can exercise it)."""
    parser = argparse.ArgumentParser(
        description="LMS: LLM Mathematical Society Experiments",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--agents",
        "-a",
        type=int,
        default=3,
        help="Number of agents in the society",
    )

    parser.add_argument(
        "--generations",
        "-g",
        type=int,
        default=6,
        help="Number of generations to run",
    )

    parser.add_argument(
        "--provider",
        "-p",
        type=str,
        default=None,
        help="LLM provider (anthropic, openai, google)",
    )

    parser.add_argument(
        "--output",
        "-o",
        type=str,
        default=None,
        help="Output directory (default: experiments/run_<timestamp>)",
    )

    parser.add_argument(
        "--env",
        type=str,
        default=None,
        help="Path to .env file",
    )

    parser.add_argument(
        "--max-tokens",
        "-t",
        type=int,
        default=None,
        help="Maximum tokens to use (budget limit)",
    )

    parser.add_argument(
        "--resume",
        "-r",
        type=str,
        default=None,
        help="Resume from checkpoint directory",
    )

    parser.add_argument(
        "--real-verifier",
        action="store_true",
        help="Use real LEAN 4 verifier instead of mock",
    )

    parser.add_argument(
        "--mixed",
        "-m",
        action="store_true",
        help="Use all available providers (one agent per provider, heterogeneous society)",
    )

    parser.add_argument(
        "--goal",
        type=str,
        default=None,
        help=f"Goal to work towards. Available: {', '.join(list_goals())}",
    )

    parser.add_argument(
        "--verifier",
        type=str,
        choices=["mock", "real", "mcp"],
        default="mock",
        help="Verifier type: mock (heuristic), real (direct lean), mcp (lean-lsp)",
    )

    parser.add_argument(
        "--list-goals",
        action="store_true",
        help="List available goals and exit",
    )

    parser.add_argument(
        "--iterative",
        "-i",
        action="store_true",
        help="Enable iterative mode: each agent gets 5 verification attempts per generation",
    )

    parser.add_argument(
        "--max-attempts",
        type=int,
        default=5,
        help="Max verification attempts per agent in iterative mode",
    )

    parser.add_argument(
        "--checkpoint-interval",
        type=int,
        default=10,
        help="Save checkpoint every N generations (default: 10)",
    )

    parser.add_argument(
        "--groups",
        action="store_true",
        help="Committee mode: a planning panel allocates goal tasks to working "
        "groups, and a review committee screens their output before "
        "verification. Requires --goal",
    )

    parser.add_argument(
        "--n-groups",
        type=int,
        default=3,
        help="Number of parallel working groups in committee mode",
    )

    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=2,
        help="Committee mode: scribe repair turns after a failed verify, with "
        "the Lean error fed back (0 = one-shot, default: 2)",
    )

    parser.add_argument(
        "--reset-each-generation",
        action="store_true",
        help="Put Foundation.lean back to its seed at the start of every "
        "generation after the first, keeping the textbook, task statuses and "
        "artifact library: the reset arm (R9) of ADR 0003. Not kept in "
        "checkpoints; pass it again with --resume",
    )

    parser.add_argument(
        "--seed",
        type=_seed_arg,
        default=None,
        help="Sampling seed every request is derived from, 0 to 2^31-1. Falls "
        "back to $LMS_SEED; with neither, the run draws one. Recorded in "
        "metadata.json",
    )

    parser.add_argument(
        "--thinking-budget",
        type=_thinking_budget_arg,
        default=None,
        metavar="N",
        help="Most thinking tokens a reply may spend before the model must "
        "answer, sent as vLLM's thinking_token_budget (the server needs "
        "--reasoning-parser) and as Claude's extended-thinking budget (1024 or "
        "more, below --max-tokens). 0 or more. Falls back to "
        "$LMS_THINKING_BUDGET; with neither, a local model's thinking is "
        "unbounded and Claude does not think. Not kept in checkpoints; pass it "
        "again with --resume. Recorded in metadata.json",
    )

    parser.add_argument(
        "--prompt-file",
        type=str,
        default=None,
        help="JSON file of prompt-name -> content overrides applied over the "
        "built-in prompts for this run (26Q4-EVO-01). Applied versions are "
        "recorded in metadata.json. Falls back to $LMS_PROMPT_FILE",
    )

    return parser


def _seed_arg(raw: str) -> int:
    """argparse type for a sampling seed: a whole number in [0, 2^31)."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {raw!r}") from None
    if not 0 <= value < SEED_SPACE:
        raise argparse.ArgumentTypeError(f"must be 0 to {SEED_SPACE - 1}, got {value}")
    return value


def _thinking_budget_arg(raw: str) -> int:
    """argparse type for a thinking budget: a whole number, 0 or more."""
    try:
        value = int(raw)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a whole number: {raw!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {value}")
    return value


def main() -> None:
    """Main CLI entry point."""
    parser = build_parser()
    args = parser.parse_args()
    if args.seed is None and (os.getenv("LMS_SEED") or "").strip():
        try:
            args.seed = _seed_arg(os.environ["LMS_SEED"].strip())
        except argparse.ArgumentTypeError as e:
            parser.error(f"LMS_SEED: {e}")
    budget = (os.getenv("LMS_THINKING_BUDGET") or "").strip()
    if args.thinking_budget is None and budget:
        try:
            args.thinking_budget = _thinking_budget_arg(budget)
        except argparse.ArgumentTypeError as e:
            parser.error(f"LMS_THINKING_BUDGET: {e}")

    # Committee mode has hard requirements; fail before any tokens are spent.
    if args.groups and not args.goal and not args.resume:
        _exit_with_error(
            "Error: --groups requires --goal. Committee mode allocates tasks "
            "from the goal's dependency graph."
        )
    if args.groups and args.iterative:
        _exit_with_error(
            "Error: --groups and --iterative are mutually exclusive for now. "
            "Reconciling committee mode with the iterative retry loop is "
            "tracked separately (26Q3-HARN-12 decision gate)."
        )

    # Handle --list-goals
    if args.list_goals:
        print("Available goals:")
        for goal_name in list_goals():
            goal_obj = get_goal(goal_name)
            print(f"  {goal_name}: {goal_obj.name}")
            print(f"    {len(goal_obj.definitions)} definitions/milestones")
        return

    # Load config
    config = Config.from_env(Path(args.env) if args.env else None)

    # Prompt overrides apply to new runs and resumes alike: the process is
    # what carries prompts, so whichever path runs next uses them.
    prompt_file = args.prompt_file or os.getenv("LMS_PROMPT_FILE") or None
    if prompt_file:
        override_path = Path(prompt_file)
        if not override_path.exists():
            _exit_with_error(f"Error: Prompt-override file not found: {override_path}")
        try:
            overrides = load_prompt_overrides(override_path)
            apply_prompt_overrides(overrides, source=str(override_path))
        except ValueError as e:
            _exit_with_error(f"Error: {e}")
        print(f"Prompt overrides applied from {override_path}: {sorted(overrides)}")

    # Resume from checkpoint?
    if args.resume:
        checkpoint_dir = Path(args.resume)
        if not checkpoint_dir.exists():
            _exit_with_error(f"Error: Checkpoint directory not found: {checkpoint_dir}")

        asyncio.run(
            resume_experiment(
                checkpoint_dir=checkpoint_dir,
                target_generations=args.generations,
                config=config,
                max_tokens=args.max_tokens,
                use_real_verifier=args.real_verifier,
                verifier_type=args.verifier,
                iterative_mode=args.iterative,
                max_attempts=args.max_attempts,
                checkpoint_interval=args.checkpoint_interval,
                use_working_groups=args.groups,
                n_working_groups=args.n_groups,
                max_repair_attempts=args.repair_attempts,
                reset_each_generation=args.reset_each_generation,
                sampling_seed=args.seed,
                thinking_budget=args.thinking_budget,
            )
        )
        return

    # New experiment
    available = config.available_providers()

    if not available:
        _exit_with_error(
            "Error: No API keys configured. Add keys to .env file.",
            "  ANTHROPIC_API_KEY, OPENAI_API_KEY, or GOOGLE_API_KEY",
        )

    # Handle mixed mode
    if args.mixed:
        if len(available) < args.agents:
            _exit_with_error(
                f"Error: Mixed mode requires {args.agents} providers but only {len(available)} configured.",
                f"Available providers: {', '.join(available)}",
            )
        provider = "mixed"
    else:
        # Determine provider
        provider = args.provider or config.default_provider
        if provider not in available:
            _exit_with_error(
                f"Error: Provider '{provider}' not configured.",
                f"Available providers: {', '.join(available)}",
            )

    # Determine output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = Path("experiments") / f"run_{timestamp}"

    # Load goal if specified
    goal = None
    if args.goal:
        try:
            goal = get_goal(args.goal)
            print(f"Loaded goal: {goal.name}")
        except ValueError as e:
            _exit_with_error(f"Error: {e}")

    # Run experiment
    asyncio.run(
        run_experiment(
            n_agents=args.agents,
            n_generations=args.generations,
            provider_name=provider,
            output_dir=output_dir,
            config=config,
            max_tokens=args.max_tokens,
            use_real_verifier=args.real_verifier,
            mixed_providers=args.mixed,
            goal=goal,
            verifier_type=args.verifier,
            iterative_mode=args.iterative,
            max_attempts=args.max_attempts,
            checkpoint_interval=args.checkpoint_interval,
            use_working_groups=args.groups,
            n_working_groups=args.n_groups,
            max_repair_attempts=args.repair_attempts,
            reset_each_generation=args.reset_each_generation,
            sampling_seed=args.seed,
            thinking_budget=args.thinking_budget,
        )
    )


if __name__ == "__main__":
    main()
