"""Planning panel for generation-level task allocation.

The planning panel is a small group (1 Chair + 3 voting members) that
decides how to allocate work to Working Groups each generation.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING

from lms.agent import BudgetStop, TokenBudget
from lms.prompts import get_prompt
from lms.providers.base import Message
from lms.traces import open_conversation

if TYPE_CHECKING:
    from lms.accounting import CostLedger
    from lms.dependency import DependencyGraph, DependencyNode
    from lms.textbook import Textbook
    from lms.traces import TraceStore


class Vote(Enum):
    """A vote on a planning proposal."""

    APPROVE = "approve"
    REJECT = "reject"
    ABSTAIN = "abstain"


@dataclass
class WorkingGroupAssignment:
    """An assignment of a task to a working group."""

    group_id: int
    task_tag: str
    task_name: str
    priority: int  # 1 = highest
    guidance: str  # Specific advice from panel, e.g., "Use structure not class"
    backup_task: str | None = None  # If primary is solved quickly

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "group_id": self.group_id,
            "task_tag": self.task_tag,
            "task_name": self.task_name,
            "priority": self.priority,
            "guidance": self.guidance,
            "backup_task": self.backup_task,
        }

    @classmethod
    def from_dict(cls, data: dict) -> WorkingGroupAssignment:
        """Create from dictionary."""
        return cls(
            group_id=data["group_id"],
            task_tag=data["task_tag"],
            task_name=data["task_name"],
            priority=data["priority"],
            guidance=data["guidance"],
            backup_task=data.get("backup_task"),
        )


@dataclass
class PlanningProposal:
    """A proposal from the Chair for how to allocate work."""

    assignments: list[WorkingGroupAssignment]
    rationale: str

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "assignments": [a.to_dict() for a in self.assignments],
            "rationale": self.rationale,
        }


@dataclass
class PanelVote:
    """A vote from a panel member on a proposal."""

    member_id: str
    vote: Vote
    comment: str  # Why they voted this way

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "member_id": self.member_id,
            "vote": self.vote.value,
            "comment": self.comment,
        }


@dataclass
class PlanningSession:
    """State for a planning panel session."""

    generation: int
    chair_id: str
    member_ids: list[str]  # 3 voting members

    # Inputs
    available_tasks: list[DependencyNode] = field(default_factory=list)
    last_gen_failures: list[str] = field(default_factory=list)  # Summary of what failed
    foundation_summary: str = ""  # What's in Foundation.lean

    # Process
    proposals: list[PlanningProposal] = field(default_factory=list)
    votes: list[PanelVote] = field(default_factory=list)
    discussion: list[dict] = field(default_factory=list)  # Chat history

    # Output
    final_assignments: list[WorkingGroupAssignment] = field(default_factory=list)
    approved: bool = False

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "generation": self.generation,
            "chair_id": self.chair_id,
            "member_ids": self.member_ids,
            "available_tasks": [
                {"tag": t.tag, "name": t.name} for t in self.available_tasks
            ],
            "last_gen_failures": self.last_gen_failures,
            "proposals": [p.to_dict() for p in self.proposals],
            "votes": [v.to_dict() for v in self.votes],
            "final_assignments": [a.to_dict() for a in self.final_assignments],
            "approved": self.approved,
        }


class PlanningPanel:
    """Orchestrates the planning panel discussion."""

    def __init__(
        self,
        provider,
        graph: DependencyGraph,
        textbook: Textbook | None = None,
        foundation_summary: str = "",
        n_groups: int = 3,
        ledger: CostLedger | None = None,
        trace_store: TraceStore | None = None,
        goal_context: str = "",
        budget: TokenBudget | None = None,
    ):
        """Initialize the planning panel.

        Args:
            provider: LLM provider for generating responses
            graph: Dependency graph tracking task status
            textbook: Optional textbook for learning from past failures
            foundation_summary: Summary of what's in Foundation.lean
            n_groups: Number of working groups to assign tasks to
            ledger: Cost ledger to record panel spend into (as overhead)
            trace_store: Optional store each panel call is transcribed into
            goal_context: The goal's header (description, import policy,
                required preamble), shown to the chair and the members
            budget: Token cap shared with the rest of the generation. Once it
                is reached the panel stops and assigns nothing
        """
        self.provider = provider
        self.graph = graph
        self.textbook = textbook
        self.foundation_summary = foundation_summary
        self.n_groups = n_groups
        self.ledger = ledger
        self.trace_store = trace_store
        self.goal_context = goal_context
        self.budget = budget
        self.tokens_used = 0  # Session total, for the society's aggregates

    async def run_session(self, generation: int) -> list[WorkingGroupAssignment]:
        """Run a planning panel session and return assignments.

        Args:
            generation: Current generation number

        Returns:
            List of WorkingGroupAssignment for this generation
        """
        # 1. Gather context
        available = self.graph.available_tasks()
        if not available:
            return []  # Nothing to do

        # Get recent failures from textbook
        recent_failures = self._get_recent_failures()

        # 2. Create session
        session = PlanningSession(
            generation=generation,
            chair_id="panel-chair",
            member_ids=["panel-member-1", "panel-member-2", "panel-member-3"],
            available_tasks=available,
            last_gen_failures=recent_failures,
            foundation_summary=self.foundation_summary,
        )

        try:
            # 3. Chair proposes
            proposal = await self._get_chair_proposal(session)
            proposal = await self._enforce_known_tags(session, proposal)
            session.proposals.append(proposal)

            # 4. Members discuss and vote
            for member_id in session.member_ids:
                vote = await self._get_member_vote(session, member_id, proposal)
                session.votes.append(vote)

            # 5. Tally votes
            approvals = sum(1 for v in session.votes if v.vote == Vote.APPROVE)

            if approvals >= 2:  # Majority
                session.final_assignments = proposal.assignments
                session.approved = True
            else:
                # Chair revises based on feedback
                revised = await self._get_revised_proposal(session)
                revised = await self._enforce_known_tags(session, revised)
                session.proposals.append(revised)
                session.final_assignments = revised.assignments
                session.approved = True  # Chair decides on tie
        except BudgetStop:
            # No group could make a call either, so assign nothing rather
            # than mark tasks in progress that no one will work on.
            print("  Planning panel: stopped, token cap reached; no assignments")
            return []

        session.final_assignments = self._top_up(session.final_assignments, session)
        return session.final_assignments

    def _top_up(
        self,
        assignments: list[WorkingGroupAssignment],
        session: PlanningSession,
    ) -> list[WorkingGroupAssignment]:
        """Fill idle groups with available tasks the chair left unassigned.

        committee_yolo_a ran 17 of 100 generations with one working group
        instead of three (~13% of run capacity): whenever the chair proposed
        fewer valid assignments than there are groups — after invalid-tag
        drops or just a short proposal the panel approved — the surplus
        groups sat idle even while available tasks went unworked. Only the
        zero-survivors case fell back to the default allocation.
        """
        if len(assignments) >= self.n_groups:
            return assignments
        assigned_tags = {a.task_tag for a in assignments}
        used_groups = {a.group_id for a in assignments}
        spare = [t for t in session.available_tasks if t.tag not in assigned_tags]
        free_ids = [g for g in range(1, self.n_groups + 1) if g not in used_groups]
        added = [
            WorkingGroupAssignment(
                group_id=group_id,
                task_tag=task.tag,
                task_name=task.name,
                priority=group_id,
                guidance=(
                    f"Focus on {task.name}. Use existing Foundation.lean definitions."
                ),
                backup_task=None,
            )
            for group_id, task in zip(free_ids, spare)
        ]
        if added:
            print(
                f"  Planning panel: topped up {len(added)} idle group(s) "
                f"with unassigned available tasks"
            )
        return assignments + added

    async def _enforce_known_tags(
        self, session: PlanningSession, proposal: PlanningProposal
    ) -> PlanningProposal:
        """Force assignments onto tags that exist in the task graph.

        Observed on the box 2026-08-19 (committee smoke): the chair invented
        tags — LOGIC-001, FOUNDATION_CATEGORY — that exist nowhere in the
        goal, `_get_task_content`'s fallback quietly turned them into
        contentless "Define <tag>" tasks, and the groups free-associated far
        from the goal. An unknown tag is a defect to correct, not a planning
        choice to respect.

        One corrective re-prompt; assignments still invalid after that are
        dropped, and if none survive the allocation falls back to the
        deterministic default so the generation still does real work.
        """
        valid = {t.tag for t in session.available_tasks}
        invalid = sorted(
            {a.task_tag for a in proposal.assignments if a.task_tag not in valid}
        )
        if not invalid:
            return proposal

        correction = (
            f"\n\n## Correction Required\n"
            f"Your previous proposal used task tags that do not exist: {invalid}. "
            f"Assignments MUST use tags from the Available Tasks list verbatim: "
            f"{sorted(valid)}. Re-issue the complete proposal in the same format."
        )
        content = await self._generate(
            session.chair_id,
            get_prompt("planning_chair_system").content,
            self._build_chair_prompt(session) + correction,
            session.generation,
        )
        retried = self._parse_proposal(content, session.available_tasks)
        kept = [a for a in retried.assignments if a.task_tag in valid]
        dropped = sorted(
            {a.task_tag for a in retried.assignments if a.task_tag not in valid}
        )
        if dropped:
            print(f"  Planning panel: dropped unknown tags after retry: {dropped}")
        if not kept:
            print(
                "  Planning panel: chair produced no valid assignments after "
                "retry; falling back to default allocation from the graph"
            )
            kept = create_default_assignments(session.available_tasks, self.n_groups)
        return PlanningProposal(assignments=kept, rationale=retried.rationale)

    def _get_recent_failures(self) -> list[str]:
        """Get summaries of recent failures from textbook."""
        if self.textbook is None:
            return []

        failures = []
        entries = getattr(self.textbook, "entries", [])
        for entry in entries[-20:]:  # Last 20 entries
            title = getattr(entry, "title", "")
            content = getattr(entry, "content", "")
            if "[FAILED]" in title or "verification_error" in str(content).lower():
                failures.append(f"{title}: {str(content)[:200]}...")
        return failures[:5]  # Limit to 5 most recent

    def _extract_content(self, response) -> str:
        """Extract content string from provider response.

        Handles both raw strings and GenerationResponse objects.
        """
        if hasattr(response, "content"):
            return response.content
        return str(response)

    async def _generate(
        self, member_id: str, system_prompt: str, prompt: str, generation: int
    ) -> str:
        """One panel call, with its spend recorded as overhead.

        Planning serves the whole generation, not any single statement, so
        its spend goes to the explicit overhead bucket rather than being
        smeared across whatever tasks happened to be assigned.
        """
        if self.budget is not None and not self.budget.allow():
            raise BudgetStop
        start = time.monotonic()
        # Message objects, not dicts: OpenAIProvider.generate reads `m.role`
        # by attribute, so a dict dies with AttributeError before any request
        # is sent -- a seam the mock-provider tests cannot see.
        response = await self.provider.generate(
            [Message(role="user", content=prompt)],
            system_prompt=system_prompt,
        )
        elapsed = time.monotonic() - start
        usage = getattr(response, "usage", None)
        if self.budget is not None:
            self.budget.charge(usage)
        if usage:
            self.tokens_used += usage.total_tokens
        if self.ledger is not None:
            self.ledger.record_overhead(
                agent_id=member_id,
                generation=generation,
                prompt_tokens=usage.input_tokens if usage else 0,
                completion_tokens=usage.output_tokens if usage else 0,
                wall_clock_s=elapsed,
                outcome="planning",
            )
        content = self._extract_content(response)
        open_conversation(
            self.trace_store, member_id, generation, "planning", system_prompt
        ).add_exchange(prompt, content, usage, getattr(response, "thinking", ""))
        return content

    async def _get_chair_proposal(self, session: PlanningSession) -> PlanningProposal:
        """Get the Chair's initial proposal."""
        prompt = self._build_chair_prompt(session)
        content = await self._generate(
            session.chair_id,
            get_prompt("planning_chair_system").content,
            prompt,
            session.generation,
        )
        return self._parse_proposal(content, session.available_tasks)

    async def _get_member_vote(
        self, session: PlanningSession, member_id: str, proposal: PlanningProposal
    ) -> PanelVote:
        """Get a member's vote on the proposal."""
        prompt = self._build_vote_prompt(session, proposal)
        content = await self._generate(
            member_id,
            get_prompt("planning_member_system").content,
            prompt,
            session.generation,
        )
        return self._parse_vote(content, member_id)

    async def _get_revised_proposal(self, session: PlanningSession) -> PlanningProposal:
        """Get Chair's revised proposal after feedback."""
        prompt = self._build_revision_prompt(session)
        content = await self._generate(
            session.chair_id,
            get_prompt("planning_chair_system").content,
            prompt,
            session.generation,
        )
        return self._parse_proposal(content, session.available_tasks)

    def _build_chair_prompt(self, session: PlanningSession) -> str:
        """Build the prompt for the Chair."""
        available_str = "\n".join(
            [
                f"- {t.tag}: {t.name} (unlocks {len(t.unlocks)} tasks, requires: {t.requires})"
                for t in session.available_tasks[: self.n_groups * 2]  # Show 2x groups
            ]
        )

        failures_str = (
            "\n".join(session.last_gen_failures)
            if session.last_gen_failures
            else "No recent failures."
        )

        return f"""# Planning Panel - Generation {session.generation}

{self._goal_block()}## Available Tasks (sorted by priority)
{available_str}

## Recent Failures to Learn From
{failures_str}

## Foundation Summary
{session.foundation_summary or "Foundation.lean contains verified category theory definitions."}

## Your Task
Propose assignments for {self.n_groups} working groups. Each group should:
1. Work on ONE primary task
2. Have a backup task if primary is completed quickly
3. Receive specific guidance based on past failures

Use the <proposal> format with <assignments> containing <group> elements.
"""

    def _build_vote_prompt(
        self, session: PlanningSession, proposal: PlanningProposal
    ) -> str:
        """Build the prompt for a voting member."""
        assignments_str = self._format_assignments(proposal.assignments)

        return f"""# Planning Panel Vote - Generation {session.generation}

{self._goal_block()}## Chair's Proposal
{proposal.rationale}

## Proposed Assignments
{assignments_str}

## Available Tasks
{", ".join(t.tag for t in session.available_tasks[:10])}

## Your Task
Vote on this proposal. Consider:
1. Are the priorities correct?
2. Is the guidance helpful based on past failures?
3. Are there conflicts or duplications?

Use the <vote> format with <decision> and <comment>.
"""

    def _build_revision_prompt(self, session: PlanningSession) -> str:
        """Build the prompt for Chair to revise after rejection."""
        original = session.proposals[0] if session.proposals else None
        original_str = (
            self._format_assignments(original.assignments)
            if original
            else "No original proposal."
        )

        feedback = "\n".join(
            [f"- {v.member_id}: {v.vote.value} - {v.comment}" for v in session.votes]
        )

        return f"""# Planning Panel - Revision Required

{self._goal_block()}## Original Proposal
{original_str}

## Panel Feedback
{feedback}

## Your Task
Revise your proposal based on the feedback. Address the concerns raised.

Use the <proposal> format with updated <assignments>.
"""

    def _goal_block(self) -> str:
        """The goal's header and a blank line, or nothing without a goal.

        In the panel's user prompts, not its system prompts, so the role
        prompts stay the registry's text.
        """
        return f"{self.goal_context}\n\n" if self.goal_context else ""

    def _format_assignments(self, assignments: list[WorkingGroupAssignment]) -> str:
        """Format assignments for display."""
        if not assignments:
            return "No assignments."

        lines = []
        for a in assignments:
            lines.append(f"**Group {a.group_id}**: {a.task_tag} ({a.task_name})")
            lines.append(f"  Priority: {a.priority}")
            lines.append(f"  Backup: {a.backup_task or 'None'}")
            lines.append(f"  Guidance: {a.guidance}")
            lines.append("")
        return "\n".join(lines)

    def _parse_proposal(
        self, response: str, available_tasks: list[DependencyNode]
    ) -> PlanningProposal:
        """Parse a proposal from LLM response.

        Args:
            response: Raw LLM response text
            available_tasks: List of available tasks for validation

        Returns:
            Parsed PlanningProposal
        """
        assignments = []
        rationale = ""

        # Extract rationale
        rationale_match = re.search(
            r"<rationale>(.*?)</rationale>", response, re.DOTALL
        )
        if rationale_match:
            rationale = rationale_match.group(1).strip()

        # Extract group assignments
        group_pattern = re.compile(
            r'<group\s+id="(\d+)"\s+task="([^"]+)"'
            r'(?:\s+backup="([^"]*)")?'
            r'(?:\s+priority="(\d+)")?'
            r"\s*>(.*?)</group>",
            re.DOTALL,
        )

        # Build lookup for task names
        task_lookup = {t.tag: t.name for t in available_tasks}

        for match in group_pattern.finditer(response):
            group_id = int(match.group(1))
            task_tag = match.group(2).strip()
            backup_task = match.group(3).strip() if match.group(3) else None
            priority = int(match.group(4)) if match.group(4) else group_id
            guidance = match.group(5).strip()

            # Get task name from lookup or use tag
            task_name = task_lookup.get(task_tag, task_tag)

            assignments.append(
                WorkingGroupAssignment(
                    group_id=group_id,
                    task_tag=task_tag,
                    task_name=task_name,
                    priority=priority,
                    guidance=guidance,
                    backup_task=backup_task if backup_task else None,
                )
            )

        # If no structured assignments found, create default from available tasks
        if not assignments and available_tasks:
            for i, task in enumerate(available_tasks[: self.n_groups]):
                assignments.append(
                    WorkingGroupAssignment(
                        group_id=i + 1,
                        task_tag=task.tag,
                        task_name=task.name,
                        priority=i + 1,
                        guidance="Work on this task following Foundation.lean patterns.",
                        backup_task=None,
                    )
                )
            rationale = "Default assignment based on task priority."

        return PlanningProposal(assignments=assignments, rationale=rationale)

    def _parse_vote(self, response: str, member_id: str) -> PanelVote:
        """Parse a vote from LLM response.

        Args:
            response: Raw LLM response text
            member_id: ID of the voting member

        Returns:
            Parsed PanelVote
        """
        # Try to extract structured vote
        decision_match = re.search(
            r"<decision>\s*(APPROVE|REJECT|ABSTAIN)\s*</decision>",
            response,
            re.IGNORECASE,
        )
        comment_match = re.search(r"<comment>(.*?)</comment>", response, re.DOTALL)

        if decision_match:
            decision_str = decision_match.group(1).upper()
            vote = Vote[decision_str]
        else:
            # Fall back to keyword detection
            response_upper = response.upper()
            if "REJECT" in response_upper:
                vote = Vote.REJECT
            elif "ABSTAIN" in response_upper:
                vote = Vote.ABSTAIN
            else:
                vote = Vote.APPROVE

        comment = comment_match.group(1).strip() if comment_match else response[:500]

        return PanelVote(member_id=member_id, vote=vote, comment=comment)


def create_default_assignments(
    available_tasks: list[DependencyNode], n_groups: int = 3
) -> list[WorkingGroupAssignment]:
    """Create default assignments without LLM involvement.

    Useful for testing or when you want deterministic assignment.

    Args:
        available_tasks: List of available tasks sorted by priority
        n_groups: Number of groups to assign to

    Returns:
        List of WorkingGroupAssignment
    """
    assignments = []
    for i, task in enumerate(available_tasks[:n_groups]):
        # Find a backup task if available
        backup = None
        if len(available_tasks) > n_groups + i:
            backup = available_tasks[n_groups + i].tag

        assignments.append(
            WorkingGroupAssignment(
                group_id=i + 1,
                task_tag=task.tag,
                task_name=task.name,
                priority=i + 1,
                guidance=f"Focus on {task.name}. Use existing Foundation.lean definitions.",
                backup_task=backup,
            )
        )

    return assignments
