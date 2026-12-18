"""Working Groups for synchronous agent collaboration.

A Working Group is a small cluster of agents (typically 3-5) focused on a specific
mathematical goal (stacks_tag). Unlike the async correspondence model, agents
in a working group have a shared conversation history and 'blackboard' state.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from lms.accounting import AttemptRecord, statement_key
from lms.agent import BudgetStop, TokenBudget, _block_text, parse_artifact_blocks
from lms.lean.errors import format_lean_error
from lms.prompts import get_prompt
from lms.providers.base import Message
from lms.traces import open_conversation

if TYPE_CHECKING:
    from lms.accounting import CostLedger
    from lms.traces import TraceStore

# A fenced Lean block in a researcher's message, ```lean or ```lean4.
_LEAN_FENCE = re.compile(r"```lean4?[ \t]*\n(.*?)```", re.DOTALL)


class Role(Enum):
    """Role within a working group."""

    CHAIR = "chair"  # Facilitates, doesn't write code
    SCRIBE = "scribe"  # Compiles final artifact
    RESEARCHER = "researcher"  # Proposes code, debates


class GroupStatus(Enum):
    """Current status of the working group."""

    FORMING = "forming"
    DISCUSSING = "discussing"
    DRAFTING = "drafting"
    FINALIZING = "finalizing"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class GroupMessage:
    """A single message in the group chat."""

    sender_id: str
    role: Role
    content: str
    turn: int
    timestamp: float = field(default_factory=time.time)

    def to_provider_message(self) -> dict[str, str]:
        """Convert to LLM provider message format."""
        return {
            "role": "user",
            "content": f"[{self.role.value.upper()}] {self.sender_id}: {self.content}",
        }

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "sender_id": self.sender_id,
            "role": self.role.value,
            "content": self.content,
            "turn": self.turn,
            "timestamp": self.timestamp,
        }

    @classmethod
    def from_dict(cls, data: dict) -> GroupMessage:
        """Create from dictionary."""
        return cls(
            sender_id=data["sender_id"],
            role=Role(data["role"]),
            content=data["content"],
            turn=data["turn"],
            timestamp=data.get("timestamp", time.time()),
        )


@dataclass
class WorkingGroupConfig:
    """Configuration for a working group."""

    group_id: int
    task_tag: str
    task_name: str
    task_content: str  # The full definition from Goal
    guidance: str  # From planning panel
    #: Turns in a session, counting the chair's opening and the scribe's
    #: compilation: the discussion gets `max_turns - 2` rounds at most.
    max_turns: int = 5
    members_per_role: dict[Role, int] = field(
        default_factory=lambda: {Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: 1}
    )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "group_id": self.group_id,
            "task_tag": self.task_tag,
            "task_name": self.task_name,
            "task_content": self.task_content,
            "guidance": self.guidance,
            "max_turns": self.max_turns,
            "members_per_role": {k.value: v for k, v in self.members_per_role.items()},
        }

    @classmethod
    def from_dict(cls, data: dict) -> WorkingGroupConfig:
        """Create from dictionary."""
        members = {Role(k): v for k, v in data.get("members_per_role", {}).items()}
        if not members:
            members = {Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: 1}
        return cls(
            group_id=data["group_id"],
            task_tag=data["task_tag"],
            task_name=data["task_name"],
            task_content=data["task_content"],
            guidance=data["guidance"],
            max_turns=data.get("max_turns", 5),
            members_per_role=members,
        )


@dataclass
class WorkingGroupState:
    """The evolving state of a working group session."""

    config: WorkingGroupConfig
    messages: list[GroupMessage] = field(default_factory=list)
    blackboard: str = ""  # Current shared draft
    current_turn: int = 0
    status: GroupStatus = GroupStatus.FORMING
    final_artifact: dict[str, Any] | None = None

    def add_message(self, sender_id: str, role: Role, content: str) -> None:
        """Add a message to the history."""
        self.messages.append(
            GroupMessage(
                sender_id=sender_id,
                role=role,
                content=content,
                turn=self.current_turn,
            )
        )

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "config": self.config.to_dict(),
            "messages": [m.to_dict() for m in self.messages],
            "blackboard": self.blackboard,
            "current_turn": self.current_turn,
            "status": self.status.value,
            "final_artifact": self.final_artifact,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "WorkingGroupState":
        """Create from dictionary for checkpoint resumption."""
        config = WorkingGroupConfig.from_dict(data["config"])
        return cls(
            config=config,
            messages=[GroupMessage.from_dict(m) for m in data["messages"]],
            blackboard=data["blackboard"],
            current_turn=data["current_turn"],
            status=GroupStatus(data["status"]),
            final_artifact=data.get("final_artifact"),
        )


class WorkingGroup:
    """Orchestrates a working group conversation."""

    def __init__(
        self,
        config: WorkingGroupConfig,
        provider,
        foundation_summary: str = "",
        ledger: CostLedger | None = None,
        generation: int = 0,
        trace_store: TraceStore | None = None,
        goal_context: str = "",
        budget: TokenBudget | None = None,
    ):
        """Initialize a working group.

        Args:
            config: Configuration for this group
            provider: LLM provider for generating responses
            foundation_summary: Summary of what's in Foundation.lean
            ledger: Cost ledger to record the session's spend into
            generation: Generation number stamped on ledger records
            trace_store: Optional store each group call is transcribed into
            goal_context: The goal's header (description, import policy,
                required preamble), shown on every turn
            budget: Token cap shared with the rest of the generation. Once it
                is reached the session ends without an artifact
        """
        self.config = config
        self.provider = provider
        self.foundation_summary = foundation_summary
        self.goal_context = goal_context
        self.budget = budget
        self.ledger = ledger
        self.generation = generation
        self.trace_store = trace_store
        self.tokens_used = 0  # Session total, for the society's aggregates
        self.state = WorkingGroupState(config=config)

        # Create member IDs
        self.members: list[tuple[str, Role]] = []
        for role, count in config.members_per_role.items():
            for i in range(count):
                member_id = f"group-{config.group_id}-{role.value}-{i}"
                self.members.append((member_id, role))

    async def run_session(self) -> dict[str, Any] | None:
        """Run the full working group session.

        Returns:
            Final artifact dict or None if session failed
        """
        self.state.status = GroupStatus.DISCUSSING
        try:
            # Turn 0: Chair opens
            await self._chair_opening()

            # Turns 1 to N-2: discussion rounds. With the opening and the
            # scribe's turn that makes N.
            for turn in range(1, self.config.max_turns - 1):
                self.state.current_turn = turn
                await self._discussion_round()

                # Check if we have consensus
                if self._has_consensus():
                    break

            # Final turn: Scribe compiles
            self.state.status = GroupStatus.FINALIZING
            self.state.current_turn = self.config.max_turns
            await self._scribe_finalize()
        except BudgetStop:
            # The scribe never compiled, so there is no artifact to verify.
            print(
                f"  [group {self.config.group_id}] stopped at turn "
                f"{self.state.current_turn}: token cap reached"
            )
            self.state.status = GroupStatus.FAILED
            return None

        self.state.status = GroupStatus.COMPLETE
        return self.state.final_artifact

    async def _chair_opening(self) -> None:
        """Chair sets the agenda."""
        chair_id = self._get_member_by_role(Role.CHAIR)
        if not chair_id:
            return

        prompt = f"""# Working Group {self.config.group_id} - Opening

{self._goal_block()}## Your Task
{self.config.task_tag}: {self.config.task_name}

{self.config.task_content}

## Guidance from Planning Panel
{self.config.guidance}

## Foundation Summary
{self.foundation_summary or "Foundation.lean contains verified category theory definitions."}

## Your Role
You are the CHAIR. Set the agenda for this discussion:
1. Summarize what we need to accomplish
2. Propose a strategy (e.g., "Let's first agree on the structure signature")
3. Ask specific questions to guide the Researchers

Do NOT write code. Facilitate the discussion."""

        content = await self._generate(
            chair_id, get_prompt("chair_system").content, prompt
        )
        self.state.add_message(chair_id, Role.CHAIR, content)

    async def _discussion_round(self) -> None:
        """One round of discussion among all members."""
        # Each researcher responds
        researchers = [
            (member_id, role)
            for member_id, role in self.members
            if role == Role.RESEARCHER
        ]

        for member_id, role in researchers:
            context = self._build_context()

            prompt = f"""{context}

## Your Turn
You are a RESEARCHER. Based on the discussion so far:
1. Propose code or critique existing proposals
2. Reference Foundation.lean definitions correctly
3. Be specific about types, universes, and structure signatures

If you agree with the current blackboard draft, say "I agree with the current proposal."
If you have changes, provide the updated code in ```lean blocks."""

            content = await self._generate(
                member_id, get_prompt("researcher_system").content, prompt
            )
            self.state.add_message(member_id, Role.RESEARCHER, content)

            # Update blackboard if code was proposed
            if "```lean" in content:
                self._update_blackboard(content)

        # Chair summarizes
        await self._chair_summary()

    async def _chair_summary(self) -> None:
        """Chair summarizes the round and checks for consensus."""
        chair_id = self._get_member_by_role(Role.CHAIR)
        if not chair_id:
            return

        context = self._build_context()

        prompt = f"""{context}

## Your Turn (Chair Summary)
Summarize this round:
1. What was agreed upon?
2. What disagreements remain?
3. Is the group ready to finalize?

If ready, say "CONSENSUS REACHED" and summarize the agreed approach.
If not, pose the next question to resolve."""

        content = await self._generate(
            chair_id, get_prompt("chair_system").content, prompt
        )
        self.state.add_message(chair_id, Role.CHAIR, content)

    async def _scribe_finalize(self) -> None:
        """Scribe compiles the final artifact."""
        scribe_id = self._get_member_by_role(Role.SCRIBE)
        if not scribe_id:
            return

        context = self._build_context()

        prompt = f"""{context}

## Your Turn (Final Compilation)
You are the SCRIBE. Compile the final artifact:
1. Use the agreed-upon code from the blackboard
2. Ensure all imports are correct
3. Format as a proper <artifact> block
4. Include notes summarizing the group's discussion

The artifact MUST be complete and ready for LEAN verification.

Use the <artifact> format with type, name, stacks_tag, description, lean,
references, and notes fields."""

        content = await self._generate(
            scribe_id, get_prompt("scribe_system").content, prompt
        )
        self.state.add_message(scribe_id, Role.SCRIBE, content)

        # Parse the artifact
        self.state.final_artifact = self._parse_artifact(content)

    def _get_member_by_role(self, role: Role) -> str | None:
        """Get the first member with the given role."""
        for member_id, member_role in self.members:
            if member_role == role:
                return member_id
        return None

    async def repair(self, failed_code: str, error: str) -> dict[str, Any] | None:
        """One scribe turn: failed code + verifier error → revised artifact.

        The session's whole context is already in the transcript, and every
        error class observed on the box (committee_real_a: guessed imports,
        mid-file syntax, universe mismatches) is fixable by one model reading
        the error — so this deliberately does NOT re-enter the discussion.
        Mirrors the iterative agent's feedback message, error cap included.
        """
        scribe_id = self._get_member_by_role(Role.SCRIBE)
        if not scribe_id:
            return None

        context = self._build_context()

        prompt = f"""{context}

## Your Turn (Repair)
The artifact you compiled FAILED Lean verification.

### Failed code
```lean
{failed_code}
```

### Verifier error
```
{format_lean_error(error)}
```

Analyze the error and revise the code. Reply with the corrected artifact in
the same <artifact> format with type, name, stacks_tag, description, lean,
references, and notes fields."""

        try:
            content = await self._generate(
                scribe_id,
                get_prompt("scribe_system").content,
                prompt,
                outcome="group_repair",
            )
        except BudgetStop:
            print(f"  [group {self.config.group_id}] repair skipped: token cap reached")
            return None
        self.state.add_message(scribe_id, Role.SCRIBE, content)
        return self._parse_artifact(content, blackboard_fallback=False)

    async def _generate(
        self,
        member_id: str,
        system_prompt: str,
        prompt: str,
        outcome: str = "group_session",
    ) -> str:
        """One group call, with its spend attributed to the group's task.

        A group exists to produce exactly one statement (`config.task_tag`),
        so its whole session — chair turns and scribe compilation included —
        is that statement's cost. Repair turns carry their own outcome so
        cost analysis can separate first-shot spend from feedback spend.
        """
        if self.budget is not None and not self.budget.allow():
            raise BudgetStop
        start = time.monotonic()
        # Message objects, not dicts -- same seam as PlanningPanel._generate:
        # the real provider reads `m.role` by attribute and dies on a dict.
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
            self.ledger.record(
                AttemptRecord(
                    statement_key=statement_key(stacks_tag=self.config.task_tag),
                    agent_id=member_id,
                    generation=self.generation,
                    prompt_tokens=usage.input_tokens if usage else 0,
                    completion_tokens=usage.output_tokens if usage else 0,
                    wall_clock_s=elapsed,
                    outcome=outcome,
                )
            )
        content = self._extract_content(response)
        open_conversation(
            self.trace_store, member_id, self.generation, outcome, system_prompt
        ).add_exchange(prompt, content, usage, getattr(response, "thinking", ""))
        return content

    def _extract_content(self, response) -> str:
        """Extract content string from provider response.

        Handles both raw strings and GenerationResponse objects.
        """
        if hasattr(response, "content"):
            return response.content
        return str(response)

    def _goal_block(self) -> str:
        """The goal's header and a blank line, or nothing without a goal."""
        return f"{self.goal_context}\n\n" if self.goal_context else ""

    def _build_context(self) -> str:
        """Build context from conversation history.

        The goal goes in here, not in a system prompt, so every role sees the
        goal's preamble and import policy on every turn while the role
        prompts stay the registry's text.
        """
        lines = [
            f"# Working Group {self.config.group_id}",
            f"## Task: {self.config.task_tag} - {self.config.task_name}",
            "",
        ]
        if self.goal_context:
            lines += [self.goal_context, ""]
        lines.append("## Conversation History")

        for msg in self.state.messages:
            lines.append(f"### [{msg.role.value.upper()}] Turn {msg.turn}")
            lines.append(msg.content)
            lines.append("")

        if self.state.blackboard:
            lines.append("## Current Blackboard (Draft Code)")
            lines.append("```lean")
            lines.append(self.state.blackboard)
            lines.append("```")

        return "\n".join(lines)

    def _update_blackboard(self, response: str) -> None:
        """Put the last Lean block of a researcher's message on the blackboard.

        The last, not the first: a researcher quoting the current draft to
        critique it writes the quote first and the revision after. `lean4`
        fences count; they were skipped, so a revision in one never reached
        the blackboard.
        """
        blocks = _LEAN_FENCE.findall(response)
        if blocks:
            self.state.blackboard = blocks[-1].strip()

    def _has_consensus(self) -> bool:
        """Check if the group has reached consensus."""
        if not self.state.messages:
            return False
        last_msg = self.state.messages[-1]
        return "CONSENSUS REACHED" in last_msg.content.upper()

    def _parse_artifact(
        self, response: str, blackboard_fallback: bool = True
    ) -> dict[str, Any]:
        """Parse the scribe's `<artifact>` block into a dict of its fields.

        With `blackboard_fallback`, a reply with no `lean` field takes the
        blackboard draft instead, and says so in the log. A repair turn passes
        False: the blackboard predates the verify that failed, so handing it
        back would re-submit stale code, or end the repair loop because the
        "new" code equals the old.
        """
        artifact: dict[str, Any] = {
            "raw": response,
            "blackboard": self.state.blackboard,
            "group_id": self.config.group_id,
            "task_tag": self.config.task_tag,
        }

        blocks = parse_artifact_blocks(response)
        if blocks:
            fields = blocks[0]
            for key in ("type", "name", "stacks_tag", "description", "notes"):
                value = getattr(fields, key)
                if value is not None:
                    artifact[key] = value
            if fields.lean is not None:
                # Unpacked from its block scalar like the other text fields;
                # the society still runs `_clean_lean_code` for fences.
                artifact["lean"] = _block_text(fields.lean)
            if fields.references is not None:
                artifact["references"] = fields.references

        if blackboard_fallback and "lean" not in artifact and self.state.blackboard:
            print(
                f"  [group {self.config.group_id}] scribe reply had no lean "
                "field; using the blackboard draft"
            )
            artifact["lean"] = self.state.blackboard
            artifact["type"] = "definition"
            artifact["name"] = f"working_group_{self.config.group_id}_output"
            artifact["stacks_tag"] = self.config.task_tag

        return artifact

    def get_transcript(self) -> str:
        """Get a human-readable transcript of the session."""
        lines = [
            f"# Working Group {self.config.group_id} Transcript",
            f"## Task: {self.config.task_tag} - {self.config.task_name}",
            f"## Status: {self.state.status.value}",
            "",
        ]

        for msg in self.state.messages:
            lines.append(f"### Turn {msg.turn} - {msg.role.value.upper()}")
            lines.append(f"*{msg.sender_id}*")
            lines.append("")
            lines.append(msg.content)
            lines.append("")
            lines.append("---")
            lines.append("")

        if self.state.blackboard:
            lines.append("## Final Blackboard")
            lines.append("```lean")
            lines.append(self.state.blackboard)
            lines.append("```")

        return "\n".join(lines)


def create_working_group(
    group_id: int,
    task_tag: str,
    task_name: str,
    task_content: str,
    provider,
    guidance: str = "",
    foundation_summary: str = "",
    max_turns: int = 5,
) -> WorkingGroup:
    """Factory function to create a working group.

    Args:
        group_id: Unique group ID
        task_tag: Goal tag (e.g., "CH4-LIMITS")
        task_name: Human-readable task name
        task_content: Full task description
        provider: LLM provider
        guidance: Optional guidance from planning panel
        foundation_summary: Summary of Foundation.lean
        max_turns: Turns in the session, counting the chair's opening and the
            scribe's compilation

    Returns:
        Configured WorkingGroup instance
    """
    config = WorkingGroupConfig(
        group_id=group_id,
        task_tag=task_tag,
        task_name=task_name,
        task_content=task_content,
        guidance=guidance
        or "Follow Foundation.lean patterns for structure definitions.",
        max_turns=max_turns,
    )
    return WorkingGroup(
        config=config,
        provider=provider,
        foundation_summary=foundation_summary,
    )
