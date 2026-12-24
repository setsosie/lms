"""LMS Agent - wraps an LLM provider to propose mathematical artifacts."""

from __future__ import annotations

import re
import textwrap
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from lms.accounting import AttemptRecord, CostLedger, statement_key
from lms.artifacts import Artifact, ArtifactType, ArtifactLibrary, PendingReview
from lms.coverage import parse_coverage_reply
from lms.foundation import FoundationFile
from lms.lean.errors import format_lean_error
from lms.lean.interface import VerificationResult, VerificationStatus
from lms.prompts import get_prompt
from lms.providers.base import BaseLLMProvider, Message, TokenUsage
from lms.textbook import Textbook
from lms.traces import TraceStore, open_conversation

if TYPE_CHECKING:
    from lms.goals import Goal


@dataclass
class AttemptResult:
    """Result of a single verification attempt.

    Attributes:
        attempt_num: Which attempt (1-indexed)
        artifact: The artifact that was proposed
        status: Outcome of this attempt, carrying verifier provenance
        error: Error message if verification failed
        tokens_used: Tokens used for this attempt
    """

    attempt_num: int
    artifact: Artifact
    status: VerificationStatus
    error: str | None = None
    tokens_used: int = 0

    @property
    def verified(self) -> bool:
        """Whether Lean itself accepted this attempt."""
        return self.status is VerificationStatus.VERIFIED_LEAN


@dataclass
class IterativeResponse:
    """Response from an agent's iterative propose() call.

    Attributes:
        attempts: List of all attempts made
        final_artifact: The final artifact (verified or best effort)
        success: Whether any attempt succeeded
        writeup: Agent's summary of what they learned
        writeup_title: Optional title for the writeup (for textbook search)
        total_tokens: Total tokens used across all attempts
    """

    attempts: list[AttemptResult]
    final_artifact: Artifact | None
    success: bool
    writeup: str
    writeup_title: str = ""  # Agent-provided title for textbook
    total_tokens: int = 0


@dataclass
class ReviewResult:
    """Result of a peer review.

    Attributes:
        decision: APPROVE, REJECT, or MODIFY
        reasoning: Why the reviewer made this decision
        modified_code: If MODIFY, the fixed code
        tokens_used: Token usage for this review
    """

    decision: str  # "APPROVE", "REJECT", "MODIFY"
    reasoning: str
    modified_code: str | None = None
    tokens_used: TokenUsage | None = None


@dataclass
class AgentResponse:
    """Response from an agent's propose() call.

    Attributes:
        raw_text: The raw text response from the LLM
        proposed_artifacts: Artifacts parsed from the response
        referenced_artifacts: IDs of existing artifacts that were referenced
        tokens_used: Token usage for this response
    """

    raw_text: str
    proposed_artifacts: list[Artifact] = field(default_factory=list)
    referenced_artifacts: list[str] = field(default_factory=list)
    tokens_used: TokenUsage | None = None


class BudgetStop(Exception):
    """A call was not issued because the run's token cap was reached."""


@dataclass
class TokenBudget:
    """The run's token cap, checked before every LLM call in a generation.

    The cap used to be checked only when a generation started, so a single
    committee generation (~30 calls) could run far past it, by an amount that
    depended on the mode. Arms compared at a matched budget (ADR 0003) would
    then not have had matched budgets. One budget is shared by every call in
    a generation, so parallel groups and agents see each other's spend as it
    lands. Calls already in flight when the cap is reached still finish.

    Attributes:
        limit: The run's cap, or None for no cap.
        used: Tokens spent so far, the run's total when the generation began
            plus every call charged since.
        refused: Calls not issued because the cap had been reached.
    """

    limit: int | None
    used: int = 0
    refused: int = 0

    def allow(self) -> bool:
        """Whether a new call may start; a refusal is counted."""
        if self.limit is not None and self.used >= self.limit:
            self.refused += 1
            return False
        return True

    def charge(self, usage: TokenUsage | None) -> None:
        if usage is not None:
            self.used += usage.total_tokens


# A YAML block-scalar header occupying its whole first line: `|`, `>`, with an
# optional chomping indicator and indent indicator (`|-`, `|2`, `|2-`).
_BLOCK_SCALAR_HEADER = re.compile(r"\A[ \t]*[|>][+-]?[0-9]?[+-]?[ \t]*\n")

# A complete markdown fence, optionally language-tagged (```lean, ```lean4).
# Non-greedy so the body stops at the first closing fence, and unanchored so
# that prose on either side of the block is discarded with it.
_FENCED_BLOCK = re.compile(r"```[^\n`]*\n(?P<body>.*?)\n?[ \t]*```", re.DOTALL)

# An opening fence whose closing partner never arrived - a truncated generation.
_OPEN_FENCE = re.compile(r"\A[ \t]*```[^\n`]*[ \t]*\n")

# An import of a Foundation *submodule*. The foundation is a single file, so
# every such module name maps to an .olean that cannot exist.
_FOUNDATION_SUBMODULE_IMPORT = re.compile(
    r"^([ \t]*)import[ \t]+LMS\.Foundation\.\S+[ \t]*$", re.MULTILINE
)


def _rewrite_foundation_imports(text: str) -> str:
    """Rewrite imports of Foundation submodules to the umbrella module.

    committee_yolo_a: an agent wrote `import LMS.Foundation.Category` and Lean
    died at line 1 with "object file ... does not exist" — before the code's
    content was ever judged. The umbrella import is always what was meant.
    Only import lines are touched; `LMS.Foundation.Category` as a qualified
    identifier in the body is legitimate and stays.
    """
    if "LMS.Foundation." not in text:
        return text
    rewritten = _FOUNDATION_SUBMODULE_IMPORT.sub(r"\1import LMS.Foundation", text)
    if rewritten == text:
        return text
    # The rewrite can produce the same import twice; Lean tolerates that, but
    # a deduped header is what a scribe would have written.
    seen: set[str] = set()
    lines: list[str] = []
    for line in rewritten.splitlines():
        stripped = line.strip()
        if stripped.startswith("import "):
            if stripped in seen:
                continue
            seen.add(stripped)
        lines.append(line)
    return "\n".join(lines)


def _clean_lean_code(raw: str | None) -> str | None:
    """Recover the Lean source an agent meant to send from how it packaged it.

    Models wrap `lean:` payloads in two things that are not Lean: a YAML
    block-scalar header (`lean: |`) and markdown fences (```lean). Both reach
    the compiler as source and fail on line 1, which is indistinguishable in
    the result from a genuine proof failure -- so every verification number
    taken over unstripped payloads measures the parser, not the mathematics.

    Args:
        raw: The `lean` field exactly as `parse_artifact_blocks` captured it.

    Returns:
        Lean source with packaging removed and block indentation flattened, or
        None if the payload was nothing but packaging.
    """
    if raw is None:
        return None

    text = raw.replace("\r\n", "\n")

    # The header has to go before dedent, not after: it sits at column 0 while
    # the body it introduces is indented beneath it, so leaving it in place
    # makes the common prefix empty and dedent a no-op.
    text = _BLOCK_SCALAR_HEADER.sub("", text, count=1)
    text = textwrap.dedent(text).strip()

    fenced = _FENCED_BLOCK.search(text)
    if fenced:
        text = fenced.group("body")
    elif text.startswith("```"):
        text = _OPEN_FENCE.sub("", text, count=1)

    # Fenced bodies carry their own indentation when the fence was itself
    # nested inside a block scalar, so dedent again after unwrapping.
    text = textwrap.dedent(text).strip()
    if not text:
        return None
    return _rewrite_foundation_imports(text)


_ARTIFACT_BLOCK = re.compile(r"<artifact>(?P<body>.*?)</artifact>", re.DOTALL)

# Only these names start a field. A Lean line that merely looks like one --
# `example: True := trivial` at column 0, a structure field `name : String`,
# an assignment `name := ...` -- is code, so it never ends the `lean:` field
# it sits in.
_FIELD_HEADER = re.compile(
    r"^(?P<indent>[ \t]*)"
    r"(?P<field>type|name|stacks_tag|description|lean|notes|references)"
    r"(?P<gap>[ \t]*):(?!=)(?P<rest>.*)$"
)

# The fields templates put after `lean:`. Agents often indent them to the
# code's depth rather than the header's; written `notes:` exactly (no space
# before the colon) at or above the code's own indentation, they end the code,
# since no Lean line starts that way.
_AFTER_LEAN = frozenset({"notes", "references"})

# Words agents write in place of an empty bracketless `references:` list.
_NO_REFERENCES = frozenset({"none", "null", "n/a", "na", "-"})


@dataclass
class ArtifactFields:
    """The fields of one `<artifact>` block, as the agent wrote them.

    `lean` is the raw field, block-scalar header and all, so callers can keep
    it for the record and clean it with `_clean_lean_code`. The rest are
    already reduced to their values. A field the block did not have is None.
    """

    type: str | None = None
    name: str | None = None
    stacks_tag: str | None = None
    description: str | None = None
    lean: str | None = None
    notes: str | None = None
    references: list[str] | None = None


def _block_text(raw: str) -> str:
    """A free-text field without its YAML packaging (`|`, indentation)."""
    text = _BLOCK_SCALAR_HEADER.sub("", raw.replace("\r\n", "\n"), count=1)
    return textwrap.dedent(text).strip()


def _first_token(raw: str) -> str | None:
    """The first word of a one-word field; prose or a comment after it is
    the agent annotating, not part of the value. A list (`003Y, 02XH`) gives
    its first item, without the separator."""
    parts = raw.split()
    if not parts:
        return None
    first = parts[0].split(",")[0].rstrip(";")
    return first or None


def _parse_references(raw: str) -> list[str]:
    """Ids from `[a, b]`, ignoring anything after the list; a list may span
    lines. Without brackets, the comma-separated words before any comment."""
    bracketed = re.search(r"\[(?P<ids>[^\]]*)\]", raw)
    if bracketed:
        items = bracketed.group("ids").split(",")
    else:
        first_line = raw.split("\n", 1)[0].split("--", 1)[0]
        items = [
            i for i in first_line.split(",") if i.strip().lower() not in _NO_REFERENCES
        ]
    return [r for r in (i.strip().strip("'\"`") for i in items) if r]


def _split_fields(body: str) -> dict[str, str]:
    """Raw text of each field in one block's body, in any order.

    A field runs from its header to the next field header at the same or a
    shallower indentation, or to the end of the block. Deeper lines belong to
    the field however they look, which is what lets `lean: |` hold code that
    contains `name :` or `type :`. Code an agent left unindented under
    `lean:` is kept too, because only a known field name ends it.
    """
    fields: dict[str, list[str]] = {}
    current: list[str] | None = None
    current_field = ""
    current_indent = 0
    # Indentation of the first non-blank line of the current `lean:` field.
    code_indent: int | None = None
    for line in body.replace("\r\n", "\n").split("\n"):
        header = _FIELD_HEADER.match(line)
        ends_code = (
            header is not None
            and current_field == "lean"
            and code_indent is not None
            and header["field"] in _AFTER_LEAN
            and not header["gap"]
            and len(header["indent"]) <= code_indent
        )
        if header and (
            current is None or len(header["indent"]) <= current_indent or ends_code
        ):
            current_field = header["field"]
            code_indent = None
            current_indent = len(header["indent"])
            rest = header["rest"].strip()
            current = [rest] if rest else []
            # A repeated field keeps its first value; the repeat still ends
            # the field before it, and its own lines go nowhere.
            fields.setdefault(header["field"], current)
        elif current is not None:
            if code_indent is None and current_field == "lean" and line.strip():
                if not _BLOCK_SCALAR_HEADER.match(line + "\n"):
                    code_indent = len(line) - len(line.lstrip())
            current.append(line)
    return {
        name: "\n".join(lines).rstrip().lstrip("\n") for name, lines in fields.items()
    }


def parse_artifact_blocks(text: str) -> list[ArtifactFields]:
    """Every `<artifact>` block in `text`, parsed into its fields.

    The one parser for agent proposals and working-group scribes. The two
    used to parse with different regexes, and each lost artifacts the other
    kept: the agent pattern needed every field in a fixed order and nothing
    after `references: [...]`, so echoing its own prompt's template comment
    produced no artifact; the group pattern ended `lean:` at any column-0
    `word:` line and missed code that started on the `lean:` line.
    """
    parsed = []
    for block in _ARTIFACT_BLOCK.finditer(text):
        raw = _split_fields(block["body"])
        kind = re.match(r"\w+", raw.get("type", "").strip())
        parsed.append(
            ArtifactFields(
                type=kind.group(0).lower() if kind else None,
                name=_first_token(raw["name"]) if "name" in raw else None,
                stacks_tag=(
                    _first_token(raw["stacks_tag"]) if "stacks_tag" in raw else None
                ),
                description=(
                    _block_text(raw["description"]) if "description" in raw else None
                ),
                lean=raw.get("lean"),
                notes=_block_text(raw["notes"]) if "notes" in raw else None,
                references=(
                    _parse_references(raw["references"])
                    if "references" in raw
                    else None
                ),
            )
        )
    return parsed


class Agent:
    """An agent in the LLM Mathematical Society.

    Agents propose mathematical artifacts by querying an LLM provider
    and parsing the response for structured artifact definitions.
    Like 18th century mathematicians, they leave notes about their reasoning.
    """

    def __init__(
        self,
        id: str,
        provider: BaseLLMProvider,
        generation: int = 0,
    ) -> None:
        """Initialize an agent.

        Args:
            id: Unique identifier for this agent
            provider: LLM provider to use for generating responses
            generation: Current generation number
        """
        self.id = id
        self.provider = provider
        self.generation = generation

    async def propose(
        self,
        library: ArtifactLibrary,
        goal: "Goal | None" = None,
        textbook: Textbook | None = None,
        foundation: FoundationFile | None = None,
        trace_store: TraceStore | None = None,
    ) -> AgentResponse:
        """Propose new artifacts given the current library and optional goal.

        Args:
            library: Current artifact library
            goal: Optional goal to work towards (uses goal-directed prompts)
            textbook: Optional collective wisdom to search
            foundation: Optional foundation file with verified definitions to import
            trace_store: Optional store the exchange is transcribed into

        Returns:
            AgentResponse with proposed artifacts, references, and token usage
        """
        # Build context from library
        context = self._build_library_context(library)

        # Add foundation context (verified definitions available for import)
        if foundation:
            foundation_context = foundation.get_context_for_agent()
            context = foundation_context + "\n\n" + context

        # Add textbook wisdom if available
        if textbook and len(textbook) > 0:
            # Get relevant wisdom based on goal tags
            tags = [d.tag for d in goal.definitions] if goal else None
            wisdom = textbook.get_for_context(tags=tags, max_tokens=400)
            if wisdom:
                context = wisdom + "\n\n" + context

        # Get appropriate prompts based on whether we have a goal
        if goal is not None:
            system_prompt = get_prompt("agent_system_goal")
            user_prompt = get_prompt("agent_user_goal")
            user_content = user_prompt.content.format(
                goal_context=goal.to_prompt_context(),
                library_context=context,
            )
        else:
            system_prompt = get_prompt("agent_system")
            user_prompt = get_prompt("agent_user")
            user_content = user_prompt.content.format(library_context=context)

        # Query LLM
        messages = [
            Message(
                role="user",
                content=user_content,
            )
        ]

        response = await self.provider.generate(
            messages,
            system_prompt=system_prompt.content,
        )
        open_conversation(
            trace_store, self.id, self.generation, "propose", system_prompt.content
        ).add_exchange(
            user_content, response.content, response.usage, response.thinking
        )

        # Parse artifacts from response
        proposed, referenced = self._parse_artifacts(response.content, response.usage)

        return AgentResponse(
            raw_text=response.content,
            proposed_artifacts=proposed,
            referenced_artifacts=referenced,
            tokens_used=response.usage,
        )

    async def propose_iterative(
        self,
        library: ArtifactLibrary,
        verify_fn: "Callable[[str], Awaitable[VerificationResult]]",
        goal: "Goal | None" = None,
        textbook: Textbook | None = None,
        max_attempts: int = 5,
        foundation: FoundationFile | None = None,
        ledger: CostLedger | None = None,
        trace_store: TraceStore | None = None,
        budget: TokenBudget | None = None,
    ) -> IterativeResponse:
        """Propose artifacts with multiple verification attempts.

        The agent gets up to max_attempts tries to produce verified LEAN code.
        After each failed attempt, they see the error and can revise.

        Args:
            library: Current artifact library
            verify_fn: Async function taking LEAN code and returning a
                `VerificationResult`. It returns the whole result rather than a
                `(success, error)` pair so that verifier provenance survives
                the hop into the agent loop
            goal: Optional goal to work towards
            textbook: Optional collective wisdom
            max_attempts: Maximum verification attempts (default 5)
            foundation: Optional foundation file with verified definitions to import
            ledger: Optional cost ledger. When given, every generation call —
                including ones that parse to zero artifacts — is recorded and
                attributed to the statement it was spent on (or to overhead)
            trace_store: Optional store the whole session is transcribed into,
                as one log holding every turn
            budget: Optional token cap shared with the rest of the
                generation. Once it is reached no further call is made: the
                session ends with the latest attempt as its artifact and no
                writeup

        Returns:
            IterativeResponse with all attempts and final writeup
        """
        attempts: list[AttemptResult] = []
        total_tokens = 0
        conversation: list[Message] = []

        # Build initial context
        context = self._build_library_context(library)

        # Add foundation context (verified definitions available for import)
        if foundation:
            foundation_context = foundation.get_context_for_agent()
            context = foundation_context + "\n\n" + context

        if textbook and len(textbook) > 0:
            tags = [d.tag for d in goal.definitions] if goal else None
            wisdom = textbook.get_for_context(tags=tags, max_tokens=400)
            if wisdom:
                context = wisdom + "\n\n" + context

        # Get prompts
        if goal is not None:
            system_prompt = get_prompt("agent_system_goal")
            user_prompt = get_prompt("agent_user_goal")
            initial_content = user_prompt.content.format(
                goal_context=goal.to_prompt_context(),
                library_context=context,
            )
        else:
            system_prompt = get_prompt("agent_system")
            user_prompt = get_prompt("agent_user")
            initial_content = user_prompt.content.format(library_context=context)

        # Add iteration instructions
        initial_content += f"""

═══════════════════════════════════════════════════════════════════════════════
                         ITERATIVE MODE ({max_attempts} attempts)
═══════════════════════════════════════════════════════════════════════════════
You have {max_attempts} attempts to produce VERIFIED LEAN code.
After each attempt, you'll see the verification result.
If it fails, ANALYZE the error and TRY AGAIN with fixes.

On your FINAL attempt (or success), include a writeup for the collective textbook:
<writeup>
<title>A descriptive title that would help future agents find this knowledge
(What would you have wanted to know at the start?)</title>

Full explanation: What you tried, what worked, what didn't, and specific advice.
Include error messages and how you fixed them. Be detailed - this helps future agents!
</writeup>
"""

        conversation.append(Message(role="user", content=initial_content))
        # Stored before the first call, so a provider error mid-session keeps
        # the turns the ledger has already been charged for.
        log = open_conversation(
            trace_store, self.id, self.generation, "iterative", system_prompt.content
        )

        stopped_by_budget = False
        for attempt_num in range(1, max_attempts + 1):
            if budget is not None and not budget.allow():
                stopped_by_budget = True
                break
            # Query LLM
            call_start = time.monotonic()
            response = await self.provider.generate(
                conversation,
                system_prompt=system_prompt.content,
            )
            if budget is not None:
                budget.charge(response.usage)
            log.add_exchange(
                conversation[-1].content,
                response.content,
                response.usage,
                response.thinking,
            )

            tokens_used = response.usage.total_tokens if response.usage else 0
            total_tokens += tokens_used

            # Add assistant response to conversation
            conversation.append(Message(role="assistant", content=response.content))

            # Parse artifact from response
            proposed, _ = self._parse_artifacts(response.content, response.usage)

            if not proposed or not proposed[0].lean_code:
                # No valid artifact: the spend is real even though nothing
                # identifiable was produced — it goes to the overhead bucket.
                self._record_attempt(
                    ledger,
                    key=None,
                    usage=response.usage,
                    wall_clock_s=time.monotonic() - call_start,
                    outcome="no_artifact",
                )
                # Ask to try again
                if attempt_num < max_attempts:
                    conversation.append(
                        Message(
                            role="user",
                            content=f"Attempt {attempt_num}/{max_attempts}: No valid LEAN code found. "
                            f"Please propose an artifact with lean: code block.",
                        )
                    )
                continue

            artifact = proposed[0]
            artifact.generation = self.generation
            artifact.created_by = self.id
            log.artifacts_produced.append(artifact.id)

            # Non-None by the `not proposed[0].lean_code` guard above.
            lean_code = artifact.lean_code
            assert lean_code is not None

            # Verify the code
            result = await verify_fn(lean_code)
            success, error = result.success, result.error
            artifact.status = result.status
            if error:
                artifact.verification_error = error

            attempt_key = statement_key(
                artifact.stacks_tag, lean_code, artifact.natural_language
            )
            self._record_attempt(
                ledger,
                key=attempt_key,
                usage=response.usage,
                wall_clock_s=time.monotonic() - call_start,
                outcome=result.status.value,
                gate_failed=None if success else "lean_verify",
            )

            attempts.append(
                AttemptResult(
                    attempt_num=attempt_num,
                    artifact=artifact,
                    status=result.status,
                    error=error,
                    tokens_used=tokens_used,
                )
            )

            if success:
                if budget is not None and not budget.allow():
                    log.success = True
                    return IterativeResponse(
                        attempts=attempts,
                        final_artifact=artifact,
                        success=True,
                        writeup="",
                        total_tokens=total_tokens,
                    )
                # Success! Ask for writeup
                conversation.append(
                    Message(
                        role="user",
                        content=f"✓ Attempt {attempt_num}/{max_attempts}: VERIFIED! "
                        f"Please provide a <writeup> with a <title> summarizing what you learned.",
                    )
                )
                writeup_start = time.monotonic()
                writeup_response = await self.provider.generate(
                    conversation,
                    system_prompt=system_prompt.content,
                )
                if budget is not None:
                    budget.charge(writeup_response.usage)
                log.add_exchange(
                    conversation[-1].content,
                    writeup_response.content,
                    writeup_response.usage,
                    writeup_response.thinking,
                )
                total_tokens += (
                    writeup_response.usage.total_tokens if writeup_response.usage else 0
                )
                self._record_attempt(
                    ledger,
                    key=attempt_key,
                    usage=writeup_response.usage,
                    wall_clock_s=time.monotonic() - writeup_start,
                    outcome="writeup",
                )
                writeup, writeup_title = self._extract_writeup(writeup_response.content)
                log.success = True

                return IterativeResponse(
                    attempts=attempts,
                    final_artifact=artifact,
                    success=True,
                    writeup=writeup,
                    writeup_title=writeup_title,
                    total_tokens=total_tokens,
                )

            # Failed - add error feedback for next attempt
            log.errors_encountered.append(error or "Unknown error")
            if attempt_num < max_attempts:
                conversation.append(
                    Message(
                        role="user",
                        content=f"✗ Attempt {attempt_num}/{max_attempts}: Verification FAILED.\n\n"
                        f"Error:\n```\n{format_lean_error(error) if error else 'Unknown error'}\n```\n\n"
                        f"Analyze the error and try again. You have {max_attempts - attempt_num} attempts left.",
                    )
                )
            elif budget is not None and not budget.allow():
                # Out of budget on the last attempt: keep it, skip the writeup.
                return IterativeResponse(
                    attempts=attempts,
                    final_artifact=artifact,
                    success=False,
                    writeup="",
                    total_tokens=total_tokens,
                )
            else:
                # Final attempt failed - ask for writeup anyway
                conversation.append(
                    Message(
                        role="user",
                        content=f"✗ Attempt {attempt_num}/{max_attempts}: Verification FAILED.\n\n"
                        f"Error:\n```\n{format_lean_error(error) if error else 'Unknown error'}\n```\n\n"
                        f"No more attempts. Please provide a <writeup> with <title> - "
                        f"what you learned and advice for the next generation.",
                    )
                )
                writeup_start = time.monotonic()
                writeup_response = await self.provider.generate(
                    conversation,
                    system_prompt=system_prompt.content,
                )
                if budget is not None:
                    budget.charge(writeup_response.usage)
                log.add_exchange(
                    conversation[-1].content,
                    writeup_response.content,
                    writeup_response.usage,
                    writeup_response.thinking,
                )
                total_tokens += (
                    writeup_response.usage.total_tokens if writeup_response.usage else 0
                )
                self._record_attempt(
                    ledger,
                    key=attempt_key,
                    usage=writeup_response.usage,
                    wall_clock_s=time.monotonic() - writeup_start,
                    outcome="writeup",
                )
                writeup, writeup_title = self._extract_writeup(writeup_response.content)

                # Return best attempt (last one)
                return IterativeResponse(
                    attempts=attempts,
                    final_artifact=artifact,
                    success=False,
                    writeup=writeup,
                    writeup_title=writeup_title,
                    total_tokens=total_tokens,
                )

        if stopped_by_budget and attempts:
            # Stopped by the cap partway: the latest attempt is the session's
            # artifact, as it is when the attempts run out.
            return IterativeResponse(
                attempts=attempts,
                final_artifact=attempts[-1].artifact,
                success=False,
                writeup="",
                total_tokens=total_tokens,
            )

        # No valid attempts at all
        return IterativeResponse(
            attempts=attempts,
            final_artifact=None,
            success=False,
            writeup="No valid LEAN code was produced in any attempt.",
            total_tokens=total_tokens,
        )

    def _record_attempt(
        self,
        ledger: CostLedger | None,
        key: str | None,
        usage: "TokenUsage | None",
        wall_clock_s: float,
        outcome: str,
        gate_failed: str | None = None,
    ) -> None:
        """Append one call to the cost ledger (no-op without a ledger).

        A `key` of None routes the spend to the overhead bucket.
        """
        if ledger is None:
            return
        if key is None:
            ledger.record_overhead(
                agent_id=self.id,
                generation=self.generation,
                prompt_tokens=usage.input_tokens if usage else 0,
                completion_tokens=usage.output_tokens if usage else 0,
                wall_clock_s=wall_clock_s,
                outcome=outcome,
            )
            return
        ledger.record(
            AttemptRecord(
                statement_key=key,
                agent_id=self.id,
                generation=self.generation,
                prompt_tokens=usage.input_tokens if usage else 0,
                completion_tokens=usage.output_tokens if usage else 0,
                wall_clock_s=wall_clock_s,
                outcome=outcome,
                gate_failed=gate_failed,
            )
        )

    def _extract_writeup(self, text: str) -> tuple[str, str]:
        """Extract writeup and optional title from response text.

        Returns:
            Tuple of (content, title). Title may be empty if not provided.
        """
        match = re.search(r"<writeup>(.*?)</writeup>", text, re.DOTALL)
        if match:
            writeup_text = match.group(1).strip()

            # Try to extract title
            title_match = re.search(r"<title>(.*?)</title>", writeup_text, re.DOTALL)
            if title_match:
                title = title_match.group(1).strip()
                # Remove title from content
                content = re.sub(
                    r"<title>.*?</title>", "", writeup_text, flags=re.DOTALL
                ).strip()
                return content, title

            return writeup_text, ""

        # Fall back to last paragraph if no tags
        paragraphs = text.strip().split("\n\n")
        return (paragraphs[-1] if paragraphs else "No writeup provided.", "")

    def _build_library_context(self, library: ArtifactLibrary) -> str:
        """Build context string from library contents.

        Args:
            library: Artifact library

        Returns:
            Formatted string describing library contents
        """
        if len(library) == 0:
            return "The artifact library is currently empty. You are starting fresh."

        # Sort: verified first (to encourage reuse), then by generation (newest first)
        sorted_artifacts = sorted(
            library.all(), key=lambda a: (not a.verified, -a.generation)
        )

        lines = ["Current artifact library:"]
        for artifact in sorted_artifacts:
            status = "[verified]" if artifact.verified else "[unverified]"
            lines.append(f"\n- ID: {artifact.id} {status}")
            lines.append(f"  Type: {artifact.type.value}")
            lines.append(f"  Author: {artifact.created_by} (gen {artifact.generation})")
            lines.append(f"  Description: {artifact.natural_language}")
            if artifact.lean_code:
                lines.append(f"  LEAN: {artifact.lean_code[:100]}...")
            if artifact.references:
                lines.append(f"  References: {artifact.references}")
            # Include notes - the agent's marginalia for successors
            if artifact.notes:
                lines.append(f"  Notes: {artifact.notes[:200]}...")
            # If verification failed, show the error so successors can learn
            if artifact.verification_error:
                lines.append(
                    f"  ⚠ Verification failed: {artifact.verification_error[:100]}..."
                )

        return "\n".join(lines)

    def _parse_artifacts(
        self, text: str, usage: TokenUsage | None = None
    ) -> tuple[list[Artifact], list[str]]:
        """Parse artifact definitions from LLM response.

        Args:
            text: Raw LLM response text
            usage: Token usage for this response (split among artifacts)

        Returns:
            Tuple of (proposed artifacts, referenced artifact IDs)
        """
        proposed = []
        all_references = []

        # A block without a type and a name cannot become an artifact: the
        # id is built from both.
        blocks = [b for b in parse_artifact_blocks(text) if b.type and b.name]
        # Count artifacts first to split token cost
        tokens_per_artifact = 0
        if usage and blocks:
            tokens_per_artifact = usage.total_tokens // len(blocks)

        for block in blocks:
            # Non-None by the filter above.
            assert block.type is not None and block.name is not None
            artifact_type = block.type
            name = block.name
            description = block.description or ""
            lean_code_raw = block.lean
            lean_code = _clean_lean_code(lean_code_raw)

            # The agent's marginalia
            notes = block.notes or None

            references = block.references or []

            # Map type string to enum
            type_map = {
                "definition": ArtifactType.DEFINITION,
                "lemma": ArtifactType.LEMMA,
                "theorem": ArtifactType.THEOREM,
                "insight": ArtifactType.INSIGHT,
                "strategy": ArtifactType.STRATEGY,
            }
            art_type = type_map.get(artifact_type, ArtifactType.INSIGHT)

            stacks_tag = block.stacks_tag

            # Generate unique ID
            artifact_id = f"{artifact_type}-{name}-{uuid.uuid4().hex[:8]}"

            artifact = Artifact(
                id=artifact_id,
                type=art_type,
                natural_language=description,
                lean_code=lean_code,
                lean_code_raw=lean_code_raw,
                status=VerificationStatus.UNVERIFIED,  # Will be verified later
                created_by=self.id,
                generation=self.generation,
                references=references,
                notes=notes,
                tokens_used=tokens_per_artifact,
                stacks_tag=stacks_tag,
            )
            proposed.append(artifact)
            all_references.extend(references)

        return proposed, list(set(all_references))

    # Regex to parse review blocks from LLM response
    # The decision word may carry markdown emphasis or trailing words
    # ("REJECT - unfaithful"). An exact `\w+` then `reasoning:` failed the
    # whole match on either, and an unparsed review defaults to APPROVE, so a
    # rejection written that way became an approval.
    REVIEW_PATTERN = re.compile(
        r"<review>\s*"
        r"decision:\s*[*_`\"']*(?P<decision>[A-Za-z]+)[^\n]*?\s*"
        r"reasoning:\s*(?P<reasoning>.+?)\s*"
        r"(?:modified_code:\s*(?P<modified_code>.+?)\s*)?"
        r"</review>",
        re.DOTALL,
    )

    async def review(
        self,
        pending: PendingReview,
        trace_store: TraceStore | None = None,
        goal_context: str = "",
        source_statement: str = "",
        foundation_context: str = "",
    ) -> ReviewResult:
        """Review another agent's artifact before LEAN verification.

        A reviewer used to see only what the artifact's author wrote about
        it, so it could not tell a faithful formalization from one of a
        different statement. It now also gets the goal, the goal's own text
        of the statement the artifact is for, and what the foundation holds.

        Args:
            pending: The pending review containing the artifact to review
            trace_store: Optional store the exchange is transcribed into
            goal_context: The goal's header: name, description, import
                policy and required preamble
            source_statement: The goal's text of the statement the artifact
                claims to formalize
            foundation_context: The foundation's entries and how to import
                them, as the agents that write code are told

        Returns:
            ReviewResult with decision, reasoning, and optional modified code
        """
        artifact = pending.artifact

        # Get review prompts
        system_prompt = get_prompt("review_system")
        user_prompt = get_prompt("review_user")

        user_content = user_prompt.content.format(
            goal_context=goal_context or "No goal is set for this run.",
            source_statement=source_statement or "Not available.",
            foundation_context=foundation_context or "Not available.",
            creator=artifact.created_by,
            artifact_type=artifact.type.value,
            description=artifact.natural_language,
            stacks_tag=artifact.stacks_tag or "None",
            lean_code=artifact.lean_code or "No code provided",
            notes=artifact.notes or "No notes provided",
        )

        # Query LLM
        messages = [Message(role="user", content=user_content)]
        response = await self.provider.generate(
            messages,
            system_prompt=system_prompt.content,
        )
        open_conversation(
            trace_store, self.id, self.generation, "review", system_prompt.content
        ).add_exchange(
            user_content, response.content, response.usage, response.thinking
        )

        # Parse review from response
        return self._parse_review(response.content, response.usage)

    async def read_coverage(
        self,
        artifact: Artifact,
        parts: list[tuple[str, str]],
        trace_store: TraceStore | None = None,
    ) -> tuple[dict[str, bool] | None, TokenUsage | None]:
        """Say which parts of its statement a verified artifact's code covers.

        Args:
            artifact: The artifact, holding the code Lean accepted
            parts: The statement's labelled parts, from `statement_parts`
            trace_store: Optional store the exchange is transcribed into

        Returns:
            Whether each part is covered, or None when the reply could not be
            read as one answer per part; and the call's token usage
        """
        labels = [label for label, _ in parts]
        user_content = get_prompt("coverage_review").content.format(
            stacks_tag=artifact.stacks_tag or "None",
            parts="\n\n".join(f"{label}: {text}" for label, text in parts),
            lean_code=artifact.lean_code or "No code provided",
            answer_lines="\n".join(f"{label}: covered|missing" for label in labels),
        )
        response = await self.provider.generate(
            [Message(role="user", content=user_content)]
        )
        open_conversation(
            trace_store, self.id, self.generation, "coverage", ""
        ).add_exchange(
            user_content, response.content, response.usage, response.thinking
        )
        return parse_coverage_reply(response.content, labels), response.usage

    def _parse_review(self, text: str, usage: TokenUsage | None = None) -> ReviewResult:
        """Parse review decision from LLM response.

        Args:
            text: Raw LLM response text
            usage: Token usage for this response

        Returns:
            ReviewResult with decision and reasoning
        """
        match = self.REVIEW_PATTERN.search(text)

        if match:
            decision = match.group("decision").upper()
            reasoning = match.group("reasoning").strip()
            modified_code = match.group("modified_code")
            if modified_code:
                # The review prompt asks for `modified_code: |`, so the capture
                # starts at the block-scalar header. A MODIFY overwrites
                # already-cleaned artifact code, so an uncleaned capture here
                # re-introduces the leak downstream of every other cleaning
                # site — seen on the 2026-08-19 committee smokes, where
                # reviewer-modified artifacts reached Lean as '|\n  import ...'.
                modified_code = _clean_lean_code(modified_code)

            # Normalize decision
            if decision not in ("APPROVE", "REJECT", "MODIFY"):
                decision = "APPROVE"  # Default to approve if unclear

            return ReviewResult(
                decision=decision,
                reasoning=reasoning,
                modified_code=modified_code if decision == "MODIFY" else None,
                tokens_used=usage,
            )

        # If no match, default to approve (don't block on parsing issues)
        return ReviewResult(
            decision="APPROVE",
            reasoning="Could not parse review response - defaulting to approve",
            tokens_used=usage,
        )
