"""What an agent is shown of a failed Lean verification.

Lean starts every message with the temp file's absolute path, about 65
characters of `.../lean/.lake/verify-temp/verify_<hex>.lean`, and the repair
and retry prompts cut the whole text at 500 characters. Most failures carry
more than one error, so an agent often saw only part of the first.
"""

import re

import pytest

from lms.agent import Agent
from lms.artifacts import ArtifactLibrary
from lms.config import ProviderConfig
from lms.lean.errors import format_lean_error
from lms.lean.imports import scoped_notation_hint
from lms.lean.interface import VerificationResult
from lms.working_group import Role, WorkingGroup, WorkingGroupConfig
from tests.test_accounting import ARTIFACT_RESPONSE
from tests.test_accounting import MockProvider as AccountingProvider
from tests.test_working_group import REPAIRED_ARTIFACT, RecordingProvider

TEMP = "/home/someone/code/lms-box-l2-s3/lean/.lake/verify-temp/verify_d7211970.lean"
FIRST = (
    f"{TEMP}:24:37: error: Application type mismatch: The argument\n  U\nhas type\n  C\n"
    "but is expected to have type\n  (?m.5 ⥤ ?m.3) ⥤ (?m.7 ⥤ ?m.9) ⥤ CategoryTheory.Cat.{?u.11, ?u.12}\n"
    "in the application\n  CategoryTheory.Functor.Fiber U (CategoryTheory.Functor.id C) "
    "(CategoryTheory.Functor.const C)\n"
    "after elaborating the binder `(φ : a ⟶ b)` against `CategoryTheory.Functor.IsHomLift p f φ` with\n"
    "  p := CategoryTheory.Functor.id (CategoryTheory.Functor.Fiber U (CategoryTheory.Functor.id C))\n"
)
SECOND = (
    f"{TEMP}:25:88: error(lean.synthInstanceFailed): failed to synthesize instance of type class\n"
    "  OfNat (U ⟶ U) 1\n"
    "numerals are polymorphic in Lean, but the numeral `1` cannot be used in a context where the\n"
    "expected type is\n  U ⟶ U\ndue to the absence of the instance above\n"
)
TWO_ERRORS = FIRST + SECOND


def test_the_second_error_starts_past_the_old_cap():
    assert TWO_ERRORS.index("25:88") > 500


def test_the_temp_path_is_stripped_from_each_error_line():
    shown = format_lean_error(TWO_ERRORS)
    assert "verify-temp" not in shown
    lines = shown.splitlines()
    assert lines[0].startswith("24:37: error: Application type mismatch")
    assert any(
        line.startswith("25:88: error(lean.synthInstanceFailed)") for line in lines
    )


def test_lane_one_and_scrubbed_paths_are_stripped_too():
    error = "$HOME/code/lms-box/lean/.lake/verify-temp/verify_ab12.lean:3:4: error: unknown identifier 'x'"
    assert format_lean_error(error) == "3:4: error: unknown identifier 'x'"


def test_lines_without_the_temp_path_are_kept_as_they_are():
    error = (
        "Unknown module: `Mathlib.CategoryTheory.FiberedCategory.Basic`\n"
        ".lake/packages/mathlib/Mathlib/Order/Basic.lean:12:3: error: deprecated"
    )
    assert format_lean_error(error) == error


def test_an_error_under_the_cap_is_shown_whole():
    shown = format_lean_error(TWO_ERRORS)
    assert shown == TWO_ERRORS.replace(f"{TEMP}:", "")


def test_a_long_error_is_cut_at_a_line_boundary_and_says_so():
    lines = [f"{TEMP}:{n}:1: error: " + "x" * 60 for n in range(1, 101)]
    shown = format_lean_error("\n".join(lines))
    *body, note = shown.splitlines()
    stripped = [line.replace(f"{TEMP}:", "") for line in lines]
    assert body == stripped[: len(body)]
    assert 1500 < len("\n".join(body)) <= 2000
    assert "more characters not shown" in note


def test_a_long_error_keeps_the_notation_hint_at_its_end():
    hint = scoped_notation_hint("def f := a ≫ b")
    assert hint is not None
    lines = [f"{TEMP}:{n}:1: error: " + "x" * 60 for n in range(1, 101)]
    shown = format_lean_error("\n".join(lines) + "\n" + hint)
    *body, note, last = shown.splitlines()
    assert last == hint
    assert "more characters not shown" in note
    assert len("\n".join(body)) + len(hint) <= 2000


def test_a_short_first_line_then_one_long_line_still_shows_most_of_the_cap():
    shown = format_lean_error("error: short\n" + "y" * 5000)
    body, note = shown.rsplit("\n", 1)
    assert len(body) == 2000
    assert "more characters not shown" in note


def _group(provider):
    config = WorkingGroupConfig(
        group_id=1,
        task_tag="0013",
        task_name="Category",
        task_content="Define Category",
        guidance="...",
        members_per_role={Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: 1},
    )
    return WorkingGroup(config=config, provider=provider)


@pytest.mark.asyncio
async def test_the_repair_prompt_shows_the_second_error():
    provider = RecordingProvider([REPAIRED_ARTIFACT])
    await _group(provider).repair("def broken := 1", TWO_ERRORS)
    assert "25:88: error(lean.synthInstanceFailed)" in provider.prompts[-1]
    assert "verify-temp" not in provider.prompts[-1]


class _RecordingAccountingProvider(AccountingProvider):
    def __init__(self, responses):
        super().__init__(
            ProviderConfig(api_key="test", model="test"), responses=responses
        )
        self.last_messages: list[str] = []

    async def generate(self, messages, system_prompt=None, max_tokens=None):
        self.last_messages.append(messages[-1].content)
        return await super().generate(messages, system_prompt, max_tokens)


@pytest.mark.asyncio
@pytest.mark.parametrize("max_attempts", [2, 1])
async def test_the_retry_and_last_attempt_feedback_show_the_second_error(max_attempts):
    provider = _RecordingAccountingProvider([ARTIFACT_RESPONSE])
    agent = Agent(id="agent-0", provider=provider, generation=1)

    async def verify_fn(code: str) -> VerificationResult:
        return VerificationResult(
            success=False,
            code=code,
            verifier_kind="real",
            verifier_id="test",
            error=TWO_ERRORS,
        )

    await agent.propose_iterative(
        library=ArtifactLibrary(), verify_fn=verify_fn, max_attempts=max_attempts
    )
    feedback = provider.last_messages[1]
    assert "25:88: error(lean.synthInstanceFailed)" in feedback
    assert "verify-temp" not in feedback


def test_the_note_counts_exactly_the_characters_left_out():
    error = "\n".join(f"{i}:1: error: " + "x" * 80 for i in range(1, 60))
    shown, note = format_lean_error(error).rsplit("\n", 1)
    hidden = int(re.search(r"(\d+) more character", note).group(1))
    assert error.startswith(shown + "\n")
    assert len(shown) + 1 + hidden == len(error)


def test_one_character_left_out_is_named_in_the_singular():
    note = format_lean_error("x" * 21, limit=20).rsplit("\n", 1)[1]
    assert note == "... 1 more character not shown"
