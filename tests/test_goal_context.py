"""Committees and reviewers see the goal that flat agents see.

Flat and iterative agents get `Goal.to_prompt_context()`: description,
import policy, required preamble. The planning panel got the graph, the
textbook and the foundation summary; each working group got one statement's
raw text; a reviewer got the author's own description of the code. In batch
q5 no committee agent saw the Track B preamble that names Mathlib's
fibred-category API, and only 2 of 1,440 artifacts mentioned it.

The goal goes into user prompts only. System prompts stay the registry's
text (`tests/test_committee_prompts.py`).
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lms.config import ProviderConfig
from lms.goals import Goal, StacksDefinition
from lms.prompts import get_prompt
from lms.society import Society
from tests.test_society import (
    GROUP_SESSION_RESPONSES,
    MockProvider,
    RecordingVerifier,
)

DESCRIPTION = "Build ON Mathlib's FiberedCategory API; do not rebuild it."
PREAMBLE = "import Mathlib.CategoryTheory.FiberedCategory.Basic"
STATEMENT = "A category consists of objects and arrows (UNIQUE-STATEMENT-TEXT)."

PANEL_RESPONSES = [
    '<proposal><rationale>r</rationale><assignments><group id="1" task="T1" '
    'priority="1">guidance</group></assignments></proposal>',
    "<vote><decision>APPROVE</decision><comment>ok</comment></vote>",
    "<vote><decision>APPROVE</decision><comment>ok</comment></vote>",
    "<vote><decision>APPROVE</decision><comment>ok</comment></vote>",
]
APPROVE_REVIEW = "<review>\ndecision: APPROVE\nreasoning: fine\n</review>"

COMMITTEE_SYSTEM_PROMPTS = {
    get_prompt(name).content
    for name in (
        "chair_system",
        "researcher_system",
        "scribe_system",
        "planning_chair_system",
        "planning_member_system",
        "review_system",
    )
}


class RecordingProvider(MockProvider):
    """MockProvider that keeps every call's system prompt and user text."""

    def __init__(self, config: ProviderConfig, responses: list[str]) -> None:
        super().__init__(config, responses)
        self.calls: list[tuple[str | None, str]] = []

    async def generate(self, messages, system_prompt=None, max_tokens=4096):
        self.calls.append((system_prompt, "\n".join(m.content for m in messages)))
        return await super().generate(messages, system_prompt, max_tokens)


def _goal() -> Goal:
    return Goal(
        name="Kernel Track",
        description=DESCRIPTION,
        source="Stacks",
        definitions=[
            StacksDefinition(
                tag="T1", section="1.1", name="Category", content=STATEMENT
            )
        ],
        forbidden_imports=["Mathlib.Tactic"],
        preamble=PREAMBLE,
    )


def _society(tmp_path: Path, responses: list[str], n_agents: int = 1):
    provider = RecordingProvider(ProviderConfig(api_key="t", model="t"), responses)
    society = Society(
        n_agents=n_agents,
        provider=provider,
        verifier=RecordingVerifier(),
        goal=_goal(),
        foundation_path=tmp_path / "LMS" / "Foundation.lean",
    )
    return society, provider


def _calls_with(provider: RecordingProvider, system_name: str) -> list[str]:
    system = get_prompt(system_name).content
    return [user for sys_prompt, user in provider.calls if sys_prompt == system]


class TestGoalHeader:
    def test_is_the_goal_context_without_its_statements(self, tmp_path: Path):
        society, _ = _society(tmp_path, [])
        header = society._goal_header()
        full = _goal().to_prompt_context()

        assert full.startswith(header)
        assert DESCRIPTION in header
        assert PREAMBLE in header
        assert "Mathlib.Tactic" in header
        assert STATEMENT not in header

    def test_is_empty_without_a_goal(self, tmp_path: Path):
        society = Society(
            n_agents=1,
            provider=MockProvider(ProviderConfig(api_key="t", model="t")),
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
        )
        assert society._goal_header() == ""


class TestCommitteeSeesTheGoal:
    @pytest.mark.asyncio
    async def test_panel_groups_and_reviewer_get_the_goal(self, tmp_path: Path):
        society, provider = _society(
            tmp_path, PANEL_RESPONSES + GROUP_SESSION_RESPONSES + [APPROVE_REVIEW]
        )
        society.use_working_groups = True
        society.n_working_groups = 1

        await society.run_generation(0)

        panel = _calls_with(provider, "planning_chair_system") + _calls_with(
            provider, "planning_member_system"
        )
        group = (
            _calls_with(provider, "chair_system")
            + _calls_with(provider, "researcher_system")
            + _calls_with(provider, "scribe_system")
        )
        review = _calls_with(provider, "review_system")
        assert len(panel) == 4 and len(group) == 4 and len(review) == 1
        for user in panel + group + review:
            assert DESCRIPTION in user
            assert PREAMBLE in user
        # The reviewer also gets the statement itself, not only the scribe's
        # description of it.
        assert STATEMENT in review[0]

    @pytest.mark.asyncio
    async def test_system_prompts_stay_the_registry_text(self, tmp_path: Path):
        society, provider = _society(
            tmp_path, PANEL_RESPONSES + GROUP_SESSION_RESPONSES + [APPROVE_REVIEW]
        )
        society.use_working_groups = True
        society.n_working_groups = 1

        await society.run_generation(0)

        # The coverage read has no system prompt: its registry text is the
        # user message.
        assert {sys_prompt for sys_prompt, _ in provider.calls} - {None} <= (
            COMMITTEE_SYSTEM_PROMPTS
        )


class TestFlatReviewerSeesTheStatement:
    """Same review step in flat mode: the arms must not differ in it."""

    @pytest.mark.asyncio
    async def test_flat_reviewer_gets_goal_and_statement(self, tmp_path: Path):
        proposal = (
            "<artifact>\ntype: definition\nname: Category\nstacks_tag: T1\n"
            "description: d\nlean: |\n  structure Category where\n    Obj : Type\n"
            "references: []\n</artifact>"
        )
        society, provider = _society(
            tmp_path, [proposal, proposal, APPROVE_REVIEW, APPROVE_REVIEW], n_agents=2
        )

        await society.run_generation(0)

        reviews = _calls_with(provider, "review_system")
        assert len(reviews) == 2
        for user in reviews:
            assert STATEMENT in user
            assert PREAMBLE in user

    def test_unknown_tag_says_so(self, tmp_path: Path):
        society, _ = _society(tmp_path, [])
        assert "no statement tagged" in society._statement_for_review("CAT-0013")
        assert STATEMENT in society._statement_for_review('"T1"')
