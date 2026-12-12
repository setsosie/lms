"""What a generation records, the same way in every mode.

Reuse is the ratchet measure, and the arms are compared on it and at a
matched token budget (ADR 0003), so a mode that counts either differently
measures the harness instead of the collective.
"""

from __future__ import annotations

from pathlib import Path
from unittest import mock

import pytest

from lms.agent import IterativeResponse
from lms.artifacts import Artifact, ArtifactType
from lms.config import ProviderConfig
from lms.goals import Goal, StacksDefinition
from lms.lean.interface import VerificationStatus
from lms.society import BudgetExceeded, Society
from lms.working_group import Role, WorkingGroup, WorkingGroupConfig
from tests.test_society import (
    GROUP_SESSION_RESPONSES,
    MockProvider,
    RecordingVerifier,
    ScriptedVerifier,
    StubLeanVerifier,
    _committee_society,
)

CONFIG = ProviderConfig(api_key="t", model="t")
CALL_TOKENS = 150  # MockProvider's usage per call

UNCITED_FUNCTOR = """<artifact>
type: definition
name: Functor
stacks_tag: T1
description: builds on Category without citing it
lean: |
  structure Functor (C : Category) where
    objMap : C.Ob → C.Ob
references: []
</artifact>"""


def _category(generation: int = 0) -> Artifact:
    return Artifact(
        id="art-0013",
        type=ArtifactType.DEFINITION,
        natural_language="Definition of a category",
        lean_code="structure Category where\n  Ob : Type\n",
        status=VerificationStatus.VERIFIED_LEAN,
        created_by="agent-0-mock",
        generation=generation,
    )


def _seed_category(society: Society) -> None:
    base = _category()
    society.library.add(base)
    assert society.foundation.add_artifact(base)


# --- (a) committee reference counts ----------------------------------------


class TestCommitteeReferenceCounts:
    """`artifacts_referenced` and `fresh_creations` started at 0 in committee
    mode and were never incremented."""

    @pytest.mark.asyncio
    async def test_reuse_is_counted(self, tmp_path: Path):
        society = _committee_society(
            tmp_path,
            GROUP_SESSION_RESPONSES[:3] + [UNCITED_FUNCTOR],
            RecordingVerifier(),
        )
        society.use_peer_review = False
        _seed_category(society)

        result = await society.run_generation(1)

        assert result.artifacts_referenced == 1
        assert result.fresh_creations == 0

    @pytest.mark.asyncio
    async def test_fresh_work_is_counted(self, tmp_path: Path):
        society = _committee_society(
            tmp_path, list(GROUP_SESSION_RESPONSES), RecordingVerifier()
        )
        society.use_peer_review = False

        result = await society.run_generation(0)

        assert result.artifacts_created == 1
        assert result.fresh_creations == 1
        assert result.artifacts_referenced == 0

    @pytest.mark.asyncio
    async def test_a_session_with_no_code_creates_nothing(self, tmp_path: Path):
        no_code = [
            "Let's talk.",
            "I have no code yet.",
            "CONSENSUS REACHED",
            "<artifact>\ntype: definition\nname: X\n</artifact>",
        ]
        society = _committee_society(tmp_path, no_code, RecordingVerifier())
        society.use_peer_review = False

        result = await society.run_generation(0)

        assert result.artifacts_created == 0
        assert len(society.library) == 0

    @pytest.mark.asyncio
    async def test_an_unexpected_scribe_type_does_not_end_the_generation(
        self, tmp_path: Path
    ):
        scribe = GROUP_SESSION_RESPONSES[3].replace(
            "type: definition", "type: structure"
        )
        society = _committee_society(
            tmp_path, GROUP_SESSION_RESPONSES[:3] + [scribe], RecordingVerifier()
        )
        society.use_peer_review = False

        result = await society.run_generation(0)

        assert result.artifacts_created == 1
        (artifact,) = society.library.all()
        assert artifact.type is ArtifactType.DEFINITION


# --- (b) every mode derives references from the code -----------------------


class TestFlatAndIterativeDeriveReferences:
    """`_derive_references` ran only in committee mode, so flat and iterative
    runs recorded reuse only when an agent cited it."""

    @pytest.mark.asyncio
    async def test_flat(self, tmp_path: Path):
        society = Society(
            n_agents=1,
            provider=MockProvider(CONFIG, [UNCITED_FUNCTOR]),
            verifier=StubLeanVerifier(),
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
        )
        society.use_peer_review = False
        _seed_category(society)

        result = await society.run_generation(1)

        (functor,) = [a for a in society.library.all() if a.id != "art-0013"]
        assert functor.references == ["art-0013"]
        assert society.library.reused_artifact_count() == 1
        assert result.artifacts_referenced == 1
        assert result.fresh_creations == 0
        assert society.artifacts_by_agent[functor.created_by]["referenced"] == 1

    @pytest.mark.asyncio
    async def test_iterative(self, tmp_path: Path):
        society = Society(
            n_agents=1,
            provider=MockProvider(CONFIG),
            verifier=StubLeanVerifier(),
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
        )
        society.iterative_mode = True
        _seed_category(society)
        functor = Artifact(
            id="functor-1",
            type=ArtifactType.DEFINITION,
            natural_language="uses Category",
            lean_code="structure Functor (C : Category) where\n  f : C.Ob → C.Ob",
            status=VerificationStatus.VERIFIED_LEAN,
            created_by=society.agents[0].id,
            generation=1,
        )
        response = IterativeResponse(
            attempts=[], final_artifact=functor, success=True, writeup=""
        )

        with mock.patch.object(
            society.agents[0],
            "propose_iterative",
            mock.AsyncMock(return_value=response),
        ):
            result = await society.run_generation(1)

        assert functor.references == ["art-0013"]
        assert society.library.reused_artifact_count() == 1
        assert result.artifacts_referenced == 1


class TestSiblingsAreNotReuse:
    """Code from generation g was written against the foundation as g
    began, so a sibling promoted earlier in g is not something it reused."""

    def test_only_earlier_generations_count(self, tmp_path: Path):
        society = _committee_society(tmp_path, [], RecordingVerifier())
        society.foundation.add_artifact(_category(generation=0))
        sibling = Artifact(
            id="art-sibling",
            type=ArtifactType.DEFINITION,
            natural_language="same generation",
            lean_code="structure Pointed where\n  pt : Nat\n",
            status=VerificationStatus.VERIFIED_LEAN,
            created_by="group-1",
            generation=3,
        )
        society.foundation.add_artifact(sibling)
        code = "def f (C : Category) (p : Pointed) : Nat := p.pt\n"

        assert society._derive_references(code) == {"art-0013", "art-sibling"}
        assert society._derive_references(code, generation=3) == {"art-0013"}

    @pytest.mark.asyncio
    async def test_end_to_end_in_a_committee_generation(self, tmp_path: Path):
        def session(tag: str, lean: str) -> list[str]:
            return [
                "Let's begin.",
                "```lean\n" + lean + "\n```",
                "CONSENSUS REACHED",
                f"<artifact>\ntype: definition\nname: X{tag}\nstacks_tag: {tag}\n"
                "description: d\nlean: |\n  "
                + lean.replace("\n", "\n  ")
                + "\nreferences: []\n</artifact>",
            ]

        goal = Goal(
            name="g",
            description="d",
            source="s",
            definitions=[
                StacksDefinition(
                    tag="T1", section="1.1", name="Pointed", content=".", requires=[]
                ),
                StacksDefinition(
                    tag="T2", section="1.2", name="Uses", content=".", requires=[]
                ),
            ],
        )
        provider = ByTaskProvider(
            {
                "T1": session("T1", "structure Pointed where\n  pt : Nat"),
                "T2": session("T2", "def usesPointed (p : Pointed) : Nat := p.pt"),
            }
        )
        society = Society(
            n_agents=1,
            provider=provider,
            verifier=StubLeanVerifier(),
            goal=goal,
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
        )
        society.use_working_groups = True
        society.use_planning_panel = False
        society.use_peer_review = False
        society.n_working_groups = 2

        await society.run_generation(0)

        uses = [a for a in society.library.all() if a.stacks_tag == "T2"]
        assert len(uses) == 1
        assert uses[0].references == []


class ByTaskProvider(MockProvider):
    """Answers each working group from its own script, by the task in the
    prompt, so parallel groups cannot consume each other's responses."""

    def __init__(self, scripts: dict[str, list[str]]) -> None:
        super().__init__(CONFIG)
        self.scripts = {tag: list(lines) for tag, lines in scripts.items()}

    async def generate(self, messages, system_prompt=None, max_tokens=4096):
        text = "\n".join(m.content for m in messages)
        if "covered|missing" in text:
            # A coverage read of a verified artifact is no group's turn.
            self.responses = []
            return await super().generate(messages, system_prompt, max_tokens)
        (tag,) = [t for t in self.scripts if f"{t}: " in text or f"Task: {t} " in text]
        self.responses = [self.scripts[tag].pop(0)]
        self.call_count = 0
        return await super().generate(messages, system_prompt, max_tokens)


# --- (c) the token cap holds inside a generation ---------------------------


class TestTokenCapInsideAGeneration:
    """`max_tokens` was checked only between generations, so one committee
    generation could run far past it."""

    @pytest.mark.asyncio
    async def test_committee_stops_issuing_calls_at_the_cap(self, tmp_path: Path):
        society = _committee_society(
            tmp_path, list(GROUP_SESSION_RESPONSES), RecordingVerifier()
        )
        society.max_tokens = 2 * CALL_TOKENS

        result = await society.run_generation(0)

        # Chair opening and the researcher's turn; the chair's summary, the
        # scribe and the review are never asked for.
        assert society.provider.call_count == 2  # type: ignore[attr-defined]
        assert result.budget_stopped is True
        assert result.artifacts_created == 0
        assert society.total_tokens_used == 2 * CALL_TOKENS
        with pytest.raises(BudgetExceeded):
            await society.run_generation(1)

    @pytest.mark.asyncio
    async def test_planning_panel_stops_and_assigns_nothing(self, tmp_path: Path):
        society = _committee_society(
            tmp_path,
            [
                '<proposal><rationale>r</rationale><assignments><group id="1" '
                'task="T1" priority="1">g</group></assignments></proposal>',
                "<vote><decision>APPROVE</decision><comment>ok</comment></vote>",
            ],
            RecordingVerifier(),
        )
        society.use_planning_panel = True
        society.max_tokens = 2 * CALL_TOKENS

        result = await society.run_generation(0)

        assert society.provider.call_count == 2  # type: ignore[attr-defined]
        assert result.budget_stopped is True
        assert society.dependency_graph is not None
        assert society.dependency_graph.nodes["T1"].status.value == "available"

    @pytest.mark.asyncio
    async def test_iterative_stops_issuing_calls_at_the_cap(self, tmp_path: Path):
        proposal = (
            "<artifact>\ntype: definition\nname: X\ndescription: d\n"
            "lean: def x : Nat := 1\nreferences: []\n</artifact>"
        )
        society = Society(
            n_agents=1,
            provider=MockProvider(CONFIG, [proposal]),
            verifier=ScriptedVerifier(["error"] * 10),
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
            max_tokens=2 * CALL_TOKENS,
        )
        society.iterative_mode = True

        result = await society.run_generation(0)

        # Two attempts, then neither a third attempt nor the writeup.
        assert society.provider.call_count == 2  # type: ignore[attr-defined]
        assert result.budget_stopped is True
        assert result.attempts_total == 2
        assert result.artifacts_created == 1  # the latest attempt is kept

    @pytest.mark.asyncio
    async def test_no_cap_means_no_stop(self, tmp_path: Path):
        society = _committee_society(
            tmp_path,
            GROUP_SESSION_RESPONSES
            + ["<review>\ndecision: APPROVE\nreasoning: ok\n</review>"],
            RecordingVerifier(),
        )

        result = await society.run_generation(0)

        # 4 group + 1 review + 1 coverage calls.
        assert society.provider.call_count == 6  # type: ignore[attr-defined]
        assert result.budget_stopped is False


# --- (d) --mixed --groups rotates providers like flat mode -----------------


class TestMixedCommitteeProviders:
    @pytest.mark.asyncio
    async def test_panel_and_groups_take_seats_across_providers(self, tmp_path: Path):
        votes = ["<vote><decision>APPROVE</decision><comment>ok</comment></vote>"] * 3
        panel = MockProvider(
            CONFIG,
            [
                "<proposal><rationale>r</rationale><assignments>"
                '<group id="1" task="T1" priority="1">g</group>'
                '<group id="2" task="T2" priority="2">g</group>'
                "</assignments></proposal>",
                *votes,
            ],
        )
        first = MockProvider(CONFIG, list(GROUP_SESSION_RESPONSES))
        second = MockProvider(CONFIG, list(GROUP_SESSION_RESPONSES))
        goal = Goal(
            name="g",
            description="d",
            source="s",
            definitions=[
                StacksDefinition(
                    tag="T1", section="1.1", name="Category", content=".", requires=[]
                ),
                StacksDefinition(
                    tag="T2", section="1.2", name="Functor", content=".", requires=[]
                ),
            ],
        )
        society = Society(
            n_agents=3,
            providers=[panel, first, second],
            verifier=RecordingVerifier(),
            goal=goal,
            foundation_path=tmp_path / "LMS" / "Foundation.lean",
        )
        society.use_working_groups = True
        society.use_peer_review = False
        society.n_working_groups = 2

        await society.run_generation(0)

        # Agents read coverage in turn: the first two agents, whose providers
        # are `panel` and `first`, each read one of the two verified artifacts.
        assert panel.call_count == 4 + 1
        assert first.call_count == 4 + 1
        assert second.call_count == 4


# --- (e) what max_turns counts ---------------------------------------------


@pytest.mark.asyncio
async def test_max_turns_counts_the_opening_and_the_scribe():
    """Not an off-by-one: `max_turns` is the whole session, so 5 turns are
    the opening, three discussion rounds and the scribe."""
    from tests.test_working_group import MockProvider as GroupProvider

    provider = GroupProvider(["No consensus yet."])
    group = WorkingGroup(
        config=WorkingGroupConfig(
            group_id=1,
            task_tag="T1",
            task_name="t",
            task_content=".",
            guidance="",
            max_turns=5,
            members_per_role={Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: 1},
        ),
        provider=provider,
    )

    await group.run_session()

    # opening + 3 x (researcher + chair summary) + scribe
    assert provider.call_count == 1 + 3 * 2 + 1
