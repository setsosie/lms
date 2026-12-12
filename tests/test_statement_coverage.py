"""A statement splits into labelled parts, and a coverage reply is read per part.

The parts are the text before the first top-level ``enumerate`` and one per
top-level ``\\item``. A reply that does not answer every part exactly once,
with ``covered`` or ``missing``, is not read: it is never turned into a guess.
"""

import json
from pathlib import Path

import pytest

from lms.artifacts import Artifact, ArtifactLibrary, PendingReview
from lms.coverage import parse_coverage_reply, statement_parts
from lms.dependency import TaskStatus
from lms.goals import Goal, StacksDefinition
from lms.prompts import REVIEW_USER_PROMPT_V1_1, get_all_versions, get_prompt
from lms.providers.base import GenerationResponse, Message, TokenUsage
from lms.run import print_coverage_summary
from lms.seed import load_seed
from lms.society import Society
from tests.test_goal_context import RecordingProvider
from tests.test_society import (
    GROUP_SESSION_RESPONSES,
    MockProvider,
    ProviderConfig,
    StubLeanVerifier,
)
from tests.test_tag_closure import FLAT_RESPONSE

TRACK_B = Path(__file__).parent.parent / "goals" / "stacks_kernel_track_b.json"
LABELS = ["opening", "(1)", "(2)"]
# The artifact that closed 003T in batch q4, and D4's read of it.
Q4_003T = json.loads(
    (Path(__file__).parent / "fixtures" / "q4_003t_artifact.json").read_text()
)
D4_READ = {"opening": True, "(1)": False, "(2)": True}
NOTHING_COVERED = "opening: missing\n(1): missing\n(2): missing"


def _category() -> StacksDefinition:
    # Made afresh for each test: a run marks its statement formalized.
    return StacksDefinition(
        tag="T1",
        section="1.1",
        name="Definition: Category",
        content="A category has\n\\begin{enumerate}\n\\item objects, and\n"
        "\\item morphisms.\n\\end{enumerate}",
    )


class CoverageProvider(MockProvider):
    """Answers a coverage read with `reply`, or raises it; other calls take the script."""

    def __init__(
        self, reply: str | Exception, responses: list[str] | None = None
    ) -> None:
        super().__init__(ProviderConfig(api_key="test", model="test"), responses)
        self.reply = reply
        self.asked: list[str] = []

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        if "covered|missing" not in messages[-1].content:
            return await super().generate(messages, system_prompt, max_tokens)
        if isinstance(self.reply, Exception):
            raise self.reply
        self.asked.append(messages[-1].content)
        usage = TokenUsage(input_tokens=10, output_tokens=5)
        return GenerationResponse(content=self.reply, usage=usage, provider=self.name)


def _society(
    tmp_path: Path,
    statement: StacksDefinition,
    provider: CoverageProvider,
    n_agents: int = 2,
) -> Society:
    return Society(
        n_agents=n_agents,
        provider=provider,
        verifier=StubLeanVerifier(),
        goal=Goal(
            name="Test Goal", description="Test", source="Test", definitions=[statement]
        ),
        foundation_path=tmp_path / "LMS" / "Foundation.lean",
    )


def _statement(tag: str) -> str:
    definitions = json.loads(TRACK_B.read_text())["definitions"]
    return next(d["content"] for d in definitions if d["tag"] == tag)


def test_parts_of_003t_are_the_opening_and_its_two_conditions():
    parts = statement_parts(_statement("003T"))
    assert [label for label, _ in parts] == LABELS
    opening, lifts_exist, lifts_are_unique = (text for _, text in parts)
    assert opening.startswith("Let $p : \\mathcal{S} \\to \\mathcal{C}$ be a functor.")
    assert "enumerate" not in opening
    assert lifts_exist.startswith("For every morphism $f : V \\to U$")
    assert "there is a lift" in lifts_exist and "unique" not in lifts_exist
    assert "there exists a unique lift" in lifts_are_unique
    assert "\\item" not in lifts_exist + lifts_are_unique


def test_parts_of_a_statement_without_a_list_is_the_whole():
    text = "A category is a groupoid if every morphism is an isomorphism."
    assert statement_parts(text) == [("whole", text)]


def test_parts_keep_a_nested_list_inside_its_item():
    text = (
        "Conditions:\n\\begin{enumerate}\n\\item outer one, where\n"
        "\\begin{enumerate}\n\\item inner a\n\\item inner b\n\\end{enumerate}\n"
        "\\item outer two\n\\end{enumerate}"
    )
    parts = dict(statement_parts(text))
    assert list(parts) == LABELS
    assert "inner a" in parts["(1)"] and "inner b" in parts["(1)"]
    assert parts["(2)"].strip() == "outer two"


def test_parts_keep_what_follows_the_list_as_closing():
    # A lemma's conclusion can come after its list of assumptions; the source
    # note that ends every statement is not a part.
    parts = dict(statement_parts(_statement("06N4")))
    assert list(parts) == ["opening", "(1)", "(2)", "(3)", "closing"]
    assert parts["closing"] == (
        "Then the fibre product $x \\times_y z$ exists and is isomorphic to $w$."
    )


def test_coverage_reply_is_read_per_part():
    reply = "opening: covered\n(1): missing\nReason: no lift is said to exist.\n(2): covered"
    assert parse_coverage_reply(reply, LABELS) == {
        "opening": True,
        "(1)": False,
        "(2)": True,
    }


@pytest.mark.parametrize(
    "reply",
    [
        "The artifact formalizes the definition faithfully.",  # no verdict lines
        "opening: covered\n(2): covered",  # a part left unanswered
        "opening: covered\n(1): covered\n(2): covered\n(3): covered",  # a part the statement lacks
        "opening: covered\n(1): mostly\n(2): covered",  # neither of the two words
        "opening: covered\n(1): covered\n(1): missing\n(2): covered",  # a part answered twice
    ],
)
def test_coverage_unparsed_is_none(reply):
    assert parse_coverage_reply(reply, LABELS) is None


def test_coverage_prompt_is_registered():
    assert get_all_versions()["coverage_review"] == "1.0.0"
    prompt = get_prompt("coverage_review").content
    assert "<label>: covered|missing" in prompt
    assert "<label> reason:" in prompt


async def test_coverage_003t_fixture(tmp_path: Path):
    provider = CoverageProvider(
        "opening: covered\n(1): missing\n(1) reason: no field says a lift exists.\n"
        "(2): covered"
    )
    society = _society(tmp_path, StacksDefinition(**Q4_003T["statement"]), provider)
    artifact = Artifact.from_dict(Q4_003T["artifact"])

    await society._read_coverage(artifact, 0, 4, society._generation_budget())

    assert artifact.coverage == D4_READ
    (asked,) = provider.asked
    assert "opening: Let $p : \\mathcal{S} \\to \\mathcal{C}$ be a functor." in asked
    assert "(1): For every morphism $f : V \\to U$" in asked
    assert "is_fibred : ∀ {X Y : S} (f : X ⟶ Y), IsCartesianOverC π f" in asked
    # The read is part of the run's record.
    society.library.add(artifact)
    society.library.save(tmp_path / "artifacts.json")
    saved = ArtifactLibrary.load(tmp_path / "artifacts.json")
    assert saved.artifacts[artifact.id].coverage == D4_READ


async def test_a_reply_that_cannot_be_read_is_stored_as_not_read(tmp_path: Path):
    society = _society(
        tmp_path, _category(), CoverageProvider("The code looks faithful to me.")
    )
    artifact = Artifact.from_dict(Q4_003T["artifact"] | {"stacks_tag": "T1"})

    spent = await society._read_coverage(artifact, 0, 0, society._generation_budget())

    assert artifact.coverage is None
    # The call was still made, and is charged to the statement.
    assert spent == society.total_tokens_used == 15
    assert [r.outcome for r in society.ledger.records] == ["coverage"]


async def test_flat_verified_artifacts_are_read_by_another_agent(tmp_path: Path):
    provider = CoverageProvider(NOTHING_COVERED, [FLAT_RESPONSE])
    society = _society(tmp_path, _category(), provider)
    society.use_peer_review = False

    result = await society.run_generation(0)

    verified = society.library.get_verified()
    assert result.artifacts_verified == len(verified) == len(provider.asked) == 2
    assert all(a.coverage == dict.fromkeys(LABELS, False) for a in verified)
    readers = [r.agent_id for r in society.ledger.records if r.outcome == "coverage"]
    assert sorted(readers) == sorted(agent.id for agent in society.agents)
    assert all(reader != a.created_by for reader, a in zip(readers, verified))


async def test_coverage_does_not_change_closure(tmp_path: Path):
    # A committee artifact read as covering nothing still closes its tag.
    provider = CoverageProvider(NOTHING_COVERED, GROUP_SESSION_RESPONSES)
    society = _society(tmp_path, _category(), provider, n_agents=1)
    society.use_working_groups = True
    society.n_working_groups = 1
    society.use_planning_panel = False

    await society.run_generation(0)

    (artifact,) = society.library.get_verified()
    assert len(provider.asked) == 1
    assert artifact.coverage == dict.fromkeys(LABELS, False)
    assert society.goal is not None and society.goal.definitions[0].formalized
    assert society.dependency_graph is not None
    assert society.dependency_graph.nodes["T1"].status is TaskStatus.DONE


def test_summary_prints_coverage(capsys: pytest.CaptureFixture[str]):
    read = Artifact.from_dict(Q4_003T["artifact"] | {"coverage": D4_READ})
    unread = Artifact.from_dict(Q4_003T["artifact"] | {"id": "Other-0a1b2c3d"})

    print_coverage_summary([read, unread])

    out = capsys.readouterr().out
    assert "003T CategoryFibredInGroupoids: opening ✓ (1) ✗ (2) ✓" in out
    assert "not read: 1" in out


USES_FOUNDATION = (
    "import LMS.Foundation\nopen LMS.Foundation\n"
    "structure Category where\n  base : Pointed"
)


def _keep_pointed(society: Society) -> None:
    """Put one verified entry, `Pointed`, in the society's foundation."""
    kept = Q4_003T["artifact"] | {
        "id": "Pointed-0a1b2c3d",
        "lean_code": "structure Pointed where\n  pt : Nat",
        "generation": 0,
    }
    society.foundation.add_artifact(Artifact.from_dict(kept))


async def test_review_prompt_carries_statement_and_foundation(tmp_path: Path):
    provider = RecordingProvider(ProviderConfig(api_key="t", model="t"), ["ok"])
    society = _society(tmp_path, StacksDefinition(**Q4_003T["statement"]), provider)
    _keep_pointed(society)
    pending = PendingReview(artifact=Artifact.from_dict(Q4_003T["artifact"]))

    await society._timed_review(society.agents[0], pending)

    _, asked = provider.calls[-1]
    assert get_all_versions()["review_user"] == "1.2.0"
    assert REVIEW_USER_PROMPT_V1_1.version == "1.1.0"  # the old text is kept
    assert "there exists a unique lift $\\chi : z \\to y$" in asked
    assert "VERIFIED FOUNDATION (import LMS.Foundation)" in asked
    assert "structure Pointed where" in asked
    assert "`import LMS.Foundation` and `open LMS.Foundation` are valid" in asked


@pytest.mark.parametrize(
    ("rewrite", "adopted"),
    [
        ("structure Category where\n  base : Nat", False),  # drops the import
        (USES_FOUNDATION + "\n  extra : Nat", True),  # keeps it
    ],
)
async def test_modify_dropping_foundation_import_not_adopted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rewrite: str, adopted: bool
):
    def block(code: str) -> str:
        return "|\n  " + code.replace("\n", "\n  ")

    scribe = (
        "<artifact>\ntype: definition\nname: Category\nstacks_tag: T1\n"
        f"description: A category over a pointed base\nlean: {block(USES_FOUNDATION)}\n"
        "</artifact>"
    )
    review = (
        "<review>\ndecision: MODIFY\nreasoning: tidier\n"
        f"modified_code: {block(rewrite)}\n</review>"
    )
    provider = CoverageProvider(
        NOTHING_COVERED, [*GROUP_SESSION_RESPONSES[:3], scribe, review]
    )
    society = _society(tmp_path, _category(), provider, n_agents=1)
    society.use_working_groups = True
    society.n_working_groups = 1
    society.use_planning_panel = False
    _keep_pointed(society)

    await society.run_generation(1)

    (artifact,) = society.library.get_verified()
    refused = "[review] MODIFY by agent-0-mock not adopted: drops import LMS.Foundation"
    assert ("extra : Nat" in (artifact.lean_code or "")) is adopted
    assert "base : Pointed" in (artifact.lean_code or "")
    assert (refused in capsys.readouterr().out) is not adopted


FLAT_USES_FOUNDATION = FLAT_RESPONSE.replace(
    "structure Category where\n    Obj : Type",
    USES_FOUNDATION.replace("\n", "\n  "),
)
MODIFY_WITHOUT_IMPORT = (
    "<review>\ndecision: MODIFY\nreasoning: tidier\n"
    "modified_code: |\n  structure Category where\n    base : Nat\n</review>"
)


class FlatProvider(CoverageProvider):
    """Proposes `proposal` to every agent and reviews every artifact as `review`."""

    def __init__(
        self, proposal: str, review: str, coverage: str | Exception = NOTHING_COVERED
    ):
        super().__init__(coverage)
        self.proposal, self.review = proposal, review

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        self.responses = [
            self.review
            if system_prompt == get_prompt("review_system").content
            else self.proposal
        ]
        return await super().generate(messages, system_prompt, max_tokens)


async def test_flat_modify_dropping_foundation_import_not_adopted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    provider = FlatProvider(FLAT_USES_FOUNDATION, MODIFY_WITHOUT_IMPORT)
    society = _society(tmp_path, _category(), provider)
    _keep_pointed(society)

    await society.run_generation(1)

    verified = society.library.get_verified()
    assert len(verified) == 2
    assert all("base : Pointed" in (a.lean_code or "") for a in verified)
    assert (
        capsys.readouterr().out.count("not adopted: drops import LMS.Foundation") == 2
    )


@pytest.mark.parametrize(("n_agents", "reads"), [(2, 0), (3, 3)])
async def test_the_reviewer_whose_rewrite_was_adopted_does_not_read_it(
    tmp_path: Path, n_agents: int, reads: int
):
    # Nothing here uses the foundation, so each rewrite is adopted. With two
    # agents the only agent that did not write an artifact rewrote it.
    provider = FlatProvider(FLAT_RESPONSE, MODIFY_WITHOUT_IMPORT)
    society = _society(tmp_path, _category(), provider, n_agents=n_agents)

    await society.run_generation(0)

    verified = society.library.get_verified()
    assert len(verified) == n_agents
    assert len(provider.asked) == reads
    assert sum(a.coverage is not None for a in verified) == reads


async def test_a_failed_read_does_not_lose_the_verified_artifact(tmp_path: Path):
    lost = RuntimeError("the server went away")
    society = _society(tmp_path, _category(), FlatProvider(FLAT_RESPONSE, "ok", lost))
    society.use_peer_review = False

    with pytest.raises(RuntimeError, match="the server went away"):
        await society.run_generation(0)

    # Lean accepted both before any read was asked for: they are kept and count.
    assert len(society.library.get_verified()) == 2
    assert len(society.foundation.entries) == 1
    assert society.goal is not None and society.goal.definitions[0].formalized


USES_SEED = (
    "import LMS.Foundation\nopen LMS.Foundation\n"
    "structure CFunctor (C D : Type) [Category C] [Category D] where\n  obj : C → D"
)


@pytest.mark.parametrize(
    ("original", "rewrite", "adopted"),
    [
        # Names an entry agents built, and the rewrite drops the import.
        (USES_FOUNDATION, "structure Category where\n  base : Nat", False),
        # Names only the seed's `Category`, and the rewrite drops the import.
        (USES_SEED, USES_SEED.split("\n", 2)[2], False),
        # Imports the foundation and uses nothing in it.
        ("import LMS.Foundation\ndef one : Nat := 1", "def one : Nat := 1", True),
        # Uses a foundation name and never imported the foundation.
        ("def p : Pointed := ⟨0⟩", "def p : Pointed := ⟨1⟩", True),
        # Keeps the import.
        (USES_SEED, USES_SEED + "\n  map : Nat", True),
    ],
)
def test_a_rewrite_is_refused_only_when_it_drops_an_import_the_code_uses(
    tmp_path: Path, original: str, rewrite: str, adopted: bool
):
    society = _society(tmp_path, _category(), CoverageProvider(NOTHING_COVERED))
    society.foundation.set_seed(load_seed("category"))
    _keep_pointed(society)

    kept = society._adopted_rewrite("agent-1-mock", original, rewrite)

    assert kept == (rewrite if adopted else None)


class CommitteeProvider(CoverageProvider):
    """Answers each committee role by its system prompt, whatever the cast size."""

    def __init__(self, review: str, coverage: str | Exception = NOTHING_COVERED):
        super().__init__(coverage)
        self.by_role = {
            get_prompt("chair_system").content: "CONSENSUS REACHED",
            get_prompt("researcher_system").content: GROUP_SESSION_RESPONSES[1],
            get_prompt("scribe_system").content: GROUP_SESSION_RESPONSES[3],
            get_prompt("review_system").content: review,
        }

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        self.responses = [self.by_role.get(system_prompt or "", "ok")]
        return await super().generate(messages, system_prompt, max_tokens)


def _committee(tmp_path: Path, provider: CommitteeProvider) -> Society:
    society = _society(tmp_path, _category(), provider)
    society.use_working_groups = True
    society.n_working_groups = 1
    society.use_planning_panel = False
    return society


async def test_committee_reader_is_not_the_reviewer_whose_rewrite_was_adopted(
    tmp_path: Path,
):
    society = _committee(tmp_path, CommitteeProvider(MODIFY_WITHOUT_IMPORT))

    await society.run_generation(0)

    (artifact,) = society.library.get_verified()
    assert "[Modified by agent-0-mock]" in (artifact.notes or "")
    readers = [r.agent_id for r in society.ledger.records if r.outcome == "coverage"]
    assert readers == ["agent-1-mock"]


async def test_a_failed_read_does_not_lose_a_committee_artifact(tmp_path: Path):
    lost = RuntimeError("the server went away")
    society = _committee(tmp_path, CommitteeProvider("ok", lost))

    with pytest.raises(RuntimeError, match="the server went away"):
        await society.run_generation(0)

    assert len(society.library.get_verified()) == 1
    assert len(society.foundation.entries) == 1
    assert society.dependency_graph is not None
    assert society.dependency_graph.nodes["T1"].status is TaskStatus.DONE
