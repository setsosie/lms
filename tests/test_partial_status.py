"""A statement covered in part stays open, and what covers it stays in the foundation.

A verified artifact that declares its tag's statement closes the tag only as
far as its coverage read says: every part covered closes it, some parts
missing leaves it partial, and no part covered closes nothing.
"""

from pathlib import Path

import pytest

from lms.artifacts import Artifact, ArtifactLibrary, ArtifactType, VerificationStatus
from lms.dependency import (
    PARTIAL_OFFER_CAP,
    DependencyGraph,
    DependencyNode,
    TaskStatus,
)
from lms.goals import Goal, StacksDefinition
from lms.providers.base import GenerationResponse, Message
from lms.run import print_partial_summary
from lms.society import Society
from tests.test_statement_coverage import (
    D4_READ,
    Q4_003T,
    CommitteeProvider,
    CoverageProvider,
    _category,
    _committee,
    _society,
)

AVAILABLE, IN_PROGRESS = TaskStatus.AVAILABLE, TaskStatus.IN_PROGRESS
ALL, NONE = "opening: covered\n(1): covered\n(2): covered", "garbled"
NOT_2 = "opening: covered\n(1): covered\n(2): missing"
NOTHING = "opening: missing\n(1): missing\n(2): missing"


def _graph() -> DependencyGraph:
    """A is a leaf that unlocks B; C is a leaf that unlocks more than A does."""
    graph = DependencyGraph()
    for tag, requires, unlocks in [
        ("A", [], ["B"]),
        ("B", ["A"], []),
        ("C", [], ["X", "Y"]),
    ]:
        graph.add_node(
            DependencyNode(
                tag=tag,
                name=tag,
                chapter=1,
                section="1.1",
                requires=requires,
                unlocks=unlocks,
            )
        )
    graph._recalculate_availability()
    return graph


def _offered(graph: DependencyGraph) -> list[str]:
    return [node.tag for node in graph.available_tasks()]


def test_partial_is_offered_first_and_releases_nothing():
    graph = _graph()

    graph.mark_partial("A", "a-1")

    assert _offered(graph) == ["A", "C"]
    assert graph.nodes["B"].status is TaskStatus.BLOCKED
    assert graph.progress() == 0.0


def test_partial_survives_an_attempt_that_adds_nothing():
    graph = _graph()
    graph.mark_partial("A", "a-1")

    graph.update_status("A", IN_PROGRESS)
    graph.update_status("A", AVAILABLE)

    assert graph.nodes["A"].status is TaskStatus.PARTIAL
    assert graph.nodes["A"].artifact_id == "a-1"


def test_partial_offer_cap(capsys: pytest.CaptureFixture[str]):
    graph = _graph()
    graph.mark_partial("A", "a-1")

    for _ in range(PARTIAL_OFFER_CAP):
        assert "A" in _offered(graph)
        graph.update_status("A", IN_PROGRESS)
        graph.update_status("A", AVAILABLE)

    assert _offered(graph) == ["C"]
    assert graph.nodes["A"].status is TaskStatus.PARTIAL
    assert f"A is no longer offered: {PARTIAL_OFFER_CAP} offers" in (
        capsys.readouterr().out
    )
    # An artifact that covers more starts the count again.
    graph.mark_partial("A", "a-2")
    assert _offered(graph) == ["A", "C"]


def test_partial_is_saved_with_the_graph_and_the_goal(tmp_path: Path):
    graph = _graph()
    graph.mark_partial("A", "a-1")
    graph.update_status("A", IN_PROGRESS)
    graph.update_status("A", AVAILABLE)
    graph.save(tmp_path / "graph.json")
    goal = Goal(name="g", description="d", source="s", definitions=[_category()])
    assert goal.mark_partial("T1", "Category-1", ["(2)"])
    goal.save(tmp_path / "goal.json")

    node = DependencyGraph.load(tmp_path / "graph.json").nodes["A"]
    (defn,) = Goal.load(tmp_path / "goal.json").definitions

    assert (node.status, node.partial_offers) == (TaskStatus.PARTIAL, 1)
    assert (defn.formalized, defn.partial, defn.missing) == (False, True, ["(2)"])
    rebuilt = DependencyGraph.from_goal(Goal.load(tmp_path / "goal.json"))
    assert rebuilt.nodes["T1"].status is TaskStatus.PARTIAL
    assert rebuilt.nodes["T1"].artifact_id == "Category-1"


def _in_progress(tmp_path: Path, statement: StacksDefinition) -> Society:
    """A society whose one statement has been assigned to a group."""
    society = _society(tmp_path, statement, CoverageProvider(NOTHING))
    assert society.goal is not None
    society.dependency_graph = DependencyGraph.from_goal(society.goal)
    society.dependency_graph.update_status(statement.tag, IN_PROGRESS)
    return society


def _artifact(
    name: str,
    body: str,
    coverage: dict[str, bool] | None,
    tag: str = "T1",
    generation: int = 0,
) -> Artifact:
    return Artifact(
        id=f"{name}-0000000a",
        type=ArtifactType.DEFINITION,
        natural_language=name,
        created_by="group-1",
        generation=generation,
        lean_code=f"structure {name} where\n  {body}",
        status=VerificationStatus.VERIFIED_LEAN,
        stacks_tag=tag,
        coverage=coverage,
    )


def _promoted(
    society: Society, name: str, body: str, coverage: dict[str, bool] | None
) -> Artifact:
    """A verified artifact as a run leaves it just before the closure decision."""
    artifact = _artifact(name, body, coverage)
    society.library.add(artifact)
    society._promote_to_foundation(artifact)
    return artifact


def _state(society: Society, tag: str = "T1"):
    assert society.goal is not None and society.dependency_graph is not None
    defn = next(d for d in society.goal.definitions if d.tag == tag)
    status = society.dependency_graph.nodes[tag].status
    return status, defn.formalized, defn.missing, defn.artifact_ids


def _read(covered: str) -> dict[str, bool]:
    """A coverage read of the Category statement: `"o1"` covers opening and (1)."""
    marks = {"opening": "o", "(1)": "1", "(2)": "2"}
    return {label: mark in covered for label, mark in marks.items()}


def test_003t_partial(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    society = _in_progress(tmp_path, StacksDefinition(**Q4_003T["statement"]))
    artifact = Artifact.from_dict(Q4_003T["artifact"])
    artifact.coverage = dict(D4_READ)
    society.library.add(artifact)

    society._close_or_partial("003T", artifact)

    assert _state(society, "003T") == (
        TaskStatus.PARTIAL,
        False,
        ["(1)"],
        [artifact.id],
    )
    assert society.goal is not None and society.goal.definitions[0].partial
    assert (
        "[goal] 003T partial: CategoryFibredInGroupoids covers opening, (2); "
        "missing (1)" in capsys.readouterr().out
    )


def test_no_part_covered_reopens(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    society = _in_progress(tmp_path, _category())
    artifact = _promoted(society, "CategoryDef", "base : Nat", _read(""))

    society._close_or_partial("T1", artifact)

    assert _state(society) == (AVAILABLE, False, [], [])
    assert society.foundation.holds(artifact.id)
    assert (
        "[goal] T1 not closed by CategoryDef: covers no part of the statement"
        in capsys.readouterr().out
    )


def test_unread_coverage_closes_as_before(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    society = _in_progress(tmp_path, _category())
    artifact = _promoted(society, "Category", "Obj : Type", None)

    society._close_or_partial("T1", artifact)

    assert _state(society) == (TaskStatus.DONE, True, [], [artifact.id])
    assert "[goal] T1 closed without a coverage read" in capsys.readouterr().out


def test_full_coverage_closes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    society = _in_progress(tmp_path, _category())
    artifact = _promoted(society, "Category", "Obj : Type", _read("o12"))

    society._close_or_partial("T1", artifact)

    assert _state(society) == (TaskStatus.DONE, True, [], [artifact.id])
    assert "without a coverage read" not in capsys.readouterr().out


def test_partial_then_done(tmp_path: Path):
    society = _in_progress(tmp_path, _category())
    first = _promoted(society, "Category", "Obj : Type", _read("o1"))
    society._close_or_partial("T1", first)
    second = _promoted(society, "CategoryWithHom", "Hom : Type", _read("o12"))

    society._close_or_partial("T1", second)

    assert _state(society) == (TaskStatus.DONE, True, [], [first.id, second.id])
    assert society.goal is not None and not society.goal.definitions[0].partial


def test_partial_narrows(tmp_path: Path):
    society = _in_progress(tmp_path, _category())
    first = _promoted(society, "Category", "Obj : Type", _read("o"))
    society._close_or_partial("T1", first)
    assert _state(society)[2] == ["(1)", "(2)"]
    # One that covers no more than what is there changes nothing.
    same = _promoted(society, "CategoryAgain", "Obj : Type", _read("1"))
    society._close_or_partial("T1", same)
    assert _state(society) == (
        TaskStatus.PARTIAL,
        False,
        ["(1)", "(2)"],
        [first.id],
    )

    better = _promoted(society, "CategoryWithHom", "Hom : Type", _read("o1"))
    society._close_or_partial("T1", better)

    assert _state(society) == (
        TaskStatus.PARTIAL,
        False,
        ["(2)"],
        [first.id, better.id],
    )
    assert society.dependency_graph is not None
    assert society.dependency_graph.nodes["T1"].artifact_id == better.id


def test_partial_withdraw(tmp_path: Path):
    society = _in_progress(tmp_path, _category())
    first = _promoted(society, "Category", "Obj : Type", _read("o1"))
    society._close_or_partial("T1", first)
    second = _promoted(society, "CategoryWithHom", "Hom : Type", _read("o12"))
    society._close_or_partial("T1", second)

    # The build rolls back the artifact that completed the statement.
    society.foundation.entries = [
        e for e in society.foundation.entries if e.artifact_id != second.id
    ]
    society._reopen_tags_without_foundation_work()
    assert _state(society) == (TaskStatus.PARTIAL, False, ["(2)"], [first.id])

    # Then the partial one: nothing backs the statement any more.
    society.foundation.entries = []
    society._reopen_tags_without_foundation_work()
    assert _state(society) == (AVAILABLE, False, [], [])
    assert society.goal is not None and not society.goal.definitions[0].partial


def test_a_withdrawal_leaves_a_seeded_statement_closed(tmp_path: Path):
    society = _society(tmp_path, _category(), CoverageProvider(NOTHING))
    assert society.goal is not None
    society.goal.mark_formalized("T1", "seed")
    society.dependency_graph = DependencyGraph.from_goal(society.goal)
    extra = _promoted(society, "Category", "Obj : Type", _read("o12"))
    society._close_or_partial("T1", extra)

    society.foundation.entries = []
    society._reopen_tags_without_foundation_work()

    assert _state(society) == (TaskStatus.DONE, True, [], ["seed"])


@pytest.mark.parametrize(
    ("read", "status", "formalized"),
    [
        (NOT_2, TaskStatus.PARTIAL, False),
        (NOTHING, AVAILABLE, False),
        (ALL, TaskStatus.DONE, True),
        (NONE, TaskStatus.DONE, True),
    ],
)
async def test_a_committee_run_closes_a_statement_as_far_as_it_was_covered(
    tmp_path: Path, read: str, status: TaskStatus, formalized: bool
):
    society = _committee(tmp_path, CommitteeProvider("ok", read))

    await society.run_generation(0)

    assert _state(society)[:2] == (status, formalized)
    assert len(society.foundation.entries) == 1


async def test_a_partial_statement_is_assigned_again(tmp_path: Path):
    society = _committee(tmp_path, CommitteeProvider("ok", NOT_2))
    await society.run_generation(0)

    # The next group writes the same declaration again, which covers no
    # more: the statement stays as the first artifact left it.
    await society.run_generation(1)

    (artifact,) = society.library.get_verified()
    assert _state(society) == (TaskStatus.PARTIAL, False, ["(2)"], [artifact.id])
    assert society.dependency_graph is not None
    assert society.dependency_graph.nodes["T1"].partial_offers == 1


async def test_a_flat_run_records_a_statement_covered_in_part(tmp_path: Path):
    from tests.test_statement_coverage import FLAT_RESPONSE, FlatProvider

    society = _society(tmp_path, _category(), FlatProvider(FLAT_RESPONSE, "ok", NOT_2))

    await society.run_generation(0)

    assert society.goal is not None
    (defn,) = society.goal.definitions
    assert (defn.formalized, defn.partial, defn.missing) == (False, True, ["(2)"])


class RecordingCommittee(CommitteeProvider):
    """Keeps every prompt it is sent, in order."""

    def __init__(self, coverage: str) -> None:
        super().__init__("ok", coverage)
        self.seen: list[str] = []

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        self.seen.append(messages[-1].content)
        return await super().generate(messages, system_prompt, max_tokens)


async def test_partial_brief(tmp_path: Path):
    provider = RecordingCommittee(NOT_2)
    society = _committee(tmp_path, provider)

    await society.run_generation(0)
    await society.run_generation(1)

    first, second = [p for p in provider.seen if "## Guidance from Planning" in p]
    assert "formalized in part" not in first
    guidance = second.split("## Guidance from Planning Panel")[1]
    brief = guidance.split("## Foundation Summary")[0]
    # What exists, by its declaration line in the foundation, and what it covers.
    assert "  structure Category where\n" in brief
    assert "It covers: opening, (1)." in brief
    # What is missing, with the statement's own words for it.
    assert "(2): morphisms." in brief
    # Build on it under a new name; the foundation refuses the old one.
    assert "Do not declare `Category` again" in brief
    assert "extends Category" in brief


def test_summary_lists_partial(capsys: pytest.CaptureFixture[str]):
    functor = StacksDefinition(
        tag="T2", section="1.2", name="Definition: Functor", content="A functor."
    )
    goal = Goal(
        name="g", description="d", source="s", definitions=[_category(), functor]
    )
    library = ArtifactLibrary()
    partial = _artifact("Category", "Obj : Type", _read("o1"))
    unread = _artifact("Functor", "obj : Type", None, tag="T2")
    library.add(partial)
    library.add(unread)
    goal.mark_partial("T1", partial.id, ["(2)"])
    goal.mark_formalized("T2", unread.id)

    print_partial_summary(goal, library)

    out = capsys.readouterr().out
    assert "T1 Category: covers opening, (1); missing (2)" in out
    assert "closed without a coverage read: 1" in out


def test_an_artifact_that_extends_a_partial_entry_counts_as_built_on(tmp_path: Path):
    society = _in_progress(tmp_path, _category())
    first = _promoted(society, "Category", "Obj : Type", _read("o1"))
    society._close_or_partial("T1", first)
    extension = _artifact("CategoryWithHom extends Category", "Hom : Type", None)
    extension.generation = 1

    society._settle_references(extension)

    assert extension.references == [first.id]
