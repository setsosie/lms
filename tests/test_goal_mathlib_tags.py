"""A goal names statements Mathlib provides and statements it withholds.

The scheduler offers tasks ranked by how many others they unlock. In track B
that put most groups on 02XK, which Mathlib has as
`Functor.IsStronglyCartesian`, and 0040, which verified 0 times in 147
attempts at seeds 5001-5006. A Mathlib tag starts done, so its dependents
open, and no progress figure counts it: the run can't earn it. A withheld tag
is never offered, and its dependents stay blocked.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lms.arms import statement_outcomes
from lms.config import ProviderConfig
from lms.dependency import DependencyGraph, TaskStatus
from lms.goals import Goal, StacksDefinition
from lms.run import goal_progress_lines, write_status
from lms.society import Society
from tests.test_society import MockProvider, StubLeanVerifier


def _goal(**fields: object) -> Goal:
    edges = {"A": [], "B": ["A"], "C": [], "D": ["C"]}
    definitions = [
        StacksDefinition(tag=t, section=str(i), name=t, content="c", requires=r)
        for i, (t, r) in enumerate(edges.items(), start=1)
    ]
    return Goal(
        name="g", description="d", source="s", definitions=definitions, **fields
    )  # type: ignore[arg-type]


def _offered(goal: Goal) -> list[str]:
    return [n.tag for n in DependencyGraph.from_goal(goal).available_tasks()]


def test_both_fields_survive_save_and_load(tmp_path: Path) -> None:
    path = tmp_path / "goal.json"
    _goal(mathlib_tags={"A": "Foo.bar"}, withheld_tags={"C": "never verifies"}).save(
        path
    )
    goal = Goal.load(path)
    assert goal.mathlib_tags == {"A": "Foo.bar"}
    assert goal.withheld_tags == {"C": "never verifies"}


def test_a_goal_without_them_offers_what_it_did() -> None:
    goal = _goal()
    assert (goal.mathlib_tags, goal.withheld_tags) == ({}, {})
    assert sorted(_offered(goal)) == ["A", "C"]


def test_a_mathlib_tag_starts_done_and_opens_its_dependents() -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"})
    assert goal.mark_mathlib() == ["A"]
    assert goal.definitions[0].formalized
    assert goal.definitions[0].artifact_ids == ["mathlib"]
    assert sorted(_offered(goal)) == ["B", "C"]


def test_a_withheld_tag_is_never_offered_and_its_dependents_stay_blocked() -> None:
    assert _offered(_goal(withheld_tags={"C": "never verifies"})) == ["A"]


@pytest.mark.parametrize(
    "fields",
    [
        {"mathlib_tags": {"Z": "Foo.bar"}},
        {"withheld_tags": {"Z": "never verifies"}},
        {"mathlib_tags": {"A": "Foo.bar"}, "withheld_tags": {"A": "never verifies"}},
    ],
    ids=["unknown-mathlib-tag", "unknown-withheld-tag", "named-in-both"],
)
def test_an_unknown_or_doubly_named_tag_is_refused(fields: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        _goal(**fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("seed", ["", "class Category (obj : Type u) where\n"])
async def test_a_run_starts_with_mathlib_tags_given_and_says_what_it_withholds(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], seed: str
) -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"}, withheld_tags={"C": "never verifies"})
    society = Society(
        n_agents=1,
        provider=MockProvider(ProviderConfig(api_key="k", model="m")),
        verifier=StubLeanVerifier(),
        goal=goal,
        foundation_path=tmp_path / "Foundation.lean",
        seed_source=seed,
    )
    society.dependency_graph = DependencyGraph.from_goal(goal)

    await society.reset_foundation()

    out = capsys.readouterr().out
    assert "Tags given by Mathlib (not earned): A" in out
    assert "Tags withheld, never offered: C (never verifies)" in out
    assert society.dependency_graph.nodes["A"].status is TaskStatus.DONE
    assert [n.tag for n in society.dependency_graph.available_tasks()] == ["B"]


def test_a_mathlib_tag_is_not_counted_as_closed_by_the_run(tmp_path: Path) -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"})
    goal.mark_mathlib()
    run = tmp_path / "run"
    run.mkdir()
    goal.save(run / "goal.json")
    verified_b = {"id": "b-1", "status": "verified_lean", "stacks_tag": "B"}
    (run / "artifacts.json").write_text(json.dumps({"artifacts": [verified_b]}))
    assert statement_outcomes(run) == {"tag:B": True}


def test_progress_leaves_mathlib_tags_out_of_both_counts() -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"})
    goal.mark_mathlib()
    assert goal.progress() == 0.0
    assert "Progress: 0%" in goal.header_context()
    goal.mark_formalized("B", "b-1")
    assert goal.progress() == pytest.approx(1 / 3)


def test_status_json_counts_only_what_the_run_can_earn(tmp_path: Path) -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"})
    goal.mark_mathlib()
    society = Society(
        n_agents=1,
        provider=MockProvider(ProviderConfig(api_key="k", model="m")),
        verifier=StubLeanVerifier(),
        goal=goal,
        foundation_path=tmp_path / "Foundation.lean",
    )
    write_status(tmp_path, society, 1, 10, goal=goal)
    status = json.loads((tmp_path / "status.json").read_text())["goal"]
    assert (status["formalized"], status["total"], status["progress"]) == (0, 3, "0%")


def test_track_b_gives_02xk_and_02xm_and_withholds_0040() -> None:
    goal = Goal.load(
        Path(__file__).resolve().parent.parent / "goals" / "stacks_kernel_track_b.json"
    )
    assert goal.mathlib_tags == {
        "02XK": "CategoryTheory.Functor.IsStronglyCartesian",
        "02XM": "CategoryTheory.Functor.IsFibered",
    }
    assert set(goal.withheld_tags) == {"0040"}
    goal.mark_mathlib()
    assert goal.progress() == 0.0
    graph = DependencyGraph.from_goal(goal)
    offered = {n.tag for n in graph.available_tasks()}
    assert not offered & {"02XK", "02XM", "0040", "02XQ", "0041"}
    assert "02XL" in offered, "02XK's dependent opens once Mathlib gives 02XK"
    assert "02XR" in offered, "02XM's dependent opens once Mathlib gives 02XM"


@pytest.mark.parametrize("field", ["mathlib_tags", "withheld_tags"])
def test_a_seeded_tag_cannot_also_be_given_or_withheld(field: str) -> None:
    with pytest.raises(ValueError, match=r"\['A'\]"):
        _goal(seeded_tags=["A"], **{field: {"A": "Foo.bar"}})


@pytest.mark.parametrize("bad", [None, ["A"], "A"])
@pytest.mark.parametrize("field", ["mathlib_tags", "withheld_tags"])
def test_a_tag_map_that_is_not_an_object_is_refused(
    tmp_path: Path, field: str, bad: object
) -> None:
    path = tmp_path / "goal.json"
    _goal().save(path)
    data = json.loads(path.read_text())
    data[field] = bad
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=field):
        Goal.load(path)


@pytest.mark.parametrize("bad", [None, "A", {"A": "Foo.bar"}])
def test_a_seeded_list_that_is_not_a_list_is_refused(
    tmp_path: Path, bad: object
) -> None:
    path = tmp_path / "goal.json"
    _goal().save(path)
    data = json.loads(path.read_text())
    data["seeded_tags"] = bad
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="seeded_tags"):
        Goal.load(path)


def test_the_end_of_run_listing_marks_mathlib_tags() -> None:
    goal = _goal(mathlib_tags={"A": "Foo.bar"})
    goal.mark_mathlib()
    goal.mark_formalized("B", "b-1")
    lines = goal_progress_lines(goal)
    assert lines[0] == "Progress: 33%"
    assert lines[1:] == [
        "  [MATHLIB] A: A",
        "  [DONE]    B: B",
        "  [    ]    C: C",
        "  [    ]    D: D",
    ]


def test_the_listing_of_a_goal_without_mathlib_tags_keeps_its_columns() -> None:
    goal = _goal()
    goal.mark_formalized("B", "b-1")
    assert goal_progress_lines(goal)[1:3] == ["  [    ] A: A", "  [DONE] B: B"]
