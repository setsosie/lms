"""One `<artifact>` parser for agents and working groups.

The two used to parse with different regexes, and each lost artifacts the
other kept:

- `Agent` needed every field in one fixed order and nothing after
  `references: [...]`, so an agent that echoed the prompt template's
  trailing comment, or wrote `notes` after `references`, produced no
  artifact at all.
- `WorkingGroup` ended `lean:` at the first column-0 `word:` line and
  needed the code to start on the line after `lean:`. When it missed, it
  fell back to the blackboard without saying so, and in a repair that
  meant re-submitting the draft that had just failed, or stopping because
  the "new" code equalled the old.
"""

from __future__ import annotations

import pytest

from lms.agent import Agent, parse_artifact_blocks
from lms.working_group import WorkingGroup, WorkingGroupConfig


def _agent_parse(text: str):
    proposed, _ = Agent(id="a", provider=None)._parse_artifacts(text)  # type: ignore[arg-type]
    return proposed


def _group() -> WorkingGroup:
    config = WorkingGroupConfig(
        group_id=1, task_tag="T1", task_name="Task", task_content="...", guidance=""
    )
    return WorkingGroup(config=config, provider=None)


TRAILING_COMMENT = """<artifact>
type: definition
name: Cone
description: a cone
lean: |
  structure Cone where
    apex : Nat
references: [artifact-id-1]  -- ALWAYS reference what you build on!
</artifact>"""

NOTES_AFTER_REFERENCES = """<artifact>
type: lemma
name: l
description: d
lean: |
  theorem l : True := trivial
references: [base-1]
notes: |
  tried simp first
</artifact>"""

# A column-0 `word:` line inside the code: valid Lean, not a field.
COLUMN_ZERO_WORD = """<artifact>
type: theorem
name: t
description: d
lean: |
theorem t (n : Nat) : n = n := by
  cases n with
  | zero => rfl
  | succ k => rfl
example: True := trivial
notes: done
references: []
</artifact>"""

CODE_ON_LEAN_LINE = """<artifact>
type: definition
name: F
stacks_tag: T1
description: d
lean: ```lean
def F : Nat := 1
```
references: []
</artifact>"""

# A structure field named like an artifact field, indented inside the code.
INDENTED_FIELD_NAMES = """<artifact>
type: definition
name: Named
description: d
lean: |
  structure Named where
    name : String
    type : Type
    description : String
references: []
</artifact>"""

STACKS_TAG_WITH_PROSE = """<artifact>
type: theorem
name: t
stacks_tag: 0013 (the category axioms)
description: d
lean: theorem t : True := trivial
references: []
</artifact>"""


class TestAgentParsing:
    def test_trailing_comment_after_references(self):
        (artifact,) = _agent_parse(TRAILING_COMMENT)
        assert artifact.references == ["artifact-id-1"]
        assert artifact.lean_code == "structure Cone where\n  apex : Nat"

    def test_fields_in_any_order(self):
        (artifact,) = _agent_parse(NOTES_AFTER_REFERENCES)
        assert artifact.references == ["base-1"]
        assert artifact.notes == "tried simp first"
        assert artifact.lean_code == "theorem l : True := trivial"

    def test_column_zero_word_line_stays_in_the_code(self):
        (artifact,) = _agent_parse(COLUMN_ZERO_WORD)
        assert artifact.lean_code is not None
        assert "example: True := trivial" in artifact.lean_code
        assert artifact.lean_code.startswith("theorem t")
        assert artifact.notes == "done"

    def test_code_on_the_lean_line(self):
        (artifact,) = _agent_parse(CODE_ON_LEAN_LINE)
        assert artifact.lean_code == "def F : Nat := 1"
        assert artifact.stacks_tag == "T1"

    def test_indented_field_names_inside_code_are_code(self):
        (artifact,) = _agent_parse(INDENTED_FIELD_NAMES)
        assert artifact.lean_code is not None
        assert "    description : String" not in artifact.lean_code  # dedented
        assert "  description : String" in artifact.lean_code
        assert artifact.natural_language == "d"

    def test_an_assignment_is_not_a_field(self):
        (artifact,) = _agent_parse(
            "<artifact>\ntype: definition\nname: inst\ndescription: d\n"
            'lean: |\ninstance : Named where\nname := "x"\nreferences: []\n'
            "</artifact>"
        )
        assert artifact.lean_code is not None
        assert 'name := "x"' in artifact.lean_code

    def test_prose_after_a_token_field(self):
        (artifact,) = _agent_parse(STACKS_TAG_WITH_PROSE)
        assert artifact.stacks_tag == "0013"

    def test_missing_references_line_still_yields_the_artifact(self):
        (artifact,) = _agent_parse(
            "<artifact>\ntype: lemma\nname: l\ndescription: d\n"
            "lean: theorem l : True := trivial\n</artifact>"
        )
        assert artifact.references == []
        assert artifact.lean_code == "theorem l : True := trivial"

    def test_every_block_is_parsed(self):
        assert len(_agent_parse(TRAILING_COMMENT + "\n" + NOTES_AFTER_REFERENCES)) == 2

    def test_a_block_without_type_or_name_is_not_an_artifact(self):
        assert _agent_parse("<artifact>\nlean: def x := 1\n</artifact>") == []

    def test_multiline_references_list(self):
        (artifact,) = _agent_parse(
            "<artifact>\ntype: lemma\nname: l\ndescription: d\n"
            "references: [\n  a-1,\n  'b-2'\n]\n</artifact>"
        )
        assert artifact.references == ["a-1", "b-2"]


class TestWorkingGroupParsing:
    def test_column_zero_word_line_stays_in_the_code(self):
        artifact = _group()._parse_artifact(COLUMN_ZERO_WORD)
        assert "example: True := trivial" in artifact["lean"]
        assert artifact["notes"] == "done"

    def test_code_on_the_lean_line_is_not_replaced_by_the_blackboard(self):
        group = _group()
        group.state.blackboard = "def stale : Nat := 0"
        artifact = group._parse_artifact(CODE_ON_LEAN_LINE)
        assert "def F : Nat := 1" in artifact["lean"]
        assert "stale" not in artifact["lean"]

    def test_trailing_comment_is_not_a_reference(self):
        artifact = _group()._parse_artifact(
            TRAILING_COMMENT.replace("[artifact-id-1]", "[]")
        )
        assert artifact["references"] == []

    def test_description_is_the_whole_field(self):
        artifact = _group()._parse_artifact(
            "<artifact>\ntype: definition\nname: X\ndescription: first line\n"
            "  and the second\nlean: |\n  def x := 1\n</artifact>"
        )
        assert artifact["description"].startswith("first line\n")
        assert artifact["description"].endswith("and the second")

    def test_capitalised_type_is_normalised(self):
        """`ArtifactType("Definition")` raises, which ended a whole generation."""
        artifact = _group()._parse_artifact(
            "<artifact>\ntype: Definition\nname: X\nlean: def x := 1\n</artifact>"
        )
        assert artifact["type"] == "definition"


class TestRepairNeverFallsBackToTheBlackboard:
    """A repair turn that parses to no code returns no code.

    The blackboard holds the discussion's draft, from before the failed
    verify. Handing it back as the "repair" either re-submits stale code
    or, when it equals what just failed, ends the repair loop.
    """

    @pytest.mark.asyncio
    async def test_unparseable_repair_returns_no_lean(self):
        from tests.test_working_group import MockProvider

        group = _group()
        group.provider = MockProvider(["I could not fix it."])
        group.state.blackboard = "def stale : Nat := 0"

        repaired = await group.repair("def broken :=", "error")

        assert repaired is not None
        assert "lean" not in repaired

    @pytest.mark.asyncio
    async def test_repair_with_code_on_the_lean_line_is_used(self):
        from tests.test_working_group import MockProvider

        group = _group()
        group.provider = MockProvider([CODE_ON_LEAN_LINE])
        group.state.blackboard = "def stale : Nat := 0"

        repaired = await group.repair("def broken :=", "error")

        assert repaired is not None
        assert "def F : Nat := 1" in repaired["lean"]

    def test_session_finalize_still_falls_back(self):
        group = _group()
        group.state.blackboard = "def x : Nat := 1"
        assert group._parse_artifact("no artifact here")["lean"] == "def x : Nat := 1"


class TestBlackboard:
    def test_takes_the_last_fence(self):
        group = _group()
        group._update_blackboard(
            "The draft has a bug here:\n```lean\ndef quoted := 0\n```\n"
            "Fixed version:\n```lean\ndef fixed := 1\n```"
        )
        assert group.state.blackboard == "def fixed := 1"

    def test_reads_lean4_fences(self):
        group = _group()
        group._update_blackboard("```lean4\ndef x := 1\n```")
        assert group.state.blackboard == "def x := 1"


def test_parser_returns_raw_lean_for_the_record():
    (fields,) = parse_artifact_blocks(
        "<artifact>\ntype: definition\nname: X\nlean: |\n  def x := 1\n</artifact>"
    )
    assert fields.lean == "|\n  def x := 1"


class TestShapesFromRecordedRuns:
    """Reply shapes seen in batch q1/q2's flat and iterative runs."""

    NOTES_AT_CODE_DEPTH = """<artifact>
type: definition
name: FiberObj
stacks_tag: 02XH
description: the fibre category
lean: |
  import LMS.Foundation
  open LMS.Foundation

  structure FiberObj (n : Nat) where
    x : Nat

  notes: |
  Built from LMS.Foundation primitives.
  references: [cat-1]
</artifact>"""

    def test_notes_written_at_the_code_s_depth_end_the_code(self):
        (fields,) = parse_artifact_blocks(self.NOTES_AT_CODE_DEPTH)
        assert fields.lean is not None and "notes" not in fields.lean
        assert fields.notes == "Built from LMS.Foundation primitives."
        assert fields.references == ["cat-1"]

    def test_lean_named_notes_with_a_space_stays_code(self):
        text = self.NOTES_AT_CODE_DEPTH.replace("  notes: |", "  notes : Nat := 1")
        (fields,) = parse_artifact_blocks(text)
        assert fields.lean is not None and "notes : Nat := 1" in fields.lean

    @pytest.mark.parametrize(
        "line,tag",
        [
            ("stacks_tag: 003Y, 02XH", "003Y"),
            ("stacks_tag: 02XH,02XK", "02XH"),
            ("stacks_tag: 02XN; 02XO", "02XN"),
            ("stacks_tag: 02XM", "02XM"),
        ],
    )
    def test_a_list_of_tags_gives_its_first(self, line: str, tag: str):
        text = self.NOTES_AT_CODE_DEPTH.replace("stacks_tag: 02XH", line)
        (fields,) = parse_artifact_blocks(text)
        assert fields.stacks_tag == tag
        assert _agent_parse(text)[0].stacks_tag == tag
