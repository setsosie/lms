"""A statement splits into labelled parts, and a coverage reply is read per part.

The parts are the text before the first top-level ``enumerate`` and one per
top-level ``\\item``. A reply that does not answer every part exactly once,
with ``covered`` or ``missing``, is not read: it is never turned into a guess.
"""

import json
from pathlib import Path

import pytest

from lms.coverage import parse_coverage_reply, statement_parts

TRACK_B = Path(__file__).parent.parent / "goals" / "stacks_kernel_track_b.json"
LABELS = ["opening", "(1)", "(2)"]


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
