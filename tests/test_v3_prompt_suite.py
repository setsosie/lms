"""The opt-in v3 prompt suite loads, validates, and fits the harness.

`prompts/v3_suite.json` holds rewritten prompts for a run that asks for them
with `--prompt-file`; nothing loads it by default. It leaves out the rewrites
that need inputs the harness does not produce: `planning_chair_system` v2.0
assumes a per-tag attempt tally in the chair's prompt, and `scribe_repair` is
not a prompt the harness has (a repair turn reuses `scribe_system`).
"""

from __future__ import annotations

import re
import string
from pathlib import Path

import pytest

from lms.agent import Agent, parse_artifact_blocks
from lms.prompts import (
    apply_prompt_overrides,
    clear_prompt_overrides,
    get_prompt,
    load_prompt_overrides,
)
from tests.test_committee_prompts import _committee_system_prompts

SUITE = Path(__file__).parent.parent / "prompts" / "v3_suite.json"

# Prompts the harness fills in with `str.format`. An override of one has to
# use exactly the base prompt's placeholders, or the call raises KeyError.
TEMPLATES = {"agent_user", "agent_user_goal", "review_user"}


@pytest.fixture(autouse=True)
def restore_prompts():
    clear_prompt_overrides()
    yield
    clear_prompt_overrides()


def _suite() -> dict[str, str]:
    return load_prompt_overrides(SUITE)


def _placeholders(text: str) -> set[str]:
    return {field for _, field, _, _ in string.Formatter().parse(text) if field}


def test_loads_and_applies_with_recorded_versions():
    suite = _suite()
    apply_prompt_overrides(suite, source=str(SUITE))

    assert set(suite) == {
        "agent_system_goal",
        "chair_system",
        "researcher_system",
        "scribe_system",
        "review_system",
    }
    for name, content in suite.items():
        assert get_prompt(name).content == content
        assert "+override." in get_prompt(name).version


def test_is_not_the_default():
    for name, content in _suite().items():
        assert get_prompt(name).content != content, name


def test_templates_keep_their_placeholders():
    suite = _suite()
    for name in set(suite) & TEMPLATES:
        assert _placeholders(suite[name]) == _placeholders(get_prompt(name).content)


def _artifact_template(text: str) -> str:
    match = re.search(r"<artifact>.*?</artifact>", text, re.DOTALL)
    assert match is not None
    return match.group(0).replace("type: definition|lemma|theorem", "type: theorem")


def test_artifact_templates_parse_when_echoed():
    suite = _suite()

    proposed, _ = Agent(id="a", provider=None)._parse_artifacts(  # type: ignore[arg-type]
        _artifact_template(suite["agent_system_goal"])
    )
    assert len(proposed) == 1

    (scribe,) = parse_artifact_blocks(_artifact_template(suite["scribe_system"]))
    assert scribe.name and scribe.lean and scribe.references == ["id-1", "id-2"]


def test_review_template_parses_when_echoed():
    template = re.search(r"<review>.*?</review>", _suite()["review_system"], re.DOTALL)
    assert template is not None
    echoed = template.group(0).replace(
        "decision: APPROVE|MODIFY|REJECT", "decision: REJECT"
    )

    result = Agent(id="a", provider=None)._parse_review(echoed)  # type: ignore[arg-type]

    assert result.decision == "REJECT"


def test_chair_still_signals_consensus():
    """The group ends its discussion on this exact phrase."""
    assert "CONSENSUS REACHED" in _suite()["chair_system"]


@pytest.mark.asyncio
async def test_committee_calls_send_the_suite():
    suite = _suite()
    apply_prompt_overrides(suite, source=str(SUITE))

    sent = await _committee_system_prompts()

    for name in ("chair_system", "researcher_system", "scribe_system"):
        assert suite[name] in sent
