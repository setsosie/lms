"""Committee prompts come from the registry (26Q4-HARN-12).

Committees used to run module constants in `lms/working_group.py` and
`lms/planning.py` while the registry held other text under the same names.
An override applied to the registry never reached a committee, and a run's
metadata recorded versions for text that never ran.

The hashes are of those constants as they ran at `1a9172e` (unchanged through
`4ba64ff`), taken before the move. The registry must hold exactly that text,
so moving it changed no committee's words.
"""

from __future__ import annotations

import hashlib

import pytest

from lms.dependency import DependencyGraph, DependencyNode, TaskStatus
from lms.planning import PlanningPanel
from lms.prompts import apply_prompt_overrides, clear_prompt_overrides, get_prompt
from lms.providers.base import GenerationResponse, TokenUsage
from lms.working_group import Role, WorkingGroup, WorkingGroupConfig

RUNNING_TEXT_SHA256 = {
    "chair_system": "0f8ac68cdea9adf656143be9917c7e9f17056e250f14a3f361311e6b2947a853",
    "researcher_system": (
        "17ffa7889847d95e0d828a8599a2e515782614de7071e0677c0dcaccf5676f8a"
    ),
    "scribe_system": "9ae0735b2f907470b35fa4079f1be418afd8bd9e7c4f94e38009caf47f3c6b33",
    "planning_chair_system": (
        "928807eb828532a2499b361d79e64d18630544e53def3fcaf20c56cda5e80b20"
    ),
    "planning_member_system": (
        "9f9990cb1c45521a5f88f89594f5604f7e5de22389c7f353d23cb1e46d7304f5"
    ),
}

PANEL_SCRIPT = [
    '<proposal><rationale>r</rationale><assignments><group id="1" task="T1" '
    'priority="1">guidance</group></assignments></proposal>',
    "<vote><decision>APPROVE</decision><comment>ok</comment></vote>",
]

GROUP_SCRIPT = [
    "Let's define it.",
    "```lean\ndef t : Nat := 1\n```",
    "CONSENSUS REACHED",
    "<artifact>\ntype: definition\nname: t\nstacks_tag: T1\ndescription: d\n"
    "lean: |\n  def t : Nat := 1\nreferences: []\n</artifact>",
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture(autouse=True)
def restore_prompts():
    """Every test starts and ends with the base prompts."""
    clear_prompt_overrides()
    yield
    clear_prompt_overrides()


class SystemPromptRecorder:
    """Provider that records the system prompt each call was sent with."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = responses
        self.system_prompts: list[str | None] = []

    async def generate(self, messages, system_prompt=None, max_tokens=None):
        self.system_prompts.append(system_prompt)
        content = self.responses[(len(self.system_prompts) - 1) % len(self.responses)]
        return GenerationResponse(
            content=content,
            usage=TokenUsage(input_tokens=10, output_tokens=5),
            provider="mock",
        )


async def _committee_system_prompts() -> list[str | None]:
    """The system prompts one panel session and one group session sent,
    including a scribe repair turn."""
    graph = DependencyGraph()
    graph.add_node(
        DependencyNode(
            tag="T1", name="Task", chapter=1, section="1.0", status=TaskStatus.AVAILABLE
        )
    )
    panel_provider = SystemPromptRecorder(PANEL_SCRIPT)
    await PlanningPanel(provider=panel_provider, graph=graph, n_groups=1).run_session(1)

    group_provider = SystemPromptRecorder(GROUP_SCRIPT)
    group = WorkingGroup(
        config=WorkingGroupConfig(
            group_id=1,
            task_tag="T1",
            task_name="Task",
            task_content="Define t.",
            guidance="",
            members_per_role={Role.CHAIR: 1, Role.SCRIBE: 1, Role.RESEARCHER: 1},
        ),
        provider=group_provider,
    )
    await group.run_session()
    await group.repair("def t : Nat := 1", "some error")
    return panel_provider.system_prompts + group_provider.system_prompts


def test_text_unchanged_from_running_constants():
    for name, digest in RUNNING_TEXT_SHA256.items():
        assert _sha256(get_prompt(name).content) == digest, name


@pytest.mark.asyncio
async def test_committee_calls_send_exactly_the_running_text():
    """Not only does the registry hold the text: every committee call sends it."""
    sent = await _committee_system_prompts()
    assert {_sha256(s or "") for s in sent} == set(RUNNING_TEXT_SHA256.values())


@pytest.mark.parametrize("name", ["chair_system", "researcher_system", "scribe_system"])
def test_text_that_ran_gets_a_new_version(name: str):
    """1.0.0 named text that never reached a model."""
    assert get_prompt(name).version != "1.0.0"


@pytest.mark.parametrize("name", list(RUNNING_TEXT_SHA256))
@pytest.mark.asyncio
async def test_override_reaches_committee_call(name: str):
    override = f"A bred {name} prompt."
    apply_prompt_overrides({name: override})

    sent = await _committee_system_prompts()

    assert override in sent


@pytest.mark.asyncio
async def test_clear_restores_base():
    apply_prompt_overrides({name: f"bred {name}" for name in RUNNING_TEXT_SHA256})
    clear_prompt_overrides()

    sent = await _committee_system_prompts()

    assert {_sha256(s or "") for s in sent} == set(RUNNING_TEXT_SHA256.values())
