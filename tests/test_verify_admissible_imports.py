"""`Society._verify_admissible` on the two failures Lean reports without the fix.

In batch q5, 24% of failed artifacts imported a module the pinned Mathlib does
not have, and 15% used Mathlib's scoped category notation without
`open CategoryTheory`. The first is refused before Lean runs, the second gets a
line after Lean's own error. The project is a fake Lake tree (no Lean here).
"""

from __future__ import annotations

from pathlib import Path

from lms.config import ProviderConfig
from lms.goals import get_goal
from lms.lean.interface import LeanVerifier, VerificationResult, VerifierKind
from lms.lean.project import LeanProject
from lms.seed import load_seed
from lms.society import Society
from tests.test_gates_promotion import SilentProvider
from tests.test_lean_imports import USES_COMPOSITION, _project

LEAN_ERROR = "verify_x.lean:5:40: error: unexpected token '≫'; expected term"


class ProjectVerifier(LeanVerifier):
    """Fails every candidate as Lean would, and records which ones reached it."""

    verifier_kind: VerifierKind = "real"

    def __init__(self, project_dir: Path | None, *, success: bool = False) -> None:
        self.project = LeanProject(project_dir) if project_dir else None
        self.success = success
        self.calls: list[str] = []

    async def verify(self, code: str) -> VerificationResult:
        self.calls.append(code)
        if self.success:
            return self._result(success=True, code=code)
        return self._result(success=False, code=code, error=LEAN_ERROR)


def _society(tmp_path: Path, verifier: LeanVerifier, goal_name: str | None = None):
    return Society(
        n_agents=1,
        provider=SilentProvider(ProviderConfig(api_key="k", model="m")),
        verifier=verifier,
        foundation_path=tmp_path / "Foundation.lean",
        goal=get_goal(goal_name) if goal_name else None,
    )


# --- A module that doesn't exist ---------------------------------------------


async def test_a_missing_module_never_reaches_lean(tmp_path: Path) -> None:
    verifier = ProjectVerifier(_project(tmp_path))
    society = _society(tmp_path, verifier)

    result = await society._verify_admissible(
        "import Mathlib.Data.Equiv.Basic\n\ndef e : Nat := 1"
    )

    assert verifier.calls == []
    assert not result.success
    assert "`Mathlib.Data.Equiv.Basic` does not exist" in (result.error or "")
    assert "`Mathlib.Logic.Equiv.Basic`" in (result.error or "")
    assert result.verifier_kind == "real"


async def test_suggestions_follow_the_goals_import_policy(tmp_path: Path) -> None:
    """Phase 1 allows `Mathlib.Logic.Equiv.Defs` but not `.Basic`."""
    society = _society(
        tmp_path, ProjectVerifier(_project(tmp_path)), "stacks-ch4-phase1"
    )

    result = await society._verify_admissible(
        "import Mathlib.Logic.Equiv.Basics\n\ndef e : Nat := 1"
    )

    assert "`Mathlib.Logic.Equiv.Defs`" in (result.error or "")
    assert "`Mathlib.Logic.Equiv.Basic`" not in (result.error or "")


async def test_existing_modules_reach_lean(tmp_path: Path) -> None:
    verifier = ProjectVerifier(_project(tmp_path), success=True)
    society = _society(tmp_path, verifier)
    code = "import Mathlib.Logic.Equiv.Basic\nimport LMS.Foundation\n\ndef e : Nat := 1"

    result = await society._verify_admissible(code)

    assert verifier.calls == [code]
    assert result.success


async def test_an_unresolvable_project_leaves_every_import_to_lean(
    tmp_path: Path,
) -> None:
    empty = tmp_path / "no-packages"
    empty.mkdir()
    verifier = ProjectVerifier(empty)
    society = _society(tmp_path, verifier)

    await society._verify_admissible(
        "import Mathlib.Data.Equiv.Basic\ndef e : Nat := 1"
    )

    assert len(verifier.calls) == 1


async def test_a_verifier_without_a_project_is_not_checked(tmp_path: Path) -> None:
    verifier = ProjectVerifier(None)
    society = _society(tmp_path, verifier)

    await society._verify_admissible(
        "import Mathlib.Data.Equiv.Basic\ndef e : Nat := 1"
    )

    assert len(verifier.calls) == 1


# --- Scoped notation without `open CategoryTheory` ---------------------------


async def test_a_lean_failure_on_scoped_notation_names_the_open(
    tmp_path: Path,
) -> None:
    society = _society(tmp_path, ProjectVerifier(None), "stacks-kernel-track-b")

    result = await society._verify_admissible(USES_COMPOSITION)

    error = result.error or ""
    assert error.startswith(LEAN_ERROR + "\n"), "Lean's own error comes first, intact"
    assert "add `open CategoryTheory`" in error.splitlines()[-1]


async def test_no_hint_when_the_code_opens_the_namespace(tmp_path: Path) -> None:
    society = _society(tmp_path, ProjectVerifier(None))
    code = USES_COMPOSITION.replace(
        "\n\nvariable", "\n\nopen CategoryTheory\n\nvariable"
    )

    result = await society._verify_admissible(code)

    assert result.error == LEAN_ERROR


async def test_no_hint_on_success(tmp_path: Path) -> None:
    society = _society(tmp_path, ProjectVerifier(None, success=True))

    result = await society._verify_admissible(USES_COMPOSITION)

    assert result.success
    assert result.error is None


async def test_no_hint_where_the_goal_forbids_mathlibs_category_theory(
    tmp_path: Path,
) -> None:
    """In phase 1 the notation can only be the seed's; `CategoryTheory` names nothing."""
    society = _society(tmp_path, ProjectVerifier(None), "stacks-ch4-phase1")

    result = await society._verify_admissible(USES_COMPOSITION)

    assert result.error == LEAN_ERROR


async def test_no_hint_for_notation_the_seed_binds(tmp_path: Path) -> None:
    society = _society(tmp_path, ProjectVerifier(None))
    society.foundation.set_seed(load_seed())
    code = "import LMS.Foundation\n\ntheorem t : f ≫ 𝟙 _ = f := Category.comp_id f"

    result = await society._verify_admissible(code)

    assert result.error == LEAN_ERROR


async def test_no_hint_from_a_heuristic_verifier(tmp_path: Path) -> None:
    class Heuristic(ProjectVerifier):
        verifier_kind: VerifierKind = "mock"

    society = _society(tmp_path, Heuristic(None))

    result = await society._verify_admissible(USES_COMPOSITION)

    assert result.error == LEAN_ERROR
