"""What the kernel goals tell agents to import and build on.

Committee groups read a goal's description and preamble on every turn, and
copy the Mathlib paths and names in them into code. A wildcard such as
`Foo.*` comes back as a guessed module (`Foo.Basic`) and a guessed namespace
(`open Foo`), and neither exists.
"""

import importlib.util
import json
import re
from pathlib import Path

import pytest

from lms.lean.imports import ModuleResolver, imported_modules
from lms.lean.real import RealLeanVerifier

REPO = Path(__file__).resolve().parent.parent
TRACKS = ("a", "b")


def _goal(track: str) -> dict:
    path = REPO / "goals" / f"stacks_kernel_track_{track}.json"
    return json.loads(path.read_text())


def _extractor():
    path = REPO / "scripts" / "goals" / "extract_stacks_goal.py"
    spec = importlib.util.spec_from_file_location("extract_stacks_goal", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _without_import_lines(text: str) -> str:
    return "\n".join(
        line for line in text.splitlines() if not line.lstrip().startswith("import ")
    )


@pytest.mark.parametrize("track", TRACKS)
def test_preamble_names_no_wildcard_module(track):
    goal = _goal(track)
    for field in ("preamble", "description"):
        assert not re.search(r"\w\.\*", goal[field]), f"track {track} {field}"


@pytest.mark.parametrize("track", TRACKS)
def test_goal_names_no_fibred_category_namespace(track):
    # Mathlib's fibred-category declarations live in `CategoryTheory.Functor`;
    # `FiberedCategory` is only a folder of modules, named on import lines.
    goal = _goal(track)
    for field in ("preamble", "description"):
        assert "CategoryTheory.FiberedCategory" not in _without_import_lines(
            goal[field]
        ), f"track {track} {field}"


def test_track_b_preamble_imports_the_fibred_category_api():
    preamble = _goal("b")["preamble"]
    modules = imported_modules(preamble)
    for part in ("HomLift", "Cartesian", "Fibered", "Fiber"):
        assert f"Mathlib.CategoryTheory.FiberedCategory.{part}" in modules


# What track B's preamble shows of each declaration, as Mathlib declares it at
# the pin (`fe3134f0`): `p` explicit, then `f` in the base and `φ` above it.
# In lms-26Q4-r02 the preamble named them without arguments' types, and 42% of
# artifacts called one bare (`IsFibered`, unresolved) or with the arguments in
# the wrong roles (`p.IsCartesian (p.map f)`).
TRACK_B_SIGNATURES = {
    "IsHomLift": "IsHomLift p f φ : Prop",
    "IsCartesian": "IsCartesian p f φ : Prop",
    "IsStronglyCartesian": "IsStronglyCartesian p f φ : Prop",
    "IsPreFibered": "IsPreFibered p : Prop",
    "IsFibered": "IsFibered p : Prop",
    "Fiber": "Fiber p S : Type _",
}

# One use of each signature above, elaborated after the preamble.
TRACK_B_USES = """
variable {𝒮 𝒳 : Type*} [Category 𝒮] [Category 𝒳] (p : 𝒳 ⥤ 𝒮)
  {R S : 𝒮} {a b : 𝒳} (f : R ⟶ S) (φ : a ⟶ b)

example : Prop := IsHomLift p f φ
example : Prop := p.IsHomLift f φ
example : Prop := IsCartesian p f φ
example : Prop := p.IsCartesian f φ
example : Prop := IsStronglyCartesian p f φ
example [IsCartesian p f φ] : IsHomLift p f φ := inferInstance
example [IsStronglyCartesian p f φ] : IsHomLift p f φ := inferInstance
example : Prop := IsPreFibered p
example : Prop := IsFibered p
example [IsFibered p] : IsPreFibered p := inferInstance
example : Type _ := Fiber p S
example (x : Fiber p S) : p.obj x.1 = S := x.2
"""


def test_track_b_preamble_opens_the_functor_namespace():
    # The declarations live in `CategoryTheory.Functor`: with it open, the bare
    # names the groups write resolve.
    lines = _goal("b")["preamble"].splitlines()
    assert "open CategoryTheory Functor" in lines


@pytest.mark.parametrize("name", sorted(TRACK_B_SIGNATURES))
def test_track_b_preamble_gives_each_declaration_its_signature(name):
    assert TRACK_B_SIGNATURES[name] in _goal("b")["preamble"]
    assert re.search(rf"\b{name}\b", TRACK_B_USES), f"{name} has no use to check"


@pytest.mark.lean
async def test_track_b_preamble_signatures_elaborate():
    resolver = ModuleResolver.for_project(REPO / "lean")
    if resolver is None:
        pytest.skip("no built Lean project with its packages here")
    preamble = _goal("b")["preamble"]
    if any(resolver.exists(m) is not True for m in imported_modules(preamble)):
        pytest.skip("Mathlib's fibred-category modules are not built here")
    verifier = RealLeanVerifier(
        timeout=RealLeanVerifier.RUN_TIMEOUT_S, project_dir=REPO / "lean"
    )
    result = await verifier.verify(preamble + "\n" + TRACK_B_USES)
    assert result.success, result.error


def test_track_a_preamble_has_no_fibred_category_example():
    assert "FiberedCategory" not in _goal("a")["preamble"]


def test_extractor_writes_the_preamble_and_description_the_goals_carry():
    extractor = _extractor()
    assert extractor.PREAMBLE_TRACK_A == _goal("a")["preamble"]
    assert extractor.PREAMBLE_TRACK_B == _goal("b")["preamble"]
    assert extractor.DESCRIPTION_TRACK_B == _goal("b")["description"]


@pytest.mark.lean
@pytest.mark.parametrize("track", TRACKS)
def test_preamble_modules_resolve(track):
    resolver = ModuleResolver.for_project(REPO / "lean")
    if resolver is None:
        pytest.skip("no built Lean project with its packages here")
    modules = imported_modules(_goal(track)["preamble"])
    assert modules, f"track {track} imports nothing"
    found = {module: resolver.exists(module) for module in modules}
    if all(exists is None for exists in found.values()):
        pytest.skip("Mathlib's packages are not built here")
    assert [module for module, exists in found.items() if exists is False] == []
