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
    for part in ("HomLift", "Cartesian", "Fibered"):
        assert f"Mathlib.CategoryTheory.FiberedCategory.{part}" in modules
    for name in ("Functor.IsStronglyCartesian", "Functor.IsFibered"):
        assert name in preamble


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
