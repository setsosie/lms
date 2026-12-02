"""Imports and opens read off a candidate before Lean runs and after it fails.

There is no Lean or Mathlib build here, so the project is a fake tree laid out
the way Lake lays one out: `lake-manifest.json`, the package checkouts under
`.lake/packages/`, and each package's `.olean`s under `.lake/build/lib/lean/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lms.lean.imports import (
    imported_modules,
    missing_import_error,
    scoped_notation_hint,
    strip_comments,
)
from lms.seed import load_seed

MATHLIB_SOURCES = (
    "Mathlib/Logic/Basic.lean",
    "Mathlib/Logic/Equiv/Basic.lean",
    "Mathlib/Logic/Equiv/Defs.lean",
    "Mathlib/CategoryTheory/Category/Basic.lean",
    "Mathlib/CategoryTheory/Functor/Basic.lean",
    "Mathlib/Tactic/Common.lean",
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("")


def _project(
    tmp_path: Path,
    *,
    sources: tuple[str, ...] = MATHLIB_SOURCES,
    build_lib: str | None = ".lake/build/lib/lean",
    manifest: bool = True,
) -> Path:
    """A Lake project depending on mathlib, built unless `build_lib` is None."""
    project = tmp_path / "lean"
    _touch(project / "LMS.lean")
    _touch(project / "LMS" / "Basic.lean")
    if manifest:
        (project / "lake-manifest.json").write_text(
            json.dumps(
                {
                    "version": "1.1.0",
                    "packagesDir": ".lake/packages",
                    "packages": [{"type": "git", "name": "mathlib", "subDir": None}],
                }
            )
        )
    mathlib = project / ".lake" / "packages" / "mathlib"
    _touch(mathlib / "Mathlib.lean")
    for source in sources:
        _touch(mathlib / source)
        if build_lib is not None:
            _touch(mathlib / build_lib / Path(source).with_suffix(".olean"))
    if build_lib is not None:
        _touch(mathlib / build_lib / "Mathlib.olean")
    return project


# --- What a candidate imports ------------------------------------------------


def test_every_module_on_a_line_is_read() -> None:
    """Lean 4 takes one module per `import`, but the second name is still there."""
    code = (
        "import Mathlib.Logic.Basic Mathlib.CategoryTheory.Yoneda\n\ndef x : Nat := 1"
    )
    assert imported_modules(code) == [
        "Mathlib.Logic.Basic",
        "Mathlib.CategoryTheory.Yoneda",
    ]


def test_comments_on_an_import_line_are_not_modules() -> None:
    code = (
        "import Mathlib.Logic.Basic -- Mathlib.Not.This\n"
        "import /- nor this -/ Mathlib.Tactic.Common\n"
    )
    assert imported_modules(code) == ["Mathlib.Logic.Basic", "Mathlib.Tactic.Common"]


def test_an_import_line_inside_a_block_comment_counts() -> None:
    """The verifier hoists it above its namespace wrapper, out of the comment."""
    code = "/-\nimport Mathlib.CategoryTheory.Yoneda\n-/\ndef x : Nat := 1"
    assert imported_modules(code) == ["Mathlib.CategoryTheory.Yoneda"]


def test_guillemets_around_a_plain_name_are_dropped() -> None:
    assert imported_modules("import «Mathlib».CategoryTheory.Yoneda") == [
        "Mathlib.CategoryTheory.Yoneda"
    ]


def test_nested_block_comments_are_stripped_whole() -> None:
    code = "a /- one /- two -/ still ≫ -/ b -- c ≫\nd"
    assert strip_comments(code) == "a  b \nd"


def test_a_double_dash_in_a_string_is_not_a_comment() -> None:
    assert strip_comments('notation "--" => f -- gone') == 'notation "--" => f '


# --- Whether an imported module exists --------------------------------------


def test_a_missing_mathlib_module_is_named_with_its_nearest_real_ones(
    tmp_path: Path,
) -> None:
    error = missing_import_error(
        "import Mathlib.Data.Equiv.Basic\n\ndef x : Nat := 1", _project(tmp_path)
    )
    assert error is not None
    assert "`Mathlib.Data.Equiv.Basic` does not exist" in error
    assert "`Mathlib.Logic.Equiv.Basic`" in error


def test_suggestions_are_only_modules_the_goal_permits(tmp_path: Path) -> None:
    error = missing_import_error(
        "import Mathlib.Data.Equiv.Basic",
        _project(tmp_path),
        permitted=lambda module: module != "Mathlib.Logic.Equiv.Basic",
    )
    assert error is not None
    assert "`Mathlib.Data.Equiv.Basic` does not exist" in error
    assert "`Mathlib.Logic.Equiv.Basic`" not in error


def test_every_missing_module_is_named(tmp_path: Path) -> None:
    code = (
        "import Mathlib.Logic.Basic\nimport Mathlib.Nope.One\nimport Mathlib.Nope.Two"
    )
    error = missing_import_error(code, _project(tmp_path))
    assert error is not None
    assert "`Mathlib.Nope.One`" in error
    assert "`Mathlib.Nope.Two`" in error
    assert "`Mathlib.Logic.Basic` does not exist" not in error


def test_a_directory_is_not_a_module(tmp_path: Path) -> None:
    error = missing_import_error(
        "import Mathlib.CategoryTheory.Functor", _project(tmp_path)
    )
    assert error is not None
    assert "`Mathlib.CategoryTheory.Functor.Basic`" in error


def test_existing_modules_pass(tmp_path: Path) -> None:
    code = (
        "import Mathlib\nimport Mathlib.Logic.Equiv.Defs\nimport Mathlib.Tactic.Common"
    )
    assert missing_import_error(code, _project(tmp_path)) is None


def test_a_source_without_an_olean_is_left_to_lean(tmp_path: Path) -> None:
    project = _project(tmp_path)
    _touch(project / ".lake/packages/mathlib/Mathlib/Unbuilt.lean")
    assert missing_import_error("import Mathlib.Unbuilt", project) is None


def test_an_olean_without_a_source_is_left_to_lean(tmp_path: Path) -> None:
    """A stale `.olean` of a module deleted upstream still loads."""
    project = _project(tmp_path)
    _touch(project / ".lake/packages/mathlib/.lake/build/lib/lean/Mathlib/Old.olean")
    assert missing_import_error("import Mathlib.Old", project) is None


def test_the_older_build_layout_is_searched(tmp_path: Path) -> None:
    project = _project(tmp_path, build_lib=".lake/build/lib")
    _touch(project / ".lake/packages/mathlib/.lake/build/lib/Mathlib/Built.olean")
    assert missing_import_error("import Mathlib.Built", project) is None
    assert missing_import_error("import Mathlib.Absent", project) is not None


def test_an_unknown_build_layout_skips_the_check(tmp_path: Path) -> None:
    project = _project(tmp_path, build_lib=".lake/build/elsewhere")
    assert missing_import_error("import Mathlib.Absent", project) is None


def test_an_unbuilt_package_is_judged_by_its_sources(tmp_path: Path) -> None:
    project = _project(tmp_path, build_lib=None)
    assert missing_import_error("import Mathlib.Logic.Basic", project) is None
    assert missing_import_error("import Mathlib.Absent", project) is not None


def test_lean_path_is_searched(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project = _project(tmp_path)
    extra = tmp_path / "extra"
    _touch(extra / "Mathlib" / "Elsewhere.olean")
    monkeypatch.setenv("LEAN_PATH", str(extra))
    assert missing_import_error("import Mathlib.Elsewhere", project) is None


def test_the_projects_own_modules_are_never_judged(tmp_path: Path) -> None:
    """The run writes and builds `LMS.Foundation` itself, possibly just now."""
    project = _project(tmp_path)
    assert missing_import_error("import LMS.Foundation", project) is None
    assert missing_import_error("import LMS.Nothing.Here", project) is None


def test_roots_no_package_holds_are_left_to_lean(tmp_path: Path) -> None:
    code = "import Lean.Elab.Command\nimport Std.Data.HashMap\nimport Mystery.Module"
    assert missing_import_error(code, _project(tmp_path)) is None


def test_a_name_that_is_not_a_plain_module_is_left_to_lean(tmp_path: Path) -> None:
    assert missing_import_error("import Mathlib.Logic.", _project(tmp_path)) is None


def test_without_a_manifest_nothing_is_judged(tmp_path: Path) -> None:
    project = _project(tmp_path, manifest=False)
    assert missing_import_error("import Mathlib.Absent", project) is None


def test_without_the_package_checkout_nothing_is_judged(tmp_path: Path) -> None:
    project = tmp_path / "bare"
    project.mkdir()
    (project / "lake-manifest.json").write_text(
        json.dumps({"packages": [{"type": "git", "name": "mathlib"}]})
    )
    assert missing_import_error("import Mathlib.Absent", project) is None


def test_a_path_package_is_searched(tmp_path: Path) -> None:
    project = tmp_path / "lean"
    project.mkdir()
    (project / "lake-manifest.json").write_text(
        json.dumps({"packages": [{"type": "path", "name": "mathlib", "dir": "../ml"}]})
    )
    _touch(tmp_path / "ml" / "Mathlib.lean")
    _touch(tmp_path / "ml" / "Mathlib" / "Here.lean")
    assert missing_import_error("import Mathlib.Here", project) is None
    assert missing_import_error("import Mathlib.Gone", project) is not None


# --- The `open CategoryTheory` hint ------------------------------------------

USES_COMPOSITION = (
    "import Mathlib.CategoryTheory.Functor.Basic\n\n"
    "variable {C : Type u} [Category.{v} C]\n\n"
    "theorem t {X Y Z : C} (f : X ⟶ Y) (g : Y ⟶ Z) : f ≫ g = f ≫ g := rfl\n"
)


def test_scoped_notation_without_the_open_gets_a_hint() -> None:
    hint = scoped_notation_hint(USES_COMPOSITION)
    assert hint is not None
    assert "`≫`" in hint
    assert "open CategoryTheory" in hint
    assert "\n" not in hint


def test_every_scoped_symbol_used_is_named() -> None:
    hint = scoped_notation_hint("def F : C ⥤ D := 𝟙 _ ≫ 𝟙 _")
    assert hint is not None
    assert "`⥤`, `≫`, `𝟙` are" in hint


def test_the_global_arrow_alone_gets_no_hint() -> None:
    """Mathlib declares `⟶` (`Quiver.Hom`) globally; no `open` is missing."""
    assert scoped_notation_hint("def h (X Y : C) : Type v := X ⟶ Y") is None


@pytest.mark.parametrize(
    "opening",
    [
        "open CategoryTheory",
        "open scoped CategoryTheory",
        "open Function CategoryTheory",
        "open CategoryTheory in",
        "open\n  CategoryTheory",
        "namespace CategoryTheory",
        "namespace CategoryTheory.Functor",
    ],
)
def test_any_open_of_the_namespace_means_no_hint(opening: str) -> None:
    code = USES_COMPOSITION.replace("\n\nvariable", f"\n\n{opening}\n\nvariable")
    assert scoped_notation_hint(code) is None


def test_notation_in_a_comment_only_gets_no_hint() -> None:
    code = "-- f ≫ g\n/- 𝟙 X, F ⥤ G -/\ndef x : Nat := 1"
    assert scoped_notation_hint(code) is None


def test_notation_the_code_declares_itself_gets_no_hint() -> None:
    code = 'infixr:80 " ≫ " => comp\n\ntheorem t : f ≫ g = f ≫ g := rfl'
    assert scoped_notation_hint(code) is None


def test_the_seeds_notation_is_in_reach_through_the_foundation() -> None:
    """The shipped seed binds its own `≫` and `𝟙`, active in the verifier's namespace."""
    code = "import LMS.Foundation\n\ntheorem t : f ≫ 𝟙 _ = f := Category.comp_id f"
    assert scoped_notation_hint(code, foundation_source=load_seed()) is None
    # Without importing the foundation, the seed's notation isn't there.
    assert scoped_notation_hint(code.replace("import LMS.Foundation", "")) is not None


def test_no_hint_where_mathlibs_category_theory_cannot_be_imported() -> None:
    assert (
        scoped_notation_hint(USES_COMPOSITION, category_theory_importable=False) is None
    )
