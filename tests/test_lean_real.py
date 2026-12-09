"""Tests for real LEAN 4 verifier."""

import shutil
import subprocess
from pathlib import Path

import pytest

from lms.artifacts import Artifact, ArtifactType, VerificationStatus
from lms.foundation import FoundationFile
from lms.lean.real import RealLeanVerifier
from lms.novelty.mathlib_search import ExactProbeBackend, StageOutcome
from tests._lean_env import LEAN_MISSING, LEAN_MISSING_REASON


# Skip all tests if LEAN is not installed
pytestmark = [
    pytest.mark.lean,
    pytest.mark.skipif(LEAN_MISSING, reason=LEAN_MISSING_REASON),
]


class TestRealLeanVerifier:
    """Tests for RealLeanVerifier using actual LEAN 4."""

    def test_initialization(self):
        """RealLeanVerifier can be instantiated."""
        verifier = RealLeanVerifier()
        assert verifier is not None

    @pytest.mark.asyncio
    async def test_verify_valid_theorem(self):
        """Verifier accepts valid theorem."""
        verifier = RealLeanVerifier()
        code = "theorem test : True := trivial"
        result = await verifier.verify(code)
        assert result.success is True
        assert result.error is None

    @pytest.mark.asyncio
    async def test_verify_valid_arithmetic(self):
        """Verifier accepts valid arithmetic theorem."""
        verifier = RealLeanVerifier()
        # Note: 'lemma' requires Mathlib; use 'theorem' in base LEAN 4
        code = "theorem test_arith : 1 + 1 = 2 := rfl"
        result = await verifier.verify(code)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_verify_valid_def(self):
        """Verifier accepts valid definition."""
        verifier = RealLeanVerifier()
        code = "def double (n : Nat) : Nat := n + n"
        result = await verifier.verify(code)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_verify_type_error(self):
        """Verifier rejects type errors."""
        verifier = RealLeanVerifier()
        code = "theorem broken : False := trivial"
        result = await verifier.verify(code)
        assert result.success is False
        assert "type" in result.error.lower() or "mismatch" in result.error.lower()

    @pytest.mark.asyncio
    async def test_verify_syntax_error(self):
        """Verifier rejects syntax errors."""
        verifier = RealLeanVerifier()
        code = "theorem incomplete : True :="
        result = await verifier.verify(code)
        assert result.success is False

    @pytest.mark.asyncio
    async def test_verify_sorry_fails(self):
        """Verifier rejects proofs with sorry."""
        verifier = RealLeanVerifier()
        code = "theorem incomplete : True := sorry"
        result = await verifier.verify(code)
        # sorry compiles but we should detect and reject it
        assert result.success is False
        assert "sorry" in result.error.lower()

    @pytest.mark.asyncio
    async def test_verify_empty_code_fails(self):
        """Verifier rejects empty code."""
        verifier = RealLeanVerifier()
        result = await verifier.verify("")
        assert result.success is False

    @pytest.mark.asyncio
    async def test_verify_multiple_declarations(self):
        """Verifier handles multiple declarations."""
        verifier = RealLeanVerifier()
        code = """
def add_one (n : Nat) : Nat := n + 1

theorem add_one_succ (n : Nat) : add_one n = n + 1 := rfl
"""
        result = await verifier.verify(code)
        assert result.success is True

    @pytest.mark.asyncio
    async def test_verify_result_includes_code(self):
        """Verification result includes original code."""
        verifier = RealLeanVerifier()
        code = "theorem test : True := trivial"
        result = await verifier.verify(code)
        assert result.code == code

    @pytest.mark.asyncio
    async def test_verify_with_mathlib_import_note(self):
        """Verifier handles code that might need imports gracefully."""
        verifier = RealLeanVerifier()
        # This uses Nat which is built-in, should work
        code = "theorem nat_zero : (0 : Nat) = 0 := rfl"
        result = await verifier.verify(code)
        assert result.success is True


class TestFoundationUniverses:
    """The saved foundation compiles when artifacts bind their own universes."""

    @staticmethod
    def _foundation(tmp_path: Path, *codes: str) -> FoundationFile:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        for number, code in enumerate(codes):
            foundation.add_artifact(
                Artifact(
                    id=f"artifact-{number}",
                    type=ArtifactType.DEFINITION,
                    natural_language="test",
                    lean_code=code,
                    created_by="agent-0",
                    generation=0,
                    status=VerificationStatus.VERIFIED_LEAN,
                )
            )
        return foundation

    @staticmethod
    def _errors(foundation: FoundationFile) -> str:
        """Compile the saved file; the header's library imports need no toolchain build."""
        foundation.save()
        kept = [
            line
            for line in foundation.path.read_text().splitlines()
            if not line.startswith("import ")
        ]
        foundation.path.write_text("\n".join(kept) + "\n")
        proc = subprocess.run(
            ["lean", str(foundation.path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return proc.stdout + proc.stderr if proc.returncode else ""

    def test_an_exotic_universe_line_compiles(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "universe u₁ u₂\n\ndef pairUp (A : Type u₁) (B : Type u₂) : Type (max u₁ u₂) := A × B",
        )
        assert self._errors(foundation) == ""

    def test_two_artifacts_can_bind_the_same_name(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "universe u₁\n\ndef first (A : Type u₁) : A → A := fun a => a",
            "universe u₁\n\ndef second (A : Type u₁) : A → A := fun a => a",
        )
        assert self._errors(foundation) == ""

    def test_the_merge_keeps_what_verified_alone(self, tmp_path: Path) -> None:
        """`tag.{0, 1}` means different types if the levels change order. `Nat` fits
        only the first parameter as declared, so a reordering fails here."""
        foundation = self._foundation(
            tmp_path,
            "universe v₁ u₁\n\n"
            "def tag (α : Type v₁) (β : Type u₁) : Type (max v₁ u₁) := α × β\n\n"
            "abbrev tagAt := tag.{0, 1}\n\n"
            "def check : Type 1 := tagAt Nat (ULift Nat)",
        )
        assert self._errors(foundation) == ""

    def test_explicit_levels_on_its_own_class_still_apply(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "universe v₁ u₁\n\n"
            "class Cat (C : Type u₁) where\n  Hom : C → C → Type v₁\n\n"
            "def homOf (C : Type u₁) [Cat.{v₁, u₁} C] (a b : C) : Type v₁ := Cat.Hom a b",
        )
        assert self._errors(foundation) == ""

    def test_a_scoped_universe_line_compiles(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "def good : Nat := 1",
            "universe u in\ndef foo (A : Type u) : A → A := fun a => a",
            "universe u₁ in\ndef bar (A : Type u₁) : A → A := fun a => a",
            "def alsoGood : Nat := 2",
        )
        assert self._errors(foundation) == ""

    def test_header_and_own_names_compile_together(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "universe u u₁\n\ndef f (A : Type u) (B : Type u₁) : Type (max u u₁) := A × B",
        )
        assert self._errors(foundation) == ""

    def test_a_name_the_seed_binds_compiles(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.set_seed("universe u₁\n\ndef seeded (A : Type u₁) : Type u₁ := A")
        foundation.add_artifact(
            Artifact(
                id="artifact-0",
                type=ArtifactType.DEFINITION,
                natural_language="test",
                lean_code="universe u₁\n\ndef mine (A : Type u₁) : A → A := fun a => a",
                created_by="agent-0",
                generation=0,
                status=VerificationStatus.VERIFIED_LEAN,
            )
        )
        assert self._errors(foundation) == ""

    def test_a_comment_binds_nothing_when_compiled(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "/-- A note.\nuniverse of discourse\n-/\ndef noted : Nat := 1",
            "universe u₁ -- a level\n\ndef f (A : Type u₁) : A → A := fun a => a",
        )
        assert self._errors(foundation) == ""

    def test_a_later_artifact_can_name_the_level_itself(self, tmp_path: Path) -> None:
        foundation = self._foundation(
            tmp_path,
            "universe u₁\n\ndef first (A : Type u₁) : A → A := fun a => a",
            "def second.{u₁} (A : Type u₁) : A → A := fun a => a",
        )
        assert self._errors(foundation) == ""


class TestExactProbeContext:
    """A probe sees what the statement's own context gives it, and no more.

    Core Lean has `exact?` and these goals need nothing from the library, so the
    probes run without their import. A wrong close here reads as a false N0.
    """

    @staticmethod
    def run_probe(tmp_path, statement: str) -> StageOutcome:
        source = ExactProbeBackend.probe_source(statement)
        assert source is not None
        path = tmp_path / "probe.lean"
        path.write_text(source.replace("import Mathlib\n", ""))
        proc = subprocess.run(
            [shutil.which("lean") or "lean", "-DautoImplicit=false", str(path)],
            capture_output=True,
            text=True,
            cwd=tmp_path,
            timeout=120,
        )
        return ExactProbeBackend.read_output(proc.stdout + proc.stderr)

    def test_it_cannot_use_a_variable_the_statement_leaves_out(self, tmp_path):
        outcome = self.run_probe(
            tmp_path, "variable (p : Prop) (h : p)\n\ntheorem t : p := sorry\n"
        )
        assert outcome.available is True
        assert outcome.closed_by is None

    def test_it_can_use_a_variable_the_statement_includes(self, tmp_path):
        outcome = self.run_probe(
            tmp_path,
            "variable (p : Prop) (h : p)\ninclude h\n\ntheorem t : p := sorry\n",
        )
        assert outcome.closed_by is not None

    def test_it_cannot_close_a_goal_by_calling_itself(self, tmp_path):
        outcome = self.run_probe(tmp_path, "theorem t (n : Nat) : n = n + 1 := sorry\n")
        assert outcome.available is True
        assert outcome.closed_by is None

    def test_a_statement_of_data_type_cannot_read_as_closed(self, tmp_path):
        # `exact n` would show only that some term exists, not that this one does.
        outcome = self.run_probe(tmp_path, "theorem t (n : Nat) : Nat := sorry\n")
        assert outcome.available is False
        assert outcome.closed_by is None

    def test_another_commands_close_is_not_the_probes(self, tmp_path):
        outcome = self.run_probe(
            tmp_path,
            "open Nat in #check (by exact? : 1 = 1)\n\n"
            "theorem foo : ∀ n : Nat, n = 0 := sorry\n",
        )
        assert outcome.available is False
        assert outcome.closed_by is None

    def test_an_explicit_universe_list_elaborates(self, tmp_path):
        outcome = self.run_probe(
            tmp_path, "theorem t.{u} (α : Type u) (a : α) : a = a := sorry\n"
        )
        assert outcome.closed_by is not None

    def test_scopes_closed_before_the_statement_still_parse(self, tmp_path):
        outcome = self.run_probe(
            tmp_path,
            "noncomputable section\nend\n\nsection A\nend A\n\n"
            "theorem t : True := sorry\n",
        )
        assert outcome.available is True
        assert outcome.closed_by is not None


class TestFoundationCollisions:
    """What the merge writes compiles, and doesn't rebind what verified."""

    @staticmethod
    def _compile(tmp_path: Path, *codes: str) -> tuple[FoundationFile, str]:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        for number, code in enumerate(codes):
            foundation.add_artifact(
                Artifact(
                    id=f"artifact-{number}",
                    type=ArtifactType.DEFINITION,
                    natural_language="test",
                    lean_code=code,
                    created_by="agent-0",
                    generation=0,
                    status=VerificationStatus.VERIFIED_LEAN,
                )
            )
        foundation.save()
        kept = [
            line
            for line in foundation.path.read_text().splitlines()
            if not line.startswith("import ")
        ]
        foundation.path.write_text("\n".join(kept) + "\n")
        proc = subprocess.run(
            ["lean", str(foundation.path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return foundation, proc.stdout + proc.stderr if proc.returncode else ""

    def test_a_modified_collision_lands_nothing(self, tmp_path: Path) -> None:
        foundation, errors = self._compile(
            tmp_path,
            "def rep : Nat := 1",
            "@[reducible] def rep : Nat := 2\n\ntheorem two : rep = 2 := rfl",
        )
        assert errors == ""
        assert "two" not in foundation._definition_names

    def test_primed_names_compile_together(self, tmp_path: Path) -> None:
        foundation, errors = self._compile(
            tmp_path,
            "def f : Nat := 1\n\ndef f' : Nat := 2\n\ntheorem t : f' = 2 := rfl",
        )
        assert errors == ""
        assert [e.name for e in foundation.entries] == ["f", "f'", "t"]

    def test_a_restated_notation_leaves_the_file_compiling(
        self, tmp_path: Path
    ) -> None:
        """A repeated `notation` would make later uses ambiguous with no build failing."""
        foundation, errors = self._compile(
            tmp_path,
            'def foo : Nat := 1\n\nnotation "FOO" => foo',
            'def foo : Nat := 1\n\nnotation "FOO" => foo\n\ndef bar : Nat := FOO',
            "def baz : Nat := FOO",
        )
        assert errors == ""
        assert foundation.path.read_text().count('notation "FOO"') == 1
        assert "baz" in foundation._definition_names

    def test_a_universe_line_with_a_comment_compiles(self, tmp_path: Path) -> None:
        _, errors = self._compile(
            tmp_path,
            "def g : Nat := 1\n\nuniverse u -- objects live in Type u\n\n"
            "def h : Type u := PUnit",
        )
        assert errors == ""

    def test_a_different_instance_refuses_the_artifact(self, tmp_path: Path) -> None:
        """`b.n` is 1 alone. If `b` landed on the first instance, it would be 0, and
        this theorem would fail."""
        foundation, errors = self._compile(
            tmp_path,
            "structure Foo where\n  n : Nat\n\ninstance : Inhabited Foo := ⟨⟨0⟩⟩",
            "structure Foo where\n  n : Nat\n\ninstance : Inhabited Foo := ⟨⟨1⟩⟩\n\n"
            "def b : Foo := default\n\ntheorem b_n : b.n = 1 := rfl",
        )
        assert errors == ""
        assert "b_n" not in foundation._definition_names

    def test_a_scoped_universe_line_keeps_its_declaration(self, tmp_path: Path) -> None:
        foundation, errors = self._compile(
            tmp_path, "universe u₁ in def foo : Type u₁ := PUnit"
        )
        assert errors == ""
        assert foundation.path.read_text().count("def foo") == 1

    def test_an_attributed_declaration_keeps_its_attribute(
        self, tmp_path: Path
    ) -> None:
        """Dropped before it was an entry, which took the declaration with it."""
        _, errors = self._compile(
            tmp_path,
            "@[reducible] def rep : Nat := 1\n\ntheorem one : rep = 1 := rfl",
        )
        assert errors == ""


class TestFoundationPreamble:
    """An artifact's `open` and `variable` lines compile with its entries.

    Core-Lean stand-ins for batch q3's track B, where every verified artifact
    lost `open CategoryTheory` and 12 lost their `variable` binders, so the
    merged module failed and each was rolled back.
    """

    _compile = staticmethod(TestFoundationCollisions._compile)

    def test_variable_binders_reach_the_merged_module(self, tmp_path: Path) -> None:
        foundation, errors = self._compile(
            tmp_path,
            "variable {α : Type} (x : α)\n\ndef pick : α := x\n\n"
            "theorem pick_eq : pick x = x := rfl",
        )
        assert errors == ""
        assert {"pick", "pick_eq"} <= foundation._definition_names

    def test_an_open_reaches_the_merged_module(self, tmp_path: Path) -> None:
        _, errors = self._compile(
            tmp_path, "open Nat\n\ndef two : Nat := succ (succ zero)"
        )
        assert errors == ""

    def test_two_artifacts_reusing_a_variable_name_compile_together(
        self, tmp_path: Path
    ) -> None:
        _, errors = self._compile(
            tmp_path,
            "variable (n : Nat)\n\ndef addN (m : Nat) : Nat := n + m",
            "variable (n : String)\n\ndef lenN : Nat := n.length",
            'def useBoth : Nat := addN 1 2 + lenN "ab"',
        )
        assert errors == ""

    def test_named_and_unclosed_sections_compile(self, tmp_path: Path) -> None:
        _, errors = self._compile(
            tmp_path,
            "namespace Outer\nsection Inner\nvariable (k : Nat)\n\n"
            "def addK (m : Nat) : Nat := k + m\n\nend Inner\nend Outer",
            "noncomputable section\n\nopen Nat\n\ndef three : Nat := succ 2",
        )
        assert errors == ""


class TestMergedMeaning:
    """An artifact means in the merged module what it meant when it verified alone.

    Each fixture is built so that the meaning it lost would fail the build: a
    changed meaning that still compiles is what these cases do in a real run.
    """

    _compile = staticmethod(TestFoundationCollisions._compile)

    def test_header_names_keep_the_order_they_verified_in(self, tmp_path: Path) -> None:
        """Alone, the verifier binds `w` and then the artifact's `v u`, so `tag.{0, 1}`
        puts `α` in `Type`. Bound `u v w` by the header, `α` moves to `Type 1`."""
        _, errors = self._compile(
            tmp_path,
            "universe v u\n\n"
            "def tag (α : Type v) (β : Type u) : Type (max v u) := α × β\n\n"
            "abbrev tagAt := tag.{0, 1}\n\n"
            "def check : Type 1 := tagAt Nat (ULift Nat)",
        )
        assert errors == ""

    def test_explicit_levels_on_a_class_keep_their_order(self, tmp_path: Path) -> None:
        _, errors = self._compile(
            tmp_path,
            "universe v u\n\n"
            "class Cat (C : Type u) where\n  Hom : C → C → Type v\n\n"
            "def homOf (C : Type u) [Cat.{v, u} C] (a b : C) : Type v := Cat.Hom a b",
        )
        assert errors == ""

    def test_a_scoped_line_does_not_reorder_a_later_one(self, tmp_path: Path) -> None:
        """`universe u in` binds `u` for one command. The later `universe v u` is
        what `tag` verified under; hoisting the names in first-seen order bound
        `u v` instead."""
        _, errors = self._compile(
            tmp_path,
            "universe u in\ndef idU (a : Type u) : Type u := a\n\n"
            "universe v u\n\n"
            "def tag (α : Type v) (β : Type u) : Type (max v u) := α × β\n\n"
            "abbrev tagAt := tag.{0, 1}\n\n"
            "def check : Type 1 := tagAt Nat (ULift Nat)",
        )
        assert errors == ""

    def test_each_inner_section_keeps_its_own_order(self, tmp_path: Path) -> None:
        """Two sections of one artifact bind the same names in opposite orders.
        One line for the artifact can match only one of them."""
        _, errors = self._compile(
            tmp_path,
            "section A\nuniverse v u\n"
            "def tagA (α : Type v) (β : Type u) : Type (max v u) := α × β\n"
            "abbrev tagAAt := tagA.{0, 1}\n"
            "def checkA : Type 1 := tagAAt Nat (ULift Nat)\n"
            "end A\n\n"
            "section B\nuniverse u v\n"
            "def tagB (α : Type v) (β : Type u) : Type (max v u) := α × β\n"
            "abbrev tagBAt := tagB.{0, 1}\n"
            "def checkB : Type 1 := tagBAt (ULift Nat) Nat\n"
            "end B",
        )
        assert errors == ""

    def test_a_universe_ends_with_the_namespace_that_holds_it(
        self, tmp_path: Path
    ) -> None:
        """Alone, `end A` ends the `universe x` inside it, so `namespace B` may
        bind `x` again. With only the namespace lines deleted, the second line
        declares `x` twice."""
        _, errors = self._compile(
            tmp_path,
            "namespace A\nuniverse x\ndef f (α : Type x) : Type x := α\nend A\n\n"
            "namespace B\nuniverse x\ndef g (α : Type x) : Type x := α\nend B",
        )
        assert errors == ""

    def test_a_dotted_end_closes_each_namespace_it_names(self, tmp_path: Path) -> None:
        """Lean opens and closes a scope per name part: `end A.B` closes both
        `namespace A` and `namespace B`, and the `universe x` inside them."""
        _, errors = self._compile(
            tmp_path,
            "namespace A\nuniverse x\nnamespace B\n"
            "def f (α : Type x) : Type x := α\nend A.B\n\n"
            "namespace C\nuniverse x\ndef g (α : Type x) : Type x := α\nend C",
        )
        assert errors == ""

    def test_a_dotted_namespace_closes_one_part_at_a_time(self, tmp_path: Path) -> None:
        _, errors = self._compile(
            tmp_path,
            "namespace A.B\ndef f (α : Type) : Type := α\nend B\n"
            "universe x\ndef g (α : Type x) : Type x := α\nend A\n\n"
            "namespace C\nuniverse x\ndef h (α : Type x) : Type x := α\nend C",
        )
        assert errors == ""

    def test_a_variable_stays_with_its_own_artifact(self, tmp_path: Path) -> None:
        """A `variable` below the first declaration is in no preamble. Left at file
        level, it is still in scope at the next artifact's `def f`, which Lean
        refuses as the name of a section variable."""
        _, errors = self._compile(
            tmp_path,
            "def a : Nat := 1\n\nvariable (f : Nat → Nat)\n\ndef c : Nat := f a",
            "def f (n : Nat) : Nat := n + 1\n\ndef b : Nat := f 1\n\n"
            "theorem b_eq : b = 2 := rfl",
        )
        assert errors == ""
