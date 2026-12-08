"""An artifact's own universe names survive the merge into the foundation.

The verifier keeps a candidate's `universe` lines, and the merge dropped them,
so `universe u₁ u₂` verified alone and then failed the merged module with
`unknown universe level`. A failed build rolls back the whole generation, so one
agent's choice of level names cost every other agent's work.

Each artifact's names, after the shared ones it didn't declare, are bound in a
`section` of its own, in the order the verifier bound them. A file-level
binding would break a later artifact that names the level explicitly
(`def foo.{u₁}`), two artifacts may pick the same name, and Lean orders a
declaration's levels by the order they were bound in.
"""

from __future__ import annotations

from pathlib import Path

from lms.artifacts import Artifact, ArtifactType, VerificationStatus
from lms.foundation import FoundationEntry, FoundationFile


def artifact(artifact_id: str, code: str, generation: int = 0) -> Artifact:
    return Artifact(
        id=artifact_id,
        type=ArtifactType.DEFINITION,
        natural_language="test",
        lean_code=code,
        created_by="agent-0",
        generation=generation,
        status=VerificationStatus.VERIFIED_LEAN,
    )


EXOTIC = "universe u₁ u₂\n\ndef pairUp (A : Type u₁) (B : Type u₂) : Type (max u₁ u₂) := A × B"
SAME_NAME = "universe u₁\n\ndef idLevel (A : Type u₁) : A → A := fun a => a"
EXPLICIT = "def explicitLevel.{u₁} (A : Type u₁) : A → A := fun a => a"
PLAIN = "def plainDef : Nat := 1"


def saved(foundation: FoundationFile) -> str:
    foundation.save()
    return foundation.path.read_text()


class TestBinding:
    def test_the_names_are_bound_above_their_entries(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", EXOTIC))

        text = saved(foundation)

        assert text.index("universe u₁ u₂") < text.index("def pairUp")

    def test_the_binding_is_scoped_to_its_artifact(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", EXOTIC))
        foundation.add_artifact(artifact("b", SAME_NAME))
        foundation.add_artifact(artifact("c", EXPLICIT))

        lines = saved(foundation).splitlines()

        assert lines.count("section") == 3
        assert lines.count("end") == 3
        assert lines.index("end") < lines.index("universe u₁")
        # The section closes before the artifact that names the level itself.
        explicit = next(
            i for i, x in enumerate(lines) if x.startswith("def explicitLevel")
        )
        assert "end" in lines[lines.index("universe u₁") : explicit]

    def test_a_shared_name_is_bound_where_the_artifact_bound_it(
        self, tmp_path: Path
    ) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact("a", "universe u u₁\n\ndef f (A : Type u) (B : Type u₁) := A × B")
        )

        lines = saved(foundation).splitlines()

        assert lines.index("universe v w") < lines.index("universe u u₁")

    def test_the_shared_names_it_did_not_declare_come_first(
        self, tmp_path: Path
    ) -> None:
        """As the verifier binds them: above the candidate's own lines."""
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", "universe u\n\ndef f : Nat := 1"))
        foundation.add_artifact(artifact("b", PLAIN))

        lines = saved(foundation).splitlines()

        assert lines.count("section") == 2
        assert lines.index("universe v w") < lines.index("universe u")
        assert "universe u v w" in lines

    def test_a_name_the_seed_binds_is_bound_again_in_its_own_section(
        self, tmp_path: Path
    ) -> None:
        """An artifact verifies importing the seed, and an import carries no
        `universe` binding."""
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.set_seed("universe u₁\n\ndef seeded (A : Type u₁) := A")
        foundation.add_artifact(artifact("a", SAME_NAME))

        lines = saved(foundation).splitlines()

        assert lines.count("universe u₁") == 2
        assert lines.count("section") == 2


class TestOrder:
    """Lean orders a declaration's level parameters by the `universe` command."""

    def test_the_declared_order_is_kept(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact(
                "a", "universe v₁ u₁\n\ndef f (A : Type v₁) (B : Type u₁) := A × B"
            )
        )

        assert "universe v₁ u₁" in saved(foundation).splitlines()

    def test_the_order_holds_across_lines(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact(
                "a",
                "universe v₁\nuniverse u₁\n\ndef f (A : Type v₁) (B : Type u₁) := A × B",
            )
        )

        assert "universe v₁ u₁" in saved(foundation).splitlines()


class TestScopedLine:
    """`universe u in` scopes one command, and `in` is not a level name."""

    def test_a_shared_name_is_bound_as_the_verifier_bound_it(
        self, tmp_path: Path
    ) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact("a", "universe u in\ndef f (A : Type u) : A → A := fun a => a")
        )

        lines = saved(foundation).splitlines()

        assert lines.index("universe v w") < lines.index("universe u")
        assert "universe in" not in lines

    def test_an_exotic_name_is_bound(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact("a", "universe u₁ in\ndef f (A : Type u₁) : A → A := fun a => a")
        )

        assert "universe u₁" in saved(foundation).splitlines()


class TestSeedScanning:
    def test_a_comment_in_the_seed_binds_nothing(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.set_seed("/-\nuniverse u₁ is the level\n-/\ndef seeded : Nat := 1")
        foundation.add_artifact(artifact("a", SAME_NAME))

        assert "universe u₁" in saved(foundation).splitlines()


class TestComments:
    def test_an_inline_block_comment_is_not_a_name(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact(
                "a",
                "universe u₁ /- first -/ u₂\n\ndef f (A : Type u₁) (B : Type u₂) := A × B",
            )
        )

        assert "universe u₁ u₂" in saved(foundation).splitlines()

    def test_a_trailing_comment_is_not_a_name(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact("a", "universe u₁ -- two levels\n\ndef f (A : Type u₁) := A")
        )

        assert "universe u₁" in saved(foundation).splitlines()

    def test_a_docstring_line_is_not_a_binding(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(
            artifact("a", "/-- A note.\nuniverse of discourse\n-/\ndef f : Nat := 1")
        )

        lines = saved(foundation).splitlines()

        assert lines.count("universe of discourse") == 1
        assert foundation.entries[0].universes == ()


class TestRoundTrips:
    def test_a_rollback_drops_the_binding(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", PLAIN))
        good = foundation.snapshot()
        foundation.add_artifact(artifact("b", EXOTIC))

        foundation.restore(good)

        assert "universe u₁ u₂" not in saved(foundation)

    def test_a_generation_boundary_drops_the_binding(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", PLAIN, generation=0))
        foundation.add_artifact(artifact("b", EXOTIC, generation=1))

        foundation.restore(foundation.snapshot_before(1))

        assert "universe u₁ u₂" not in saved(foundation)

    def test_the_binding_survives_a_checkpoint(self, tmp_path: Path) -> None:
        foundation = FoundationFile(tmp_path / "Foundation.lean")
        foundation.add_artifact(artifact("a", EXOTIC))
        saved(foundation)

        loaded = FoundationFile.load(foundation.path)

        assert "universe u₁ u₂" in saved(loaded)

    def test_a_checkpoint_from_before_the_field_still_loads(self) -> None:
        old = {
            "artifact_id": "a",
            "name": "f",
            "entry_type": "def",
            "signature": "def f : Nat := 1",
            "lean_code": "def f : Nat := 1",
            "generation": 0,
            "author": "agent-0",
        }

        assert FoundationEntry.from_dict(old).universes == ()
