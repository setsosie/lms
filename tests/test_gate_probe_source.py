"""Gate probes compile what the verifier compiled.

`RealLeanVerifier` elaborates a candidate inside `namespace LMS.Foundation`,
below `universe u v w` and with its imports hoisted. The gates' probe runner
used to compile the raw candidate instead, so an artifact that verified by
leaning on that wrapper (an undeclared `u`, a `structure Functor` that core
Lean already binds at top level, an `import` after an `open` line) failed the
probe and read INCONCLUSIVE on `T4.axiom_audit` and
`T2.hypothesis_satisfiability`. In batch q5's archived artifacts, 33 of the 56
that verified lost their axiom audit this way.
"""

from pathlib import Path
from unittest.mock import patch

import pytest

from lms.gates import default_gate_runner
from lms.gates.base import GateOutcome, LeanProbeRunner
from lms.lean.project import find_toolchain_exe
from lms.lean.real import RealLeanVerifier
from tests._lean_env import LEAN_MISSING, LEAN_MISSING_REASON

# Verifies only inside the wrapper: `u` is the header's, and core Lean binds
# `Functor` at top level. The `open Classical` would also shorten
# `Classical.choice` to `choice` in a `#print axioms` left inside its scope.
WRAPPER_DEPENDENT = """structure Functor (α : Type u) where
  run : α → α

def Functor.id (α : Type u) : Functor α := ⟨fun a => a⟩

theorem Functor.run_nat (n : Nat) : (Functor.id Nat).run n = n := rfl

open Classical

theorem em' (p : Prop) : p ∨ ¬p := em p
"""


class _FakeProc:
    returncode = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        return (b"", b"")


class _SourceRecorder:
    """Records the text of the file each subprocess was asked to compile."""

    def __init__(self) -> None:
        self.sources: list[str] = []

    async def __call__(self, *args, **kwargs) -> _FakeProc:
        self.sources.append(Path(args[-1]).read_text())
        return _FakeProc()


def _verifier(tmp_path: Path) -> RealLeanVerifier:
    return RealLeanVerifier(lean_path="/fake/lean", project_dir=tmp_path)


class TestRunnerCompilesTheVerifiersSource:
    async def test_probe_file_is_the_wrapped_candidate(self, tmp_path):
        verifier = _verifier(tmp_path)
        runner = LeanProbeRunner.from_verifier(verifier)
        assert runner is not None
        recorder = _SourceRecorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            await runner.run(WRAPPER_DEPENDENT, epilogue="#print axioms X")

        (source,) = recorder.sources
        assert source == verifier.lean_source(WRAPPER_DEPENDENT) + "\n#print axioms X\n"

    async def test_epilogue_follows_the_wrapper(self, tmp_path):
        """Outside the candidate's scope, its `open`s can't shorten names."""
        runner = LeanProbeRunner.from_verifier(_verifier(tmp_path))
        assert runner is not None
        recorder = _SourceRecorder()

        with patch("asyncio.create_subprocess_exec", new=recorder):
            await runner.run(WRAPPER_DEPENDENT, epilogue="#print axioms X")

        (source,) = recorder.sources
        assert source.index("end LMS.Foundation") < source.index("#print axioms X")

    def test_runner_names_declarations_inside_the_namespace(self, tmp_path):
        runner = LeanProbeRunner.from_verifier(_verifier(tmp_path))
        assert runner is not None
        assert runner.lean_name("Functor.id") == "LMS.Foundation.Functor.id"


class TestLeanName:
    @pytest.mark.parametrize(
        ("name", "lean_name"),
        [
            ("foo", "LMS.Foundation.foo"),
            ("Foo.bar", "LMS.Foundation.Foo.bar"),
            # A candidate that opens the namespace itself nests inside the wrapper.
            ("LMS.Foundation.foo", "LMS.Foundation.LMS.Foundation.foo"),
            ("_root_.foo", "foo"),
            ("Foo._root_.bar", "bar"),
        ],
    )
    def test_lean_name(self, tmp_path, name, lean_name):
        assert _verifier(tmp_path).lean_name(name) == lean_name


@pytest.mark.skipif(LEAN_MISSING, reason=LEAN_MISSING_REASON)
@pytest.mark.skipif(find_toolchain_exe("lake") is None, reason="no `lake`")
class TestGatesRunOnWhatVerified:
    """End to end on core Lean: `lake env lean` needs no package to run."""

    @staticmethod
    def verifier(tmp_path: Path) -> RealLeanVerifier:
        verifier = RealLeanVerifier(timeout=120.0, project_dir=tmp_path)
        assert verifier.lake_path is not None
        return verifier

    async def test_the_candidate_verifies(self, tmp_path):
        result = await self.verifier(tmp_path).verify(WRAPPER_DEPENDENT)
        assert result.success, result.error

    async def test_axiom_audit_runs(self, tmp_path):
        gates = default_gate_runner(self.verifier(tmp_path))
        results = {r.gate: r for r in await gates.run(WRAPPER_DEPENDENT)}

        audit = results["T4.axiom_audit"]
        assert audit.outcome is GateOutcome.PASSED, audit.detail
        assert "audited 4 declaration(s)" in (audit.detail or "")

    async def test_hypothesis_satisfiability_runs(self, tmp_path):
        gates = default_gate_runner(self.verifier(tmp_path))
        results = {r.gate: r for r in await gates.run(WRAPPER_DEPENDENT)}

        witness = results["T2.hypothesis_satisfiability"]
        assert witness.outcome is GateOutcome.PASSED, witness.detail

    async def test_admit_fails_the_audit_too(self, tmp_path):
        """`by admit` compiles (a warning only) and depends on `sorryAx`."""
        code = "theorem t : 1 = 1 := by admit\n"
        gates = default_gate_runner(self.verifier(tmp_path))
        results = {r.gate: r for r in await gates.run(code)}

        assert results["T4.sorry"].outcome is GateOutcome.FAILED
        assert results["T4.axiom_audit"].outcome is GateOutcome.FAILED
        assert "sorryAx" in (results["T4.axiom_audit"].detail or "")
