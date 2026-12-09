"""Tests for the T4 axiom/sorry gate (26Q3-HARN-03, Gate 2)."""

import pytest

from lms.gates.axioms import ALLOWED_AXIOMS, AxiomGate, AxiomProber, ProbeError
from lms.gates.base import GateOutcome
from lms.gates.lean_source import extract_declarations, find_sorry, strip_comments
from lms.lean.real import RealLeanVerifier


def result_for(results, gate):
    matching = [r for r in results if r.gate == gate]
    assert len(matching) == 1, f"expected exactly one {gate} result"
    return matching[0]


class FakeProber:
    """Stands in for AxiomProber with canned or raising behavior."""

    def __init__(self, axiom_sets=None, error=None):
        self.axiom_sets = axiom_sets or {}
        self.error = error
        self.calls: list[list[str]] = []

    async def probe(self, code, full_names):
        self.calls.append(full_names)
        if self.error is not None:
            raise self.error
        return {name: self.axiom_sets.get(name, []) for name in full_names}


class FakeRunner:
    """Stands in for LeanProbeRunner with a canned compile result."""

    def __init__(self, returncode=0, stdout="", stderr="", lean_name=None):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.code_seen: str | None = None
        self.epilogue_seen: str | None = None
        self._lean_name = lean_name or (lambda name: name)

    def lean_name(self, name):
        return self._lean_name(name)

    async def run(self, code, epilogue=""):
        self.code_seen = code
        self.epilogue_seen = epilogue
        return (self.returncode, self.stdout, self.stderr)


class TestFindSorry:
    @pytest.mark.parametrize(
        "code",
        [
            "theorem t : True := sorry",
            "theorem t : 1 = 1 := by admit",
            "theorem t : 1 = 1 := by\n  admit",
        ],
    )
    def test_found(self, code):
        assert find_sorry(code) in ("sorry", "admit")

    @pytest.mark.parametrize(
        "code",
        [
            "-- no sorry needed\ntheorem t : True := trivial",
            "/- we admit nothing -/ theorem t : True := trivial",
            "def sorry_free : Nat := 0",
            "def admits : Nat := 0",
        ],
    )
    def test_not_found(self, code):
        assert find_sorry(code) is None


class TestStripComments:
    def test_removes_line_comments(self):
        assert "sorry" not in strip_comments("theorem t : True := trivial -- sorry")

    def test_removes_nested_block_comments(self):
        code = "/- outer /- sorry -/ still comment -/ def x := 1"
        assert "sorry" not in strip_comments(code)
        assert "def x" in strip_comments(code)

    def test_preserves_line_count(self):
        code = "a\n/- b\nc -/\nd"
        assert strip_comments(code).count("\n") == code.count("\n")


class TestExtractDeclarations:
    def test_namespaced_full_names(self):
        code = (
            "namespace LMS.Foundation\n"
            "theorem foo : True := trivial\n"
            "end LMS.Foundation\n"
        )
        decls = extract_declarations(code)
        assert [d.full_name for d in decls] == ["LMS.Foundation.foo"]

    def test_example_is_anonymous(self):
        decls = extract_declarations("example : True := trivial")
        assert decls[0].keyword == "example"
        assert decls[0].anonymous

    def test_anonymous_instance(self):
        decls = extract_declarations("instance : Inhabited Nat := ⟨0⟩")
        assert decls[0].keyword == "instance"
        assert decls[0].name is None

    def test_modifiers_and_attributes(self):
        code = "@[simp]\nprivate noncomputable def LMS.helper : Nat := 0"
        decls = extract_declarations(code)
        assert decls[0].keyword == "def"
        assert decls[0].name == "LMS.helper"

    def test_axiom_declaration_found(self):
        decls = extract_declarations("axiom bad : False")
        assert decls[0].keyword == "axiom"
        assert decls[0].name == "bad"


class TestStaticChecks:
    async def test_sorry_rejected(self):
        results = await AxiomGate().check("theorem t : True := sorry")
        r = result_for(results, "T4.sorry")
        assert r.outcome is GateOutcome.FAILED

    async def test_sorry_in_identifier_not_flagged(self):
        results = await AxiomGate().check("def sorry_free : Nat := 0")
        assert result_for(results, "T4.sorry").outcome is GateOutcome.PASSED

    async def test_sorry_in_comment_not_flagged(self):
        results = await AxiomGate().check("-- sorry\ndef x : Nat := 0")
        assert result_for(results, "T4.sorry").outcome is GateOutcome.PASSED

    async def test_admit_rejected(self):
        """`admit` is Lean 4's alias for `sorry`: it compiles to `sorryAx`."""
        results = await AxiomGate().check("theorem t : 1 = 1 := by admit")
        r = result_for(results, "T4.sorry")
        assert r.outcome is GateOutcome.FAILED
        assert "admit" in r.reason

    async def test_admit_inside_a_longer_name_not_flagged(self):
        results = await AxiomGate().check("def admitsLimits : Nat := 0")
        assert result_for(results, "T4.sorry").outcome is GateOutcome.PASSED

    async def test_new_axiom_rejected_with_name(self):
        results = await AxiomGate().check("axiom convenient : 1 = 2")
        r = result_for(results, "T4.axiom_decl")
        assert r.outcome is GateOutcome.FAILED
        assert "convenient" in (r.detail or "")

    async def test_native_decide_rejected(self):
        code = "theorem t : 2 + 2 = 4 := by native_decide"
        r = result_for(await AxiomGate().check(code), "T4.native_decide")
        assert r.outcome is GateOutcome.FAILED

    async def test_clean_code_passes_static_checks(self):
        code = "theorem t : True := trivial"
        results = await AxiomGate().check(code)
        for gate in ("T4.sorry", "T4.axiom_decl", "T4.native_decide"):
            assert result_for(results, gate).outcome is GateOutcome.PASSED


class TestAxiomAudit:
    async def test_no_prober_is_inconclusive_not_passing(self):
        results = await AxiomGate(prober=None).check("theorem t : True := trivial")
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.INCONCLUSIVE

    async def test_standard_axioms_pass(self):
        prober = FakeProber(axiom_sets={"t": sorted(ALLOWED_AXIOMS)})
        results = await AxiomGate(prober=prober).check("theorem t : True := trivial")
        assert result_for(results, "T4.axiom_audit").outcome is GateOutcome.PASSED
        assert prober.calls == [["t"]]

    async def test_offending_axiom_named_in_failure(self):
        prober = FakeProber(axiom_sets={"t": ["propext", "myBadAxiom"]})
        results = await AxiomGate(prober=prober).check("theorem t : True := trivial")
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.FAILED
        assert "myBadAxiom" in (r.detail or "")

    async def test_probe_error_fails(self):
        # The gate runs only on code the verifier compiled, so a probe that
        # errors on it is a harness defect: the code stays unaudited and must
        # not be promoted. INCONCLUSIVE would let it through.
        prober = FakeProber(error=ProbeError("boom"))
        results = await AxiomGate(prober=prober).check("theorem t : True := trivial")
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.FAILED
        assert "boom" in (r.detail or "")

    async def test_probe_that_fails_to_compile_fails_the_audit(self):
        runner = FakeRunner(returncode=1, stderr="unknown constant 'Functor'")
        results = await AxiomGate(prober=AxiomProber(runner)).check(
            "theorem t : True := trivial"
        )
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.FAILED
        assert "unknown constant" in (r.detail or "")

    async def test_no_toolchain_stays_inconclusive(self):
        # Nothing ran, so nothing is known about the code: that is D4's call.
        results = await AxiomGate(prober=None).check("theorem t : True := trivial")
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.INCONCLUSIVE

    async def test_no_named_declarations_is_inconclusive(self):
        prober = FakeProber()
        results = await AxiomGate(prober=prober).check("example : True := trivial")
        r = result_for(results, "T4.axiom_audit")
        assert r.outcome is GateOutcome.INCONCLUSIVE
        assert prober.calls == []  # nothing to probe

    async def test_audit_uses_namespace_qualified_names(self):
        prober = FakeProber(axiom_sets={"LMS.Foundation.foo": []})
        code = (
            "namespace LMS.Foundation\n"
            "theorem foo : True := trivial\n"
            "end LMS.Foundation\n"
        )
        results = await AxiomGate(prober=prober).check(code)
        assert result_for(results, "T4.axiom_audit").outcome is GateOutcome.PASSED
        assert prober.calls == [["LMS.Foundation.foo"]]


class TestAxiomProber:
    async def test_parses_depends_on_axioms(self):
        stdout = "'foo' depends on axioms: [propext, Classical.choice]\n"
        prober = AxiomProber(FakeRunner(stdout=stdout))
        assert await prober.probe("code", ["foo"]) == {
            "foo": ["propext", "Classical.choice"]
        }

    async def test_parses_no_axioms_form(self):
        prober = AxiomProber(FakeRunner(stdout="'foo' does not depend on any axioms"))
        assert await prober.probe("code", ["foo"]) == {"foo": []}

    async def test_appends_print_axioms_lines(self):
        runner = FakeRunner(stdout="'a.b' does not depend on any axioms")
        await AxiomProber(runner).probe("theorem x : True := trivial", ["a.b"])
        assert "#print axioms a.b" in (runner.epilogue_seen or "")

    async def test_names_declarations_as_the_verifier_compiled_them(self):
        """The verifier compiles the candidate inside `LMS.Foundation`, and
        Lean answers with the name it has there."""
        runner = FakeRunner(
            stdout="'LMS.Foundation.foo' depends on axioms: [propext]\n",
            lean_name=RealLeanVerifier(lean_path="/fake/lean").lean_name,
        )
        found = await AxiomProber(runner).probe(
            "theorem foo : True := trivial", ["foo"]
        )
        assert found == {"foo": ["propext"]}
        assert runner.epilogue_seen == "#print axioms LMS.Foundation.foo"
        # The code itself goes to the runner untouched; wrapping is its job.
        assert runner.code_seen == "theorem foo : True := trivial"

    async def test_parses_a_primed_name(self):
        stdout = (
            "'Foo'' depends on axioms: [propext]\n'Foo' does not depend on any axioms"
        )
        prober = AxiomProber(FakeRunner(stdout=stdout))
        assert await prober.probe("code", ["Foo'", "Foo"]) == {
            "Foo'": ["propext"],
            "Foo": [],
        }

    async def test_parses_a_private_name(self):
        stdout = (
            "'_private.gate_probe_x.0.LMS.Foundation.foo' does not depend on any axioms"
        )
        prober = AxiomProber(FakeRunner(stdout=stdout))
        assert await prober.probe("code", ["LMS.Foundation.foo"]) == {
            "LMS.Foundation.foo": []
        }

    async def test_another_names_answer_is_not_this_ones(self):
        prober = AxiomProber(FakeRunner(stdout="'X.foo' does not depend on any axioms"))
        with pytest.raises(ProbeError, match="foo"):
            await prober.probe("code", ["foo"])

    async def test_compile_failure_raises(self):
        prober = AxiomProber(FakeRunner(returncode=1, stderr="unknown constant"))
        with pytest.raises(ProbeError, match="unknown constant"):
            await prober.probe("code", ["foo"])

    async def test_missing_answer_raises(self):
        prober = AxiomProber(FakeRunner(stdout=""))
        with pytest.raises(ProbeError, match="foo"):
            await prober.probe("code", ["foo"])
