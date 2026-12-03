"""Gate 2 (T4): axiom/sorry audit.

Static checks reject `sorry` (and its alias `admit`), new `axiom` declarations
and `native_decide` in the source; the post-compile check runs `#print axioms`
on every named declaration and requires the axiom set to stay inside Lean's
three standard axioms. A probe that errors on code the verifier compiled
fails the audit rather than leaving it inconclusive. Numbering per
`calibration-program.md` §2, definition per `specs/faithfulness_protocol.md`
§4 T4.
"""

import re
import time

from lms.gates.base import GateOutcome, GateResult, LeanProbeRunner
from lms.gates.lean_source import extract_declarations, find_sorry, strip_comments

__all__ = ["ALLOWED_AXIOMS", "AxiomGate", "AxiomProber", "ProbeError"]

#: The axioms all of Mathlib's classical mathematics rests on. Anything else
#: in a dependency cone means the artifact assumed what it claims to prove.
ALLOWED_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)

_NATIVE_DECIDE_RE = re.compile(r"\bnative_decide\b")


class ProbeError(Exception):
    """The axiom probe could not produce a usable answer."""


class AxiomProber:
    """Answers "which axioms does each declaration depend on?" via Lean."""

    def __init__(self, runner: LeanProbeRunner) -> None:
        self.runner = runner

    async def probe(self, code: str, full_names: list[str]) -> dict[str, list[str]]:
        """Compile `code`, then `#print axioms` per name; parse the answers.

        The `#print axioms` lines follow the code at top level and name each
        declaration as Lean knows it once compiled (`runner.lean_name`): the
        verifier compiles the candidate inside its storage namespace, and a
        `#print` left in the candidate's own scope prints axiom names
        shortened by its `open`s (`choice` for `Classical.choice`).

        Raises ProbeError when the probe does not run, fails to compile or
        leaves an expected answer missing. `AxiomGate` reads that as FAILED.
        """
        targets = {name: self.runner.lean_name(name) for name in full_names}
        probe_lines = "\n".join(f"#print axioms {t}" for t in targets.values())
        try:
            returncode, stdout, stderr = await self.runner.run(
                code, epilogue=probe_lines
            )
        except (TimeoutError, OSError) as exc:
            raise ProbeError(f"probe did not run: {exc}") from exc

        if returncode != 0:
            message = (stderr.strip() or stdout.strip())[:500]
            raise ProbeError(f"probe failed to compile: {message}")

        found: dict[str, list[str]] = {}
        for name, target in targets.items():
            axioms = _axioms_in_output(target, stdout)
            if axioms is not None:
                found[name] = axioms

        missing = [n for n in full_names if n not in found]
        if missing:
            raise ProbeError(f"no `#print axioms` answer for {missing} in probe output")
        return found


def _axioms_in_output(lean_name: str, output: str) -> list[str] | None:
    """The axioms Lean's `#print axioms` reported for `lean_name`, if it did.

    Matched by the exact name rather than by a generic `'...'` pattern, which
    cannot read a primed name (`'Foo''`). A private declaration prints under
    its mangled name, `_private.<module>.0.<name>`.
    """
    quoted = rf"'(?:_private\.\S*?\.0\.)?{re.escape(lean_name)}'"
    # `'Foo.bar' depends on axioms: [propext, Classical.choice]`
    depends = re.search(quoted + r" depends on axioms: \[([^\]]*)\]", output)
    if depends:
        return [a.strip() for a in depends.group(1).split(",") if a.strip()]
    # `'Foo.bar' does not depend on any axioms`
    if re.search(quoted + " does not depend on any axioms", output):
        return []
    return None


class AxiomGate:
    """T4 in four sub-checks: sorry, axiom declarations, native_decide, audit."""

    name = "T4"

    def __init__(self, prober: AxiomProber | None = None) -> None:
        self.prober = prober

    async def check(self, code: str) -> list[GateResult]:
        results = [
            self._check_sorry(code),
            self._check_axiom_decl(code),
            self._check_native_decide(code),
        ]
        results.append(await self._check_axiom_audit(code))
        return results

    def _check_sorry(self, code: str) -> GateResult:
        token = find_sorry(code)
        if token is not None:
            return GateResult(
                gate="T4.sorry",
                outcome=GateOutcome.FAILED,
                reason=f"code contains `{token}` — incomplete proof",
            )
        return GateResult(
            gate="T4.sorry", outcome=GateOutcome.PASSED, reason="no `sorry`"
        )

    def _check_axiom_decl(self, code: str) -> GateResult:
        axioms = [d for d in extract_declarations(code) if d.keyword == "axiom"]
        if axioms:
            names = ", ".join(d.name or "<anonymous>" for d in axioms)
            return GateResult(
                gate="T4.axiom_decl",
                outcome=GateOutcome.FAILED,
                reason="agent-authored code declares new axiom(s)",
                detail=names,
            )
        return GateResult(
            gate="T4.axiom_decl",
            outcome=GateOutcome.PASSED,
            reason="no new axiom declarations",
        )

    def _check_native_decide(self, code: str) -> GateResult:
        if _NATIVE_DECIDE_RE.search(strip_comments(code)):
            return GateResult(
                gate="T4.native_decide",
                outcome=GateOutcome.FAILED,
                reason="`native_decide` trusts the compiler, not the kernel",
            )
        return GateResult(
            gate="T4.native_decide",
            outcome=GateOutcome.PASSED,
            reason="no `native_decide`",
        )

    async def _check_axiom_audit(self, code: str) -> GateResult:
        named = [
            d
            for d in extract_declarations(code)
            if d.full_name is not None and d.keyword != "axiom"
        ]
        if not named:
            return GateResult(
                gate="T4.axiom_audit",
                outcome=GateOutcome.INCONCLUSIVE,
                reason="no named declarations to audit",
            )
        if self.prober is None:
            return GateResult(
                gate="T4.axiom_audit",
                outcome=GateOutcome.INCONCLUSIVE,
                reason="no Lean toolchain available for `#print axioms` audit; "
                "routed to D4",
            )

        names = [d.full_name for d in named if d.full_name is not None]
        started = time.monotonic()
        try:
            axiom_sets = await self.prober.probe(code, names)
        except ProbeError as exc:
            # Gates run only on code the verifier compiled, with this
            # verifier's toolchain, so a probe that errors on it is a harness
            # defect. The code is unaudited, and INCONCLUSIVE would promote it.
            return GateResult(
                gate="T4.axiom_audit",
                outcome=GateOutcome.FAILED,
                reason="axiom audit probe errored on code the verifier "
                "compiled; not promoted unaudited",
                detail=str(exc),
            )
        elapsed = time.monotonic() - started

        violations = {
            name: sorted(set(axioms) - ALLOWED_AXIOMS)
            for name, axioms in axiom_sets.items()
            if set(axioms) - ALLOWED_AXIOMS
        }
        if violations:
            listed = "; ".join(
                f"{name}: {', '.join(extra)}" for name, extra in violations.items()
            )
            return GateResult(
                gate="T4.axiom_audit",
                outcome=GateOutcome.FAILED,
                reason="declaration depends on non-standard axiom(s)",
                detail=f"{listed} (audit {elapsed:.1f}s)",
            )
        return GateResult(
            gate="T4.axiom_audit",
            outcome=GateOutcome.PASSED,
            reason="axiom sets within {propext, Classical.choice, Quot.sound}",
            detail=f"audited {len(names)} declaration(s) in {elapsed:.1f}s",
        )
