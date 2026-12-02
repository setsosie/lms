"""Per-statement cost accounting — the CVFN numerator.

CVFN = (tokens + GPU wall-clock + human review minutes) / (statements clearing
all gates). The gate work (HARN-03/04) filters the denominator; this module
records the numerator: every generation call, including the ones that failed or
parsed to nothing, attributed to the statement that spent it.

Society-level totals were always complete; per-artifact attribution was not.
Cost was split evenly across the artifacts parsed from a response, and a
response parsing to zero artifacts contributed zero recorded cost. At a 3-6%
success rate the failed attempts are most of the spend, so per-artifact numbers
understated true cost by roughly the inverse of the success rate.

The ledger is the cost of record. `Artifact.tokens_used` remains for backward
compatibility but is no longer authoritative. Spend that cannot be attributed
to any statement accumulates in an explicit overhead bucket
(`statement_key == OVERHEAD_KEY`) — never silently dropped.

Scope: all three modes — flat, iterative, and committee (working-group) — are
ledgered, and the conservation invariant holds across them. In committee mode a
group's whole session is attributed to the one statement the group was
convened to produce; planning-panel spend serves the generation as a whole and
goes to the overhead bucket.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from lms.crash_log import atomic_write_text

#: Statement key for spend that cannot be attributed to any statement.
OVERHEAD_KEY = "__overhead__"

#: Novelty levels that count toward the CVFN denominator once D4 has signed
#: them off. The classifier proposes N0, N1 or INCONCLUSIVE; absent on runs
#: predating it.
NOVEL_LEVELS = frozenset({"N1", "N2", "N3", "N4"})

#: The levels a D4 verdict may name (`specs/faithfulness_protocol.md` §6.1).
D4_VERDICT_LEVELS = frozenset({"N0"}) | NOVEL_LEVELS

#: Where the search's N1 is called decisive in reports. It no longer decides
#: what counts: no N1 does without D4. Mirrors `lms.novelty.DECISIVE_CONFIDENCE`,
#: which this module cannot import.
DECISIVE_N1_CONFIDENCE = 0.8

_DECL_RE = re.compile(
    r"^\s*(?:noncomputable\s+)?(?:private\s+|protected\s+)?"
    r"(?:theorem|lemma|def|abbrev|structure|class|instance|inductive)\s+"
    r"([A-Za-z_][A-Za-z0-9_.']*)",
    re.MULTILINE,
)


def statement_key(
    stacks_tag: str | None = None,
    lean_code: str | None = None,
    natural_language: str | None = None,
) -> str:
    """Stable key for the statement an attempt was spent on.

    Source anchor (Stacks tag) where available, else the declared Lean name,
    else a normalized slug of the natural-language statement — stable across
    retries of the same target so a retry chain is attributable. Falls back to
    `OVERHEAD_KEY` when nothing identifiable was produced.
    """
    if stacks_tag:
        return f"tag:{stacks_tag}"
    if lean_code:
        m = _DECL_RE.search(lean_code)
        if m:
            return f"decl:{m.group(1)}"
    if natural_language:
        slug = re.sub(r"[^a-z0-9]+", "-", natural_language.lower()).strip("-")[:60]
        if slug:
            return f"nl:{slug}"
    return OVERHEAD_KEY


@dataclass
class AttemptRecord:
    """One generation call, attributed to a statement (or to overhead).

    Appended for every call — including calls that parsed to zero artifacts,
    which is where most of the spend goes at low success rates.
    """

    statement_key: str
    agent_id: str
    generation: int
    prompt_tokens: int
    completion_tokens: int
    wall_clock_s: float
    outcome: str
    gate_failed: str | None = None

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement_key": self.statement_key,
            "agent_id": self.agent_id,
            "generation": self.generation,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "wall_clock_s": self.wall_clock_s,
            "outcome": self.outcome,
            "gate_failed": self.gate_failed,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AttemptRecord":
        return cls(
            statement_key=d["statement_key"],
            agent_id=d["agent_id"],
            generation=d["generation"],
            prompt_tokens=d["prompt_tokens"],
            completion_tokens=d["completion_tokens"],
            wall_clock_s=d["wall_clock_s"],
            outcome=d["outcome"],
            gate_failed=d.get("gate_failed"),
        )


@dataclass
class GateRecord:
    """What Lean and the post-compile gates decided about one gated artifact.

    Not an `AttemptRecord`: it costs nothing and is no generation call, so it
    sits beside the attempts and leaves token totals and `attempts` alone.
    The attempts cannot carry it. Flat and committee attempts are recorded
    before Lean runs, and no attempt in any mode sees the T4/T2 gates, which
    run after the verifier.
    """

    statement_key: str
    artifact_id: str
    generation: int
    #: The artifact's `VerificationStatus` value when the gates ran.
    status: str
    #: Gate sub-checks that FAILED, in the order they ran.
    failed_gates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "statement_key": self.statement_key,
            "artifact_id": self.artifact_id,
            "generation": self.generation,
            "status": self.status,
            "failed_gates": list(self.failed_gates),
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GateRecord":
        return cls(
            statement_key=d["statement_key"],
            artifact_id=d["artifact_id"],
            generation=d["generation"],
            status=d["status"],
            failed_gates=list(d.get("failed_gates", [])),
        )


@dataclass
class StatementCost:
    """Rolled-up cost of one statement across its whole retry chain.

    `verified` is Lean accepting some artifact of the statement, gates aside.
    A statement verified under a key no spend was recorded under (a reviewer's
    edit renamed an untagged declaration) shows `attempts == 0`.
    """

    statement_key: str
    tokens: int = 0
    wall_clock_s: float = 0.0
    attempts: int = 0
    verified: bool = False


class CostLedger:
    """Append-only record of every generation call in a run."""

    def __init__(self) -> None:
        self.records: list[AttemptRecord] = []
        self.gate_records: list[GateRecord] = []

    def __len__(self) -> int:
        return len(self.records)

    def record(self, rec: AttemptRecord) -> None:
        self.records.append(rec)

    def record_gates(self, rec: GateRecord) -> None:
        self.gate_records.append(rec)

    def record_overhead(
        self,
        agent_id: str,
        generation: int,
        prompt_tokens: int,
        completion_tokens: int,
        wall_clock_s: float,
        outcome: str = "unattributable",
    ) -> None:
        """Spend with nothing identifiable to attribute it to."""
        self.record(
            AttemptRecord(
                statement_key=OVERHEAD_KEY,
                agent_id=agent_id,
                generation=generation,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                wall_clock_s=wall_clock_s,
                outcome=outcome,
            )
        )

    @property
    def total_tokens(self) -> int:
        return sum(r.total_tokens for r in self.records)

    @property
    def overhead_tokens(self) -> int:
        return sum(
            r.total_tokens for r in self.records if r.statement_key == OVERHEAD_KEY
        )

    @property
    def total_wall_clock_s(self) -> float:
        return sum(r.wall_clock_s for r in self.records)

    def per_statement(self) -> dict[str, StatementCost]:
        """Cost per statement including every failed attempt in its chain."""
        costs: dict[str, StatementCost] = {}
        for r in self.records:
            c = costs.setdefault(r.statement_key, StatementCost(r.statement_key))
            c.tokens += r.total_tokens
            c.wall_clock_s += r.wall_clock_s
            c.attempts += 1
            # Only the iterative loop's attempts carry a Lean outcome.
            if r.outcome == "verified_lean":
                c.verified = True
        # The gate records do in every mode.
        for g in self.gate_records:
            c = costs.setdefault(g.statement_key, StatementCost(g.statement_key))
            if g.status == "verified_lean":
                c.verified = True
        return costs

    def gate_failure_histogram(self) -> Counter[str]:
        """Failures per gate: Lean's per attempt, the post-compile gates' per artifact."""
        counts = Counter(r.gate_failed for r in self.records if r.gate_failed)
        counts.update(gate for g in self.gate_records for gate in g.failed_gates)
        return counts

    def save(self, path: Path) -> None:
        atomic_write_text(
            path,
            json.dumps(
                {
                    "records": [r.to_dict() for r in self.records],
                    "gate_records": [g.to_dict() for g in self.gate_records],
                },
                indent=2,
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "CostLedger":
        ledger = cls()
        data = json.loads(path.read_text())
        ledger.records = [AttemptRecord.from_dict(d) for d in data["records"]]
        # Absent from ledgers saved before gate outcomes were recorded.
        ledger.gate_records = [
            GateRecord.from_dict(d) for d in data.get("gate_records", [])
        ]
        return ledger


def calculate_cvfn(cost_tokens: int, verified_novel_count: int) -> float | None:
    """Tokens per verified-novel statement; None when the denominator is 0.

    Undefined, not infinite: a run with zero qualifying statements has no CVFN,
    and reporting one would hide exactly the situation the number exists to
    expose.
    """
    if verified_novel_count <= 0:
        return None
    return cost_tokens / verified_novel_count


@dataclass
class CVFNReport:
    """CVFN with its denominator stated explicitly.

    `CVFN = 2.1M tokens / 1 statement` and `CVFN = 2.1M / 50` are wildly
    different confidence situations; the denominator count is always reported
    alongside the ratio.
    """

    run_dir: str
    total_tokens: int
    total_wall_clock_s: float
    review_minutes: float
    #: Artifacts Lean accepted, whatever the gates said afterwards.
    verified_count: int
    #: Denominator actually used, and what it counts. "verified_novel" when
    #: novelty labels (HARN-04) are present; "verified_lean_unfiltered" when
    #: they are not — an upper bound on the true denominator, flagged as such;
    #: "unmeasurable" when the goal forbids the Mathlib a novelty search needs.
    #: Either way it counts artifacts, and none that failed a gate.
    denominator: int
    denominator_kind: str
    cvfn_tokens_per_statement: float | None
    status_histogram: dict[str, int] = field(default_factory=dict)
    gate_failures: dict[str, int] = field(default_factory=dict)
    ledger_present: bool = False
    overhead_tokens: int = 0
    #: Verified statements labelled N1 or INCONCLUSIVE that need D4 sign-off.
    awaiting_review: int = 0
    unmeasurable_reason: str | None = None
    goal_recorded: bool = True
    #: Verified artifacts kept out of the denominator by a FAILED gate.
    gate_failed_count: int = 0
    #: `denominator` with artifacts sharing a statement key counted once.
    #: `denominator` stays an artifact count so historical numbers compare
    #: (ADR 0003); a D4 verdict is keyed by statement, so one sign-off counts
    #: every duplicate artifact of it there, and once here.
    denominator_distinct_statements: int = 0

    def format(self) -> str:
        lines = [
            f"CVFN report — {self.run_dir}",
            f"  total tokens:      {self.total_tokens:,}"
            + ("" if self.ledger_present else "  (society totals; no attempt ledger)"),
            f"  overhead tokens:   {self.overhead_tokens:,}"
            if self.ledger_present
            else "  overhead tokens:   n/a (run predates the ledger)",
            f"  total wall-clock:  {self.total_wall_clock_s:,.1f} s",
            f"  review minutes:    {self.review_minutes:,.1f}",
            f"  verified (lean):   {self.verified_count}",
            f"  failed a gate:     {self.gate_failed_count}",
            f"  denominator:       {self.denominator} ({self.denominator_kind}), "
            f"{self.denominator_distinct_statements} distinct statements",
        ]
        if self.denominator_kind == "verified_novel":
            lines.append(f"  awaiting D4 review: {self.awaiting_review}")
        if not self.goal_recorded:
            lines.append(
                "  goal:              goal.json missing or predates "
                "forbidden_imports — forbidden_imports unchecked"
            )
        if self.unmeasurable_reason is not None:
            lines.append(
                f"  CVFN:              unmeasurable — {self.unmeasurable_reason}"
            )
        elif self.cvfn_tokens_per_statement is None:
            lines.append(
                f"  CVFN:              undefined — {self.total_tokens:,} tokens / "
                f"0 statements"
            )
        else:
            lines.append(
                f"  CVFN:              {self.cvfn_tokens_per_statement:,.0f} "
                f"tokens/statement ({self.total_tokens:,} / {self.denominator})"
            )
        if self.status_histogram:
            lines.append("  status histogram:")
            for status, n in sorted(self.status_histogram.items()):
                lines.append(f"    {status}: {n}")
        if self.gate_failures:
            lines.append("  gate failures (ledger):")
            for gate, n in sorted(self.gate_failures.items()):
                lines.append(f"    {gate}: {n}")
        return "\n".join(lines)


def _load_review_minutes(run_dir: Path) -> float:
    """Human review minutes from `review_log.json` (produced in Phase D).

    Accepts `[{"statement_key": ..., "minutes": ...}, ...]`, the same list
    under an `"entries"` key, or a bare `{"minutes": <total>}`.
    """
    path = run_dir / "review_log.json"
    if not path.exists():
        return 0.0
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        if "entries" in data:
            data = data["entries"]
        else:
            return float(data.get("minutes", 0.0))
    return float(sum(e.get("minutes", 0.0) for e in data))


def _forbidden_mathlib(run_dir: Path) -> list[str] | None:
    """Mathlib areas the run's goal forbade; None when that cannot be known.

    Unknown means no `goal.json`, or one saved before `forbidden_imports` was
    always written (2026-10-09): an absent key is not an empty list.
    """
    path = run_dir / "goal.json"
    if not path.exists():
        return None
    goal = json.loads(path.read_text())
    if "forbidden_imports" not in goal:
        return None
    return [
        imp
        for imp in goal.get("forbidden_imports") or []
        if imp.split(".")[0] == "Mathlib"
    ]


def load_d4_verdicts(run_dir: Path) -> dict[str, str]:
    """D4's novelty verdict per statement key, from the run's `review_log.json`.

    Reads the entries `_load_review_minutes` reads; an entry with a
    `novelty_verdict` (`N0`..`N4`, any case) records D4's call on that
    statement, and a later entry for the same key overrides an earlier one.
    Keys are normalized as artifacts' are, so `tag:"003T"` (the ledger's form
    when an agent quoted the tag) finds `003T`. Entries with only minutes, or a
    verdict that names no level, are no verdict: the statement stays in the
    review queue rather than leaving it uncounted.
    """
    path = Path(run_dir) / "review_log.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = data.get("entries", [])
    verdicts: dict[str, str] = {}
    for entry in data:
        key, verdict = entry.get("statement_key"), entry.get("novelty_verdict")
        if not isinstance(key, str) or not isinstance(verdict, str):
            continue
        level = verdict.strip().upper()
        if level in D4_VERDICT_LEVELS:
            verdicts[_normalized_key(key)] = level
    return verdicts


def _normalized_key(key: str) -> str:
    """A statement key with the tag's quotes and surrounding spaces dropped."""
    key = key.strip()
    if key.startswith("tag:"):
        return "tag:" + key[len("tag:") :].strip().strip("\"'").strip()
    return key


def _artifact_statement_key(artifact: dict[str, Any]) -> str:
    """The statement key D4 verdicts are recorded under, for one artifact."""
    return _normalized_key(
        statement_key(
            artifact.get("stacks_tag"),
            artifact.get("lean_code"),
            artifact.get("natural_language"),
        )
    )


def counts_as_novel(
    artifact: dict[str, Any], d4_verdicts: dict[str, str] | None = None
) -> bool:
    """Whether an artifact counts as novel, which only D4 can decide.

    D4's verdict for the artifact's statement, when the review log has one,
    decides. Otherwise only an N2-N4 label counts, since only D4 assigns those.
    During calibration an N1 from the search is a proposal, however
    confident: on recorded hits, statements in the library read N1 at 0.90.
    Readers outside this module call this rather than restating the rule.
    """
    if d4_verdicts:
        verdict = d4_verdicts.get(_artifact_statement_key(artifact))
        if verdict is not None:
            return verdict in NOVEL_LEVELS
    level = artifact.get("novelty_level")
    return level in NOVEL_LEVELS and level != "N1"


_counts_as_novel = counts_as_novel


def clears_machine_gates(artifact: dict[str, Any]) -> bool:
    """Lean accepted the artifact and no post-compile gate FAILED on it.

    The saved-run reading of `Society._blocked_by_gates`. A failed T4/T2
    sub-check leaves `status` at `verified_lean` (Lean did accept it), so the
    status alone lets an artifact with an `axiom` or no named declaration into
    the denominator. INCONCLUSIVE does not exclude: it is routed to D4, and
    `T2.duplicate` is inconclusive on every run without a duplicate checker.
    Readers outside this module call this rather than restating the rule.
    """
    if artifact.get("status") != "verified_lean":
        return False
    return not any(
        r.get("outcome") == "failed" for r in artifact.get("gate_results") or []
    )


def cvfn_report(run_dir: Path) -> CVFNReport:
    """CVFN over a saved run directory, archived or fresh.

    Reads `attempts.json` (the ledger) when present; older runs fall back to
    the society totals in `results.json`, which were always complete even when
    attribution was not. An artifact that failed a post-compile gate is not
    counted, whatever its status. Novelty labels are honored when the
    artifacts carry them; without them the denominator is every verified
    artifact clearing the gates, labelled as unfiltered. No N1 counts without
    D4, as at Gate 4; the N1s are reported as awaiting D4 review.

    A goal that forbids part of Mathlib makes agents rebuild it from scratch,
    and a from-scratch API matches nothing in a Mathlib search, so its N1
    labels are inflated by construction. CVFN over such a run is reported
    unmeasurable rather than computed.
    """
    run_dir = Path(run_dir)

    results = json.loads((run_dir / "results.json").read_text())
    checkpoint = results.get("checkpoint", {})
    generations = results.get("generations", [])

    ledger: CostLedger | None = None
    attempts_path = run_dir / "attempts.json"
    if attempts_path.exists():
        ledger = CostLedger.load(attempts_path)

    if ledger is not None and ledger.records:
        total_tokens = ledger.total_tokens
        overhead = ledger.overhead_tokens
        gate_failures = dict(ledger.gate_failure_histogram())
    else:
        total_tokens = checkpoint.get("total_tokens_used", 0)
        overhead = 0
        gate_failures = {}

    # Per-generation wall-clock (0.0 on runs predating the field).
    total_wall_clock = sum(g.get("wall_clock_s", 0.0) for g in generations)

    artifacts_data = json.loads((run_dir / "artifacts.json").read_text())
    artifacts = artifacts_data.get("artifacts", [])
    status_histogram: Counter[str] = Counter(
        a.get("status", "unverified") for a in artifacts
    )
    verified = [a for a in artifacts if a.get("status") == "verified_lean"]
    # Gates 2-3 of the calibration program, which `status` does not record.
    cleared = [a for a in verified if clears_machine_gates(a)]

    has_novelty = any(a.get("novelty_level") for a in artifacts)
    awaiting_review = 0
    if has_novelty:
        verdicts = load_d4_verdicts(run_dir)
        counted = [a for a in cleared if _counts_as_novel(a, verdicts)]
        denominator_kind = "verified_novel"
        awaiting_review = sum(
            1
            for a in cleared
            if a.get("novelty_level") in ("N1", "INCONCLUSIVE")
            and _artifact_statement_key(a) not in verdicts
        )
    else:
        counted = cleared
        denominator_kind = "verified_lean_unfiltered"
    denominator = len(counted)

    forbidden = _forbidden_mathlib(run_dir)
    unmeasurable_reason = None
    if forbidden:
        unmeasurable_reason = (
            f"goal forbids {', '.join(forbidden)}; a from-scratch API cannot "
            "match Mathlib, so its N1 labels are inflated by construction"
        )
        denominator_kind = "unmeasurable"

    return CVFNReport(
        run_dir=str(run_dir),
        total_tokens=total_tokens,
        total_wall_clock_s=total_wall_clock,
        review_minutes=_load_review_minutes(run_dir),
        verified_count=len(verified),
        denominator=denominator,
        denominator_kind=denominator_kind,
        cvfn_tokens_per_statement=(
            None if unmeasurable_reason else calculate_cvfn(total_tokens, denominator)
        ),
        status_histogram=dict(status_histogram),
        gate_failures=gate_failures,
        ledger_present=ledger is not None and bool(ledger.records),
        overhead_tokens=overhead,
        awaiting_review=awaiting_review,
        unmeasurable_reason=unmeasurable_reason,
        goal_recorded=forbidden is not None,
        gate_failed_count=len(verified) - len(cleared),
        denominator_distinct_statements=len(
            {_artifact_statement_key(a) for a in counted}
        ),
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python -m lms.accounting <run_dir>", file=sys.stderr)
        raise SystemExit(2)
    print(cvfn_report(Path(sys.argv[1])).format())
