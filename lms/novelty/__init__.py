"""Novelty classification (N0 / N1) for Lean statements — 26Q3-HARN-04.

The novelty ladder (`specs/faithfulness_protocol.md` §6.1):

| Level | Meaning |
|-------|---------|
| N0    | Re-proof of an existing Mathlib result |
| N1    | Known textbook statement absent from Mathlib |
| N2/N3 | Require a *literature* search — out of scope here, by design |

`classify_novelty` runs the four-stage Mathlib search ladder from
`lms.novelty.mathlib_search`, short-circuiting on a confident N0 hit. A
statement is only labelled N1 when the available stages all came up empty, and
the confidence of that N1 scales with how many stages could actually run: an
"absent from Mathlib" claim backed by one reachable backend is worth much less
than one backed by all four. INCONCLUSIVE (and low-confidence N1) routes to D4
human review — it is never counted as novel without sign-off.

Silence only counts where a match was possible. A statement phrased over a
project module's vocabulary (a hand-rolled `Category` imported from
`LMS.Foundation`) cannot match Mathlib whatever Mathlib contains, so it is
INCONCLUSIVE, never N1. And a result the informal statement names ("Yoneda
lemma") is recognised by eponym, regardless of the API the Lean uses.

Every result records the Mathlib revision it was computed against. Mathlib
moves; yesterday's N1 is today's N0.
"""

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from lms.novelty.mathlib_search import (
    DiskCache,
    SearchBackend,
    SearchHit,
    StageOutcome,
    StatementQuery,
    declaration_count,
    default_backends,
    detect_mathlib_rev,
    extract_identifiers,
    name_tokens,
    probed_declaration_name,
)
from lms.novelty.vocabulary import (
    ProjectVocabulary,
    named_results,
    project_vocabulary,
)

__all__ = [
    "DECISIVE_CONFIDENCE",
    "NoveltyClassifier",
    "NoveltyLevel",
    "NoveltyResult",
    "classify_novelty",
    "measure_density",
]

# An N0 claim at or above this confidence short-circuits the ladder. An N1 at
# or above it is reported as decisive, but no N1 counts as novel without D4.
DECISIVE_CONFIDENCE = 0.8

# Confidence granted to an "absent from Mathlib" (N1) verdict, by how many
# search stages were actually able to run. All four stages empty is a strong
# absence claim; one stage empty is barely evidence at all.
_N1_CONFIDENCE_BY_STAGES = {4: 0.9, 3: 0.75, 2: 0.6, 1: 0.45, 0: 0.0}

# Weakest N0 evidence still worth flagging for human eyes: below decisive but
# above this floor the result is INCONCLUSIVE rather than N1.
_N0_CANDIDATE_FLOOR = 0.5

# A close on the first of several declarations. The probe tested only that one, so
# it can't call the file a re-derivation: the rest may be novel. Below decisive, so
# it reads INCONCLUSIVE and names what closed.
_FIRST_OF_SEVERAL_CLOSE = 0.7

# A semantic hit carrying the eponym the informal statement names. Plausible,
# never decisive: prose can name a result the formal statement only resembles.
_INFORMAL_NAME_MATCH = 0.7

# A semantic hit counts as a match when this share of its tokens appear in the
# statement, and it has enough tokens for that to say something. On the 2026-11-04
# density run, 0.8 moved 1 of the 4 N1 statements hand-read as open and 0.6 moved 3.
# A match can only reach INCONCLUSIVE, so the density still rests on human review of
# the candidates.
_SEMANTIC_MATCH_SHARE = 0.8
_SEMANTIC_MATCH_MIN_TOKENS = 3

# A hit this close by Jaccard, short of a match, is too good to ignore and too weak
# to move the statement. It stays N1 at no more than this confidence, below the
# decisive line, so it waits on review at Gate 4 and in the CVFN report alike.
_NEAR_HIT_JACCARD = 0.5
_NEAR_HIT_N1_CONFIDENCE = _N1_CONFIDENCE_BY_STAGES[3]


class NoveltyLevel(str, Enum):
    """Where a statement sits on the novelty ladder (machine-checkable part)."""

    N0 = "N0"
    N1 = "N1"
    INCONCLUSIVE = "INCONCLUSIVE"


@dataclass
class NoveltyResult:
    """Outcome of classifying one Lean statement.

    ``confidence`` is confidence *in the assigned level*. ``evidence`` names
    the matching Mathlib declarations for an N0 verdict so the claim is
    auditable; for N1 it names the stages that came up empty.
    """

    level: NoveltyLevel
    confidence: float
    evidence: list[str] = field(default_factory=list)
    mathlib_rev: str | None = None
    decisive_stage: str | None = None
    stages_available: list[str] = field(default_factory=list)
    stages_unavailable: list[str] = field(default_factory=list)
    # Why a stage did not search, or what it reported instead of hits —
    # e.g. the elaboration error that kept `exact?` from probing.
    stage_errors: dict[str, str] = field(default_factory=dict)
    # Names the statement takes from project modules, not Mathlib.
    outside_mathlib: list[str] = field(default_factory=list)
    # What semantic search returned, matched or not, for a D4 reviewer to check.
    candidates: list[str] = field(default_factory=list)

    @property
    def needs_review(self) -> bool:
        """True when the search itself was not decisive: INCONCLUSIVE, or a weak N1.

        Not what decides counting: during calibration no N1 counts without
        D4, decisive or not (`lms.gates.novelty`, `lms.accounting`).
        """
        if self.level is NoveltyLevel.INCONCLUSIVE:
            return True
        return self.level is NoveltyLevel.N1 and self.confidence < DECISIVE_CONFIDENCE

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level.value,
            "confidence": self.confidence,
            "evidence": self.evidence,
            "mathlib_rev": self.mathlib_rev,
            "decisive_stage": self.decisive_stage,
            "stages_available": self.stages_available,
            "stages_unavailable": self.stages_unavailable,
            "stage_errors": self.stage_errors,
            "outside_mathlib": self.outside_mathlib,
            "candidates": self.candidates,
            "needs_review": self.needs_review,
        }


def _hit_evidence(stage: str, hit: SearchHit) -> str:
    module = f" ({hit.module})" if hit.module else ""
    return f"{stage}: {hit.name}{module}"


def _word_tokens(identifiers: Iterable[str]) -> set[str]:
    """Word tokens of some identifiers, without single characters.

    A one-letter token is usually a binder (`K`, `L`), so counting it would let
    the drafter's choice of letter change a verdict.
    """
    return {t for ident in identifiers for t in name_tokens(ident) if len(t) > 1}


def _hit_tokens(hit: SearchHit) -> set[str]:
    return _word_tokens([hit.name, *extract_identifiers(hit.type_signature or "")])


def _is_match(hit_tokens: set[str], statement_tokens: set[str]) -> bool:
    """Whether the statement uses enough of a hit's tokens.

    Divides by the hit alone, because a long statement says nothing against a
    match: a whole file has far more tokens than the declaration it restates.
    """
    if len(hit_tokens) < _SEMANTIC_MATCH_MIN_TOKENS:
        return False
    shared = len(hit_tokens & statement_tokens)
    return shared / len(hit_tokens) >= _SEMANTIC_MATCH_SHARE


def _is_near(hit_tokens: set[str], statement_tokens: set[str]) -> bool:
    union = hit_tokens | statement_tokens
    if not union:
        return False
    return len(hit_tokens & statement_tokens) / len(union) >= _NEAR_HIT_JACCARD


class NoveltyClassifier:
    """Runs the search ladder and turns stage outcomes into a NoveltyResult.

    ``names_are_labels`` marks declaration names a drafter chose as labels
    (`ant_c06_discr_ne_zero`), which say nothing about the mathematics, so they
    take no part in scoring a match.
    """

    def __init__(
        self,
        backends: Sequence[SearchBackend],
        cache: DiskCache | None = None,
        mathlib_rev: str | None = None,
        project_dir: Path | str | None = None,
        names_are_labels: bool = False,
    ) -> None:
        self.backends = list(backends)
        self.cache = cache
        self.mathlib_rev = mathlib_rev
        # Where project modules a statement imports (`LMS.Foundation`) live.
        self.project_dir = project_dir
        self.names_are_labels = names_are_labels

    def classify(
        self,
        lean_statement: str,
        informal: str | None = None,
    ) -> NoveltyResult:
        query = StatementQuery.from_lean(lean_statement, informal=informal)
        vocabulary = project_vocabulary(lean_statement, self.project_dir)
        best_confidence = 0.0
        evidence: list[str] = []
        decisive_stage: str | None = None
        stages_available: list[str] = []
        stages_unavailable: list[str] = []
        stage_errors: dict[str, str] = {}
        candidates: list[str] = []
        near_hits: list[str] = []

        for backend in self.backends:
            outcome = self._run_stage(backend, query)
            if outcome.error:
                stage_errors[backend.stage] = outcome.error
            if not outcome.available:
                stages_unavailable.append(backend.stage)
                continue
            stages_available.append(backend.stage)
            if backend.stage == "semantic":
                candidates = [_hit_evidence("semantic", h) for h in outcome.hits]
                statement_tokens = self._statement_tokens(query)
                near_hits = [
                    _hit_evidence("semantic", h)
                    for h in outcome.hits
                    if _is_near(_hit_tokens(h), statement_tokens)
                ]
            confidence, stage_evidence = self._score(outcome, query)
            evidence.extend(stage_evidence)
            if confidence > best_confidence:
                best_confidence = confidence
                decisive_stage = backend.stage
            if best_confidence >= DECISIVE_CONFIDENCE:
                break

        result = self._verdict(
            best_confidence,
            evidence,
            decisive_stage,
            stages_available,
            stages_unavailable,
            stage_errors,
            vocabulary,
            near_hits,
        )
        result.candidates = candidates
        return result

    def _run_stage(self, backend: SearchBackend, query: StatementQuery) -> StageOutcome:
        key = None
        if self.cache is not None:
            key = DiskCache.key(
                backend.stage, backend.cache_query(query), self.mathlib_rev
            )
            cached = self.cache.get(key)
            # A probe's miss carries Lean's message as an error and is a real answer.
            # Elsewhere an error means a failed search, cached before those stopped
            # counting as searches that ran.
            if cached is not None and (
                not cached.error or backend.stage == "exact_probe"
            ):
                return cached
        outcome = backend.search(query)
        # Only genuine answers are cached: an unavailable backend today may be
        # available tomorrow (e.g. after `lake build` on the box).
        if self.cache is not None and key is not None and outcome.available:
            self.cache.put(key, outcome)
        return outcome

    def _statement_tokens(self, query: StatementQuery) -> set[str]:
        identifiers = extract_identifiers(query.lean_statement)
        if self.names_are_labels:
            identifiers = [ident for ident in identifiers if ident != query.name]
        elif query.name:
            identifiers.append(query.name)
        return _word_tokens(identifiers)

    def _score(
        self, outcome: StageOutcome, query: StatementQuery
    ) -> tuple[float, list[str]]:
        """Map one stage's outcome to (N0 confidence, evidence strings)."""
        if outcome.stage == "exact_probe":
            if not outcome.closed_by:
                return 0.0, []
            declarations = declaration_count(query.lean_statement)
            if declarations > 1:
                name = probed_declaration_name(query.lean_statement)
                return _FIRST_OF_SEVERAL_CLOSE, [
                    f"exact_probe: `{name}`, the first of {declarations} declarations, "
                    f"closed by `{outcome.closed_by}`"
                ]
            return 0.95, [f"exact_probe: closed by `{outcome.closed_by}`"]

        if not outcome.hits:
            return 0.0, []

        last = "" if self.names_are_labels else (query.name or "").split(".")[-1]
        statement_tokens = self._statement_tokens(query)

        eponyms = (
            named_results(query.informal, query.lean_statement)
            if outcome.stage == "semantic"
            else []
        )

        best = 0.0
        scored: list[tuple[float, str]] = []
        for hit in outcome.hits[:10]:
            hit_last = hit.name.split(".")[-1]
            # A name says nothing about the statement under it: a false
            # `add_comm` shares Mathlib's name. So a hit by name is evidence
            # for review, below decisive, as a semantic hit is.
            if outcome.stage == "name":
                score = 0.75 if hit_last == last else 0.7
            elif outcome.stage == "loogle":
                if hit_last == last:
                    score = 0.75
                elif last and last.lower() in hit.name.lower():
                    score = 0.7
                else:
                    score = 0.55
            else:  # semantic
                if hit_last == last:
                    score = 0.75
                elif _is_match(_hit_tokens(hit), statement_tokens):
                    score = 0.7
                else:
                    score = 0.3
                hit_name_tokens = set(name_tokens(hit.name))
                if any(e <= hit_name_tokens for e in eponyms):
                    score = max(score, _INFORMAL_NAME_MATCH)
            if score > best:
                best = score
            if score >= _N0_CANDIDATE_FLOOR:
                scored.append((score, _hit_evidence(outcome.stage, hit)))
        # Best match first: `evidence[0]` is what a D4 reviewer reads.
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return best, [e for _, e in scored[:5]]

    def _verdict(
        self,
        best_confidence: float,
        evidence: list[str],
        decisive_stage: str | None,
        stages_available: list[str],
        stages_unavailable: list[str],
        stage_errors: dict[str, str] | None = None,
        vocabulary: ProjectVocabulary | None = None,
        near_hits: Sequence[str] = (),
    ) -> NoveltyResult:
        vocabulary = vocabulary or ProjectVocabulary()
        if best_confidence >= DECISIVE_CONFIDENCE:
            level, confidence = NoveltyLevel.N0, best_confidence
        elif best_confidence >= _N0_CANDIDATE_FLOOR:
            # Plausible Mathlib match that no stage could confirm decisively.
            level, confidence = NoveltyLevel.INCONCLUSIVE, 0.5
            decisive_stage = None
        elif vocabulary:
            # Nothing found, by a search that could not have found it.
            level, confidence = NoveltyLevel.INCONCLUSIVE, 0.0
            decisive_stage = None
            evidence = [
                vocabulary.reason,
                f"not found by: {', '.join(stages_available) or 'none'}",
            ]
        else:
            n1_confidence = _N1_CONFIDENCE_BY_STAGES.get(len(stages_available), 0.0)
            if n1_confidence < _N0_CANDIDATE_FLOOR:
                # Too few stages could run for "not found" to mean anything.
                level, confidence = NoveltyLevel.INCONCLUSIVE, 0.0
                decisive_stage = None
                if not evidence:
                    evidence = [
                        f"insufficient search coverage: only {stages_available or 'none'} ran"
                    ]
            else:
                level, confidence = NoveltyLevel.N1, n1_confidence
                decisive_stage = None
                evidence = [f"not found by: {', '.join(stages_available)}"]
                if near_hits:
                    confidence = min(confidence, _NEAR_HIT_N1_CONFIDENCE)
                    evidence.extend(f"near hit: {h}" for h in near_hits)
        return NoveltyResult(
            level=level,
            confidence=confidence,
            evidence=evidence,
            mathlib_rev=self.mathlib_rev,
            decisive_stage=decisive_stage,
            stages_available=stages_available,
            stages_unavailable=stages_unavailable,
            stage_errors=stage_errors or {},
            outside_mathlib=list(vocabulary.names),
        )


def classify_novelty(
    lean_decl: str,
    *,
    project_dir: Path | str = "lean",
    cache_dir: Path | str | None = None,
    informal: str | None = None,
    classifier: NoveltyClassifier | None = None,
) -> NoveltyResult:
    """Classify one Lean declaration against Mathlib.

    Convenience wrapper that builds the default production ladder. Pass a
    ``classifier`` to reuse backends/cache across many statements (the density
    script does; so should any batch caller).
    """
    if classifier is None:
        cache = DiskCache(cache_dir) if cache_dir is not None else None
        classifier = NoveltyClassifier(
            default_backends(project_dir),
            cache=cache,
            mathlib_rev=detect_mathlib_rev(project_dir),
            project_dir=project_dir,
        )
    return classifier.classify(lean_decl, informal=informal)


def measure_density(
    doc: dict[str, Any],
    classifier: NoveltyClassifier,
) -> dict[str, Any]:
    """Classify every statement of an arc file and report N1 density.

    ``doc`` follows the arc-statements schema (see
    ``scripts/measure_n1_density.py``). The report carries the full confidence
    distribution, not just the mean: on a *density* measurement, systematic
    bias matters more than per-item error.
    """
    statements = doc.get("statements", [])
    results: list[dict[str, Any]] = []
    counts = {level: 0 for level in NoveltyLevel}
    decisive_n1 = 0
    review_queue: list[str] = []

    for stmt in statements:
        result = classifier.classify(
            stmt["lean_statement"],
            informal=stmt.get("informal"),
        )
        counts[result.level] += 1
        if result.level is NoveltyLevel.N1 and not result.needs_review:
            decisive_n1 += 1
        # Every N1 waits on D4, so a decisive one is queued too.
        if result.needs_review or result.level is NoveltyLevel.N1:
            review_queue.append(stmt["id"])
        results.append({"id": stmt["id"], "name": stmt.get("name"), **result.to_dict()})

    total = len(statements)
    buckets = {"0.0-0.2": 0, "0.2-0.4": 0, "0.4-0.6": 0, "0.6-0.8": 0, "0.8-1.0": 0}
    for r in results:
        c = min(r["confidence"], 0.999)
        low = int(c * 5) * 2
        buckets[f"{low / 10:.1f}-{(low + 2) / 10:.1f}"] += 1

    stages_per_statement = [len(r["stages_available"]) for r in results]
    n1_or_inconclusive = counts[NoveltyLevel.N1] + counts[NoveltyLevel.INCONCLUSIVE]

    return {
        "arc": doc.get("arc"),
        "source": doc.get("source"),
        "mathlib_rev": classifier.mathlib_rev,
        "total_statements": total,
        "counts": {level.value: n for level, n in counts.items()},
        # Every N1 label, decisive or not. Not a ceiling on novelty: a statement
        # that read INCONCLUSIVE may be novel too.
        "n1_density": (counts[NoveltyLevel.N1] / total) if total else 0.0,
        # The share the classifier cannot rule out as already in the library.
        "n1_or_inconclusive_density": (n1_or_inconclusive / total) if total else 0.0,
        # Only N1 labels the search reached at the decisive line. That says the
        # search found nothing, not that the statement is novel, so this bounds
        # nothing; during calibration no N1 counts without D4 either way.
        "n1_density_decisive": (decisive_n1 / total) if total else 0.0,
        # The ceiling on any N1 verdict this ladder can return. Below
        # DECISIVE_CONFIDENCE, a decisive density of 0 is a property of the
        # ladder, not a measurement.
        "stages_run": [b.stage for b in classifier.backends],
        "max_n1_confidence": _N1_CONFIDENCE_BY_STAGES.get(
            len(classifier.backends), 0.0
        ),
        # A configured stage may not have run on any statement. Reaching the
        # decisive line is necessary for a decisive N1, not sufficient: see
        # `n1_with_decisive_stages`.
        "max_n1_confidence_reached": max(
            (_N1_CONFIDENCE_BY_STAGES.get(n, 0.0) for n in stages_per_statement),
            default=0.0,
        ),
        "statements_by_stages_run": {
            str(n): count for n, count in sorted(Counter(stages_per_statement).items())
        },
        # N1s that ran enough stages to read decisive, with or without a near hit
        # holding them back. At zero, a decisive density of 0 tested nothing.
        "n1_with_decisive_stages": sum(
            1
            for r in results
            if r["level"] == NoveltyLevel.N1.value
            and _N1_CONFIDENCE_BY_STAGES.get(len(r["stages_available"]), 0.0)
            >= DECISIVE_CONFIDENCE
        ),
        "confidence_distribution": buckets,
        "needs_review": review_queue,
        "statements": results,
    }
