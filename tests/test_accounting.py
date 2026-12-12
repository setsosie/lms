"""Tests for per-statement cost accounting (26Q3-HARN-05).

The invariant that matters: every token the society spends appears in the
ledger exactly once — attributed to a statement or to the overhead bucket —
so `sum(attempt tokens) == society.total_tokens_used`. Holds for all three
modes: flat, iterative, and committee (working groups).
"""

import json

import pytest

from lms.accounting import (
    DECISIVE_N1_CONFIDENCE,
    OVERHEAD_KEY,
    AttemptRecord,
    CostLedger,
    calculate_cvfn,
    cvfn_report,
    statement_key,
)
from lms.agent import Agent
from lms.artifacts import ArtifactLibrary
from lms.config import ProviderConfig
from lms.lean.interface import (
    LeanVerifier,
    VerificationResult,
    VerifierKind,
)
from lms.lean.mock import MockLeanVerifier
from lms.providers.base import (
    BaseLLMProvider,
    GenerationResponse,
    Message,
    TokenUsage,
)
from lms.society import Society


class MockProvider(BaseLLMProvider):
    """Mock LLM provider with fixed token usage per call."""

    name = "mock"

    def __init__(self, config: ProviderConfig, responses: list[str] | None = None):
        super().__init__(config)
        self.responses = responses or []
        self.call_count = 0

    async def generate(
        self,
        messages: list[Message],
        system_prompt: str | None = None,
        max_tokens: int | None = None,
    ) -> GenerationResponse:
        if self.responses:
            content = self.responses[self.call_count % len(self.responses)]
        else:
            content = "No artifacts proposed."
        self.call_count += 1
        usage = TokenUsage(input_tokens=100, output_tokens=50)
        return GenerationResponse(content=content, usage=usage, provider=self.name)


class StubLeanVerifier(LeanVerifier):
    """Accepts any code with Lean-grade provenance (see test_society)."""

    verifier_kind: VerifierKind = "real"

    async def verify(self, code: str) -> VerificationResult:
        return self._result(success=True, code=code)


ARTIFACT_RESPONSE = """
I'll prove a basic lemma about addition.

<artifact>
type: lemma
name: add_comm
description: Addition is commutative
lean: lemma add_comm (a b : Nat) : a + b = b + a := Nat.add_comm a b
references: []
</artifact>
"""


def make_society(n_agents=2, responses=None, verifier=None, tmp_path=None, **kwargs):
    config = ProviderConfig(api_key="test", model="test")
    provider = MockProvider(config, responses=responses)
    return Society(
        n_agents=n_agents,
        provider=provider,
        verifier=verifier if verifier is not None else MockLeanVerifier(),
        foundation_path=(tmp_path / "Foundation.lean") if tmp_path else None,
        **kwargs,
    )


class TestStatementKey:
    def test_source_anchor_wins(self):
        key = statement_key("0013", "lemma foo : True := trivial", "Some claim")
        assert key == "tag:0013"

    def test_lean_declaration_name(self):
        key = statement_key(
            None, "lemma add_comm (a b : Nat) : a + b = b + a := by omega", None
        )
        assert key == "decl:add_comm"

    def test_natural_language_slug(self):
        key = statement_key(None, None, "Addition is commutative!")
        assert key == "nl:addition-is-commutative"

    def test_nothing_identifiable_is_overhead(self):
        assert statement_key(None, None, None) == OVERHEAD_KEY
        assert statement_key(None, "-- just a comment", "") == OVERHEAD_KEY

    def test_stable_across_retries(self):
        first = statement_key(None, "theorem t1 : True := trivial", "x")
        retry = statement_key(None, "theorem t1 : True := by trivial", "x reworded")
        assert first == retry


class TestCostLedger:
    def rec(self, key="decl:foo", outcome="failed", **kw):
        defaults = dict(
            statement_key=key,
            agent_id="agent-0",
            generation=0,
            prompt_tokens=100,
            completion_tokens=50,
            wall_clock_s=1.5,
            outcome=outcome,
        )
        defaults.update(kw)
        return AttemptRecord(**defaults)

    def test_totals_and_overhead(self):
        ledger = CostLedger()
        ledger.record(self.rec())
        ledger.record_overhead("agent-1", 0, 10, 5, 0.1, outcome="no_artifact")
        assert ledger.total_tokens == 165
        assert ledger.overhead_tokens == 15

    def test_retry_chain_rolls_up(self):
        ledger = CostLedger()
        ledger.record(self.rec(outcome="failed", gate_failed="lean_verify"))
        ledger.record(self.rec(outcome="verified_lean"))
        ledger.record(self.rec(outcome="writeup"))
        costs = ledger.per_statement()
        assert costs["decl:foo"].attempts == 3
        assert costs["decl:foo"].tokens == 450
        assert costs["decl:foo"].verified is True
        assert ledger.gate_failure_histogram() == {"lean_verify": 1}

    def test_save_load_round_trip(self, tmp_path):
        ledger = CostLedger()
        ledger.record(self.rec(outcome="failed", gate_failed="lean_verify"))
        ledger.record_overhead("agent-1", 2, 10, 5, 0.1)
        path = tmp_path / "attempts.json"
        ledger.save(path)
        loaded = CostLedger.load(path)
        assert [r.to_dict() for r in loaded.records] == [
            r.to_dict() for r in ledger.records
        ]


class TestConservationFlat:
    """Flat (non-iterative) mode: propose + review spend all reach the ledger."""

    @pytest.mark.asyncio
    async def test_zero_artifact_responses_land_in_overhead(self, tmp_path):
        society = make_society(n_agents=2, tmp_path=tmp_path)
        await society.run_generation(0)

        assert society.total_tokens_used > 0
        assert society.ledger.total_tokens == society.total_tokens_used
        # Nothing identifiable was produced, so it is all overhead — the
        # exact spend that used to vanish from attribution entirely.
        assert society.ledger.overhead_tokens == society.total_tokens_used

    @pytest.mark.asyncio
    async def test_conservation_with_artifacts_and_reviews(self, tmp_path):
        society = make_society(
            n_agents=2, responses=[ARTIFACT_RESPONSE], tmp_path=tmp_path
        )
        await society.run_generation(0)

        assert society.ledger.total_tokens == society.total_tokens_used
        keys = {r.statement_key for r in society.ledger.records}
        assert "decl:add_comm" in keys
        outcomes = {r.outcome for r in society.ledger.records}
        assert "proposed" in outcomes
        assert "review" in outcomes

    @pytest.mark.asyncio
    async def test_wall_clock_recorded(self, tmp_path):
        society = make_society(n_agents=1, tmp_path=tmp_path)
        result = await society.run_generation(0)
        assert result.wall_clock_s > 0
        assert all(r.wall_clock_s >= 0 for r in society.ledger.records)


class TestConservationIterative:
    """Iterative mode: every call — attempts, retries, writeups — is ledgered."""

    @pytest.mark.asyncio
    async def test_conservation_on_success(self, tmp_path):
        society = make_society(
            n_agents=2,
            responses=[ARTIFACT_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        society.iterative_mode = True
        result = await society.run_generation(0)

        # attempt + writeup per agent, all 150 tokens each
        assert society.total_tokens_used == 2 * 2 * 150
        assert society.ledger.total_tokens == society.total_tokens_used
        assert society.ledger.overhead_tokens == 0
        outcomes = [r.outcome for r in society.ledger.records]
        assert outcomes.count("verified_lean") == 2
        assert outcomes.count("writeup") == 2
        assert result.wall_clock_s > 0

    @pytest.mark.asyncio
    async def test_zero_artifact_attempts_are_overhead_not_dropped(self, tmp_path):
        society = make_society(
            n_agents=1, verifier=StubLeanVerifier(), tmp_path=tmp_path
        )
        society.iterative_mode = True
        society.max_attempts = 2

        result = await society.run_generation(0)

        # Two calls parsed to nothing; the spend is real and recorded.
        assert society.total_tokens_used == 2 * 150
        assert society.ledger.total_tokens == society.total_tokens_used
        assert society.ledger.overhead_tokens == society.total_tokens_used
        assert all(r.outcome == "no_artifact" for r in society.ledger.records)
        assert result.artifacts_created == 0

    @pytest.mark.asyncio
    async def test_attempts_are_not_artifacts_created(self, tmp_path):
        """society.py used to count len(response.attempts) as created."""
        society = make_society(
            n_agents=2,
            responses=[ARTIFACT_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        society.iterative_mode = True
        result = await society.run_generation(0)

        # One final artifact per agent enters the library.
        assert result.artifacts_created == 2
        assert len(society.library) == 2
        # The attempts are reported separately, not as artifacts.
        assert result.attempts_total == 2
        for stats in society.artifacts_by_agent.values():
            assert stats["created"] == 1


class TestRetryAttribution:
    @pytest.mark.asyncio
    async def test_retry_chain_shares_a_statement_key(self):
        config = ProviderConfig(api_key="test", model="test")
        provider = MockProvider(config, responses=[ARTIFACT_RESPONSE])
        agent = Agent(id="agent-0", provider=provider, generation=1)
        ledger = CostLedger()

        calls = {"n": 0}

        async def verify_fn(code: str) -> VerificationResult:
            calls["n"] += 1
            if calls["n"] == 1:
                return VerificationResult(
                    success=False,
                    code=code,
                    verifier_kind="real",
                    verifier_id="test",
                    error="boom",
                )
            return VerificationResult(
                success=True, code=code, verifier_kind="real", verifier_id="test"
            )

        response = await agent.propose_iterative(
            library=ArtifactLibrary(),
            verify_fn=verify_fn,
            max_attempts=3,
            ledger=ledger,
        )

        assert response.success
        # failed attempt + verified attempt + writeup, one statement
        assert [r.outcome for r in ledger.records] == [
            "failed",
            "verified_lean",
            "writeup",
        ]
        assert len({r.statement_key for r in ledger.records}) == 1
        cost = ledger.per_statement()["decl:add_comm"]
        assert cost.attempts == 3
        assert cost.verified is True
        assert ledger.records[0].gate_failed == "lean_verify"
        # The whole chain is on the ledger, not just the success
        assert ledger.total_tokens == response.total_tokens


PANEL_RESPONSES = [
    """<proposal>
<rationale>One task, one group</rationale>
<assignments>
<group id="1" task="T1" priority="1">
Define the structure per Foundation.lean patterns
</group>
</assignments>
</proposal>""",
    "APPROVE",
    "APPROVE",
    "APPROVE",
]

GROUP_RESPONSES = [
    "Let's define Category.",  # chair opening
    """```lean
structure Category where
  Obj : Type
```""",  # researcher
    "CONSENSUS REACHED",  # chair summary
    """<artifact>
type: definition
name: Category
stacks_tag: T1
description: Category structure
lean: |
  structure Category where
    Obj : Type
</artifact>""",  # scribe
]

REVIEW_APPROVE = """<review>
decision: APPROVE
reasoning: Signature matches the task
</review>"""


def make_committee_society(tmp_path, responses, use_planning_panel=False):
    from lms.goals import Goal, StacksDefinition

    goal = Goal(
        name="Test Goal",
        description="Test",
        source="Test",
        definitions=[
            StacksDefinition(tag="T1", section="1.1", name="Category", content="..."),
        ],
    )
    society = make_society(
        n_agents=1,
        responses=responses,
        verifier=StubLeanVerifier(),
        tmp_path=tmp_path,
        goal=goal,
    )
    society.use_working_groups = True
    society.n_working_groups = 1
    society.use_planning_panel = use_planning_panel
    return society


class TestConservationCommittee:
    """Committee mode: panel, group sessions, and reviews all reach the ledger.

    Before this wiring, only the review stage was counted anywhere — the
    planning panel's and working groups' provider calls dropped their usage
    entirely, so committee-mode spend was invisible even to
    `society.total_tokens_used` and the token budget.
    """

    @pytest.mark.asyncio
    async def test_conservation_with_panel_groups_and_review(self, tmp_path):
        society = make_committee_society(
            tmp_path,
            PANEL_RESPONSES + GROUP_RESPONSES + [REVIEW_APPROVE],
            use_planning_panel=True,
        )
        result = await society.run_generation(0)

        # 4 panel + 4 group + 1 review + 1 coverage calls, 150 tokens each
        assert society.total_tokens_used == 10 * 150
        assert society.ledger.total_tokens == society.total_tokens_used
        assert result.tokens_used == society.total_tokens_used
        # Planning is the only overhead; everything else has a statement
        assert society.ledger.overhead_tokens == 4 * 150
        assert result.wall_clock_s > 0

    @pytest.mark.asyncio
    async def test_group_and_review_spend_attributed_to_task(self, tmp_path):
        society = make_committee_society(
            tmp_path, GROUP_RESPONSES + [REVIEW_APPROVE], use_planning_panel=False
        )
        await society.run_generation(0)

        assert society.ledger.total_tokens == society.total_tokens_used == 6 * 150
        by_outcome: dict[str, set[str]] = {}
        for r in society.ledger.records:
            by_outcome.setdefault(r.outcome, set()).add(r.statement_key)
        # The whole group session, its review and the coverage read of what
        # it verified are one statement's cost
        assert by_outcome["group_session"] == {"tag:T1"}
        assert by_outcome["review"] == {"tag:T1"}
        assert by_outcome["coverage"] == {"tag:T1"}
        cost = society.ledger.per_statement()["tag:T1"]
        assert cost.tokens == 6 * 150
        assert cost.attempts == 6
        assert all(r.wall_clock_s >= 0 for r in society.ledger.records)

    @pytest.mark.asyncio
    async def test_committee_spend_counts_against_budget(self, tmp_path):
        """The token budget used to be blind to panel and group spend."""
        from lms.society import BudgetExceeded

        society = make_committee_society(
            tmp_path, GROUP_RESPONSES + [REVIEW_APPROVE], use_planning_panel=False
        )
        society.max_tokens = 500  # Under one generation's committee spend

        await society.run_generation(0)
        with pytest.raises(BudgetExceeded):
            await society.run_generation(1)


class TestCVFN:
    def test_calculate_cvfn_undefined_at_zero(self):
        assert calculate_cvfn(1_000_000, 0) is None
        assert calculate_cvfn(1_000_000, 4) == 250_000

    @pytest.mark.asyncio
    async def test_report_on_fresh_run(self, tmp_path):
        society = make_society(
            n_agents=2,
            responses=[ARTIFACT_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        society.iterative_mode = True
        await society.run_generation(0)
        run_dir = tmp_path / "run"
        society.save(run_dir)

        report = cvfn_report(run_dir)
        assert report.ledger_present
        assert report.total_tokens == society.total_tokens_used
        assert report.verified_count == 2
        # No novelty labels yet (HARN-04), so the denominator is the
        # unfiltered verified count and says so.
        assert report.denominator_kind == "verified_lean_unfiltered"
        assert report.denominator == 2
        assert report.cvfn_tokens_per_statement == society.total_tokens_used / 2
        assert report.total_wall_clock_s > 0
        assert "CVFN" in report.format()

    def test_report_on_archived_run_without_ledger(self, tmp_path):
        """Runs predating the ledger fall back to society totals."""
        run_dir = tmp_path / "archived"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps(
                {
                    "n_agents": 15,
                    "generations": [
                        {"generation": 0, "artifacts_created": 60, "tokens_used": 100}
                    ],
                    "checkpoint": {
                        "current_generation": 5,
                        "total_tokens_used": 8_987_704,
                    },
                }
            )
        )
        (run_dir / "artifacts.json").write_text(
            json.dumps(
                {
                    "artifacts": [
                        {"id": "a1", "status": "verified_heuristic"},
                        {"id": "a2", "status": "failed"},
                    ]
                }
            )
        )

        report = cvfn_report(run_dir)
        assert not report.ledger_present
        assert report.total_tokens == 8_987_704
        # Mock-verified artifacts are not a CVFN denominator.
        assert report.verified_count == 0
        assert report.cvfn_tokens_per_statement is None
        assert "undefined" in report.format()
        assert report.status_histogram == {"verified_heuristic": 1, "failed": 1}

    def test_report_honors_novelty_labels(self, tmp_path):
        run_dir = tmp_path / "labelled"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps({"generations": [], "checkpoint": {"total_tokens_used": 900}})
        )
        (run_dir / "artifacts.json").write_text(
            json.dumps(
                {
                    "artifacts": [
                        {"id": "a1", "status": "verified_lean", "novelty_level": "N0"},
                        {"id": "a2", "status": "verified_lean", "novelty_level": "N2"},
                        {
                            "id": "a3",
                            "status": "failed",
                            "novelty_level": "N1",
                            "novelty_confidence": 0.9,
                        },
                    ]
                }
            )
        )

        report = cvfn_report(run_dir)
        assert report.verified_count == 2
        assert report.denominator_kind == "verified_novel"
        # Only verified AND novel counts; the N0 re-proof does not.
        assert report.denominator == 1
        assert report.cvfn_tokens_per_statement == 900

    def test_report_ingests_review_minutes(self, tmp_path):
        run_dir = tmp_path / "reviewed"
        run_dir.mkdir()
        (run_dir / "results.json").write_text(
            json.dumps({"generations": [], "checkpoint": {"total_tokens_used": 10}})
        )
        (run_dir / "artifacts.json").write_text(json.dumps({"artifacts": []}))
        (run_dir / "review_log.json").write_text(
            json.dumps(
                [
                    {"statement_key": "tag:0013", "minutes": 4.5},
                    {"statement_key": "tag:0014", "minutes": 3.0},
                ]
            )
        )

        report = cvfn_report(run_dir)
        assert report.review_minutes == 7.5


def write_run(run_dir, artifacts, goal=None):
    """A saved run directory with the given artifacts and, optionally, goal."""
    run_dir.mkdir()
    (run_dir / "results.json").write_text(
        json.dumps({"generations": [], "checkpoint": {"total_tokens_used": 1_000}})
    )
    (run_dir / "artifacts.json").write_text(json.dumps({"artifacts": artifacts}))
    if goal is not None:
        (run_dir / "goal.json").write_text(json.dumps(goal))
    return run_dir


DECISIVE_N1 = {
    "id": "a1",
    "status": "verified_lean",
    "novelty_level": "N1",
    "novelty_confidence": 0.9,
}

#: A statement D4 signed off as novel, the only kind that counts.
D4_VERDICT = {"id": "a1", "status": "verified_lean", "novelty_level": "N2"}


class TestCVFNNovelty:
    def test_no_n1_enters_the_denominator_without_d4(self, tmp_path):
        signed_off = {**D4_VERDICT, "id": "a5"}
        low = {**DECISIVE_N1, "id": "a2", "novelty_confidence": 0.75}
        unlabelled_confidence = {
            "id": "a3",
            "status": "verified_lean",
            "novelty_level": "N1",
        }
        inconclusive = {**DECISIVE_N1, "id": "a4", "novelty_level": "INCONCLUSIVE"}
        report = cvfn_report(
            write_run(
                tmp_path / "run",
                [DECISIVE_N1, low, unlabelled_confidence, inconclusive, signed_off],
            )
        )
        assert report.denominator == 1
        assert report.cvfn_tokens_per_statement == 1_000
        # Even the 0.90 N1 waits on D4 sign-off, rather than vanishing from the report.
        assert report.awaiting_review == 4
        assert "awaiting D4 review: 4" in report.format()

    def test_the_threshold_is_the_gates(self):
        from lms.novelty import DECISIVE_CONFIDENCE

        assert DECISIVE_N1_CONFIDENCE == DECISIVE_CONFIDENCE

    def test_a_goal_forbidding_mathlib_is_unmeasurable(self, tmp_path):
        goal = {
            "name": "stacks-ch4-phase1",
            "forbidden_imports": ["Mathlib.CategoryTheory"],
        }
        report = cvfn_report(write_run(tmp_path / "run", [D4_VERDICT], goal))
        assert report.cvfn_tokens_per_statement is None
        assert report.denominator_kind == "unmeasurable"
        assert "Mathlib.CategoryTheory" in report.unmeasurable_reason
        assert "unmeasurable" in report.format()

    def test_a_goal_without_forbidden_mathlib_is_measured(self, tmp_path):
        goal = {"name": "ant", "forbidden_imports": []}
        report = cvfn_report(write_run(tmp_path / "run", [D4_VERDICT], goal))
        assert report.cvfn_tokens_per_statement == 1_000
        assert report.unmeasurable_reason is None

    def test_a_goal_saved_before_the_field_existed_is_unchecked(self, tmp_path):
        """Goals saved before 2026-08-19 have no forbidden_imports key at all."""
        goal = {"name": "Stacks Chapter 4 FROM SCRATCH"}
        report = cvfn_report(write_run(tmp_path / "run", [D4_VERDICT], goal))
        assert report.goal_recorded is False
        assert "forbidden_imports unchecked" in report.format()

    def test_a_goal_with_nothing_forbidden_says_so_on_disk(self, tmp_path):
        from lms.goals import Goal

        Goal(name="g", description="", source="").save(tmp_path / "goal.json")
        saved = json.loads((tmp_path / "goal.json").read_text())
        assert "forbidden_imports" in saved
        assert saved["forbidden_imports"] is None

    def test_a_run_without_its_goal_says_so(self, tmp_path):
        report = cvfn_report(write_run(tmp_path / "run", [D4_VERDICT]))
        assert report.cvfn_tokens_per_statement == 1_000
        assert "goal.json missing" in report.format()


class TestLedgerPersistence:
    @pytest.mark.asyncio
    async def test_ledger_survives_save_and_load(self, tmp_path):
        society = make_society(n_agents=1, tmp_path=tmp_path)
        await society.run_generation(0)
        run_dir = tmp_path / "run"
        society.save(run_dir)

        assert (run_dir / "attempts.json").exists()

        config = ProviderConfig(api_key="test", model="test")
        resumed = Society.load(
            run_dir,
            provider=MockProvider(config),
            verifier=MockLeanVerifier(),
        )
        assert resumed.ledger.total_tokens == society.ledger.total_tokens
        assert len(resumed.ledger) == len(society.ledger)


def write_review_log(run_dir, entries):
    """D4 verdicts for a run, as the review log records them."""
    (run_dir / "review_log.json").write_text(json.dumps(entries))
    return run_dir


class TestD4VerdictsCount:
    """An N1 counts once D4 signs it off in the run's review log, and only then."""

    TAGGED_N1 = {**DECISIVE_N1, "stacks_tag": "003T"}

    def test_a_reviewed_n1_counts(self, tmp_path):
        run_dir = write_run(tmp_path / "run", [self.TAGGED_N1])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": "N1"}]
        )
        report = cvfn_report(run_dir)
        assert report.denominator == 1
        assert report.awaiting_review == 0

    def test_d4_calling_it_n0_keeps_it_out(self, tmp_path):
        run_dir = write_run(tmp_path / "run", [self.TAGGED_N1])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": "N0"}]
        )
        report = cvfn_report(run_dir)
        assert report.denominator == 0
        # Reviewed, so no longer waiting on D4.
        assert report.awaiting_review == 0

    def test_review_minutes_alone_are_no_verdict(self, tmp_path):
        run_dir = write_run(tmp_path / "run", [self.TAGGED_N1])
        write_review_log(run_dir, [{"statement_key": "tag:003T", "minutes": 2.0}])
        report = cvfn_report(run_dir)
        assert report.denominator == 0
        assert report.awaiting_review == 1
        assert report.review_minutes == 2.0


class TestD4VerdictKeys:
    """A verdict finds its artifact however the tag was quoted, and an unknown one is no verdict."""

    @pytest.mark.parametrize(
        ("artifact_tag", "logged_key"),
        [
            ("003T", 'tag:"003T"'),
            ('"003T"', "tag:003T"),
            ("003T ", "tag:003T"),
            ("003T", " tag:003T"),
        ],
    )
    def test_quotes_and_spaces_do_not_lose_a_verdict(
        self, tmp_path, artifact_tag, logged_key
    ):
        run_dir = write_run(
            tmp_path / "run", [{**DECISIVE_N1, "stacks_tag": artifact_tag}]
        )
        write_review_log(
            run_dir, [{"statement_key": logged_key, "novelty_verdict": "N1"}]
        )
        report = cvfn_report(run_dir)
        assert (report.denominator, report.awaiting_review) == (1, 0)

    def test_a_verdict_is_read_whatever_its_case(self, tmp_path):
        run_dir = write_run(tmp_path / "run", [{**DECISIVE_N1, "stacks_tag": "003T"}])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": " n1"}]
        )
        assert cvfn_report(run_dir).denominator == 1

    @pytest.mark.parametrize("verdict", ["INCONCLUSIVE", "maybe", "N9"])
    def test_an_unknown_verdict_leaves_it_awaiting_review(self, tmp_path, verdict):
        run_dir = write_run(tmp_path / "run", [{**DECISIVE_N1, "stacks_tag": "003T"}])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": verdict}]
        )
        report = cvfn_report(run_dir)
        assert (report.denominator, report.awaiting_review) == (0, 1)

    def test_n4_counts(self, tmp_path):
        run_dir = write_run(tmp_path / "run", [{**DECISIVE_N1, "stacks_tag": "003T"}])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": "N4"}]
        )
        assert cvfn_report(run_dir).denominator == 1


def gate(name, outcome):
    """One gate sub-check as `artifacts.json` records it."""
    return {
        "gate": name,
        "outcome": outcome,
        "passed": outcome == "passed",
        "reason": "test",
        "detail": None,
    }


class TestCVFNGates:
    """A FAILED gate keeps an artifact out of the denominator, whatever its status.

    The society leaves `status` at `verified_lean` when a post-compile gate
    fails (Lean did accept it), so status alone counted an artifact with an
    `axiom`, or with no named declaration, as a verified statement.
    """

    def test_a_novel_artifact_that_failed_a_gate_does_not_count(self, tmp_path):
        failed = {**D4_VERDICT, "gate_results": [gate("T4.axiom_decl", "failed")]}
        report = cvfn_report(write_run(tmp_path / "run", [failed]))
        assert report.verified_count == 1, "Lean did accept it"
        assert report.gate_failed_count == 1
        assert report.denominator == 0
        assert report.cvfn_tokens_per_statement is None
        assert "failed a gate:     1" in report.format()

    def test_a_run_without_novelty_labels_drops_it_too(self, tmp_path):
        bare = {
            "id": "a1",
            "status": "verified_lean",
            "gate_results": [gate("T2.named_declaration", "failed")],
        }
        report = cvfn_report(write_run(tmp_path / "run", [bare]))
        assert report.denominator_kind == "verified_lean_unfiltered"
        assert report.denominator == 0

    def test_inconclusive_still_counts(self, tmp_path):
        """`T2.duplicate` is inconclusive on every run without a duplicate checker."""
        ok = {
            **D4_VERDICT,
            "gate_results": [
                gate("T4.sorry", "passed"),
                gate("T2.duplicate", "inconclusive"),
            ],
        }
        report = cvfn_report(write_run(tmp_path / "run", [ok]))
        assert (report.denominator, report.gate_failed_count) == (1, 0)

    def test_a_gate_failed_n1_is_not_queued_for_d4(self, tmp_path):
        """D4 reviews what cleared gates 1-5 (calibration program, Phase D)."""
        failed = {**DECISIVE_N1, "gate_results": [gate("T4.native_decide", "failed")]}
        assert cvfn_report(write_run(tmp_path / "run", [failed])).awaiting_review == 0

    def test_a_d4_sign_off_does_not_count_the_gate_failed_duplicate(self, tmp_path):
        tagged = {**DECISIVE_N1, "stacks_tag": "003T"}
        duplicate = {
            **tagged,
            "id": "a2",
            "gate_results": [gate("T4.axiom_decl", "failed")],
        }
        run_dir = write_run(tmp_path / "run", [tagged, duplicate])
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": "N1"}]
        )
        assert cvfn_report(run_dir).denominator == 1


class TestCVFNDistinctStatements:
    """`denominator` stays an artifact count (ADR 0003); the per-statement count sits beside it."""

    def test_one_d4_sign_off_counts_each_duplicate_there_and_once_here(self, tmp_path):
        tagged = {**DECISIVE_N1, "stacks_tag": "003T"}
        run_dir = write_run(
            tmp_path / "run",
            [
                tagged,
                {**tagged, "id": "a2"},
                {**tagged, "id": "a3", "stacks_tag": '"003T"'},
            ],
        )
        write_review_log(
            run_dir, [{"statement_key": "tag:003T", "novelty_verdict": "N1"}]
        )
        report = cvfn_report(run_dir)
        assert report.denominator == 3
        assert report.cvfn_tokens_per_statement == 1_000 / 3
        assert report.denominator_distinct_statements == 1
        assert "3 (verified_novel), 1 distinct statements" in report.format()

    def test_untagged_artifacts_are_told_apart_by_declaration(self, tmp_path):
        foo = {
            "id": "a1",
            "status": "verified_lean",
            "lean_code": "theorem foo : True := trivial",
        }
        bar = {**foo, "id": "a2", "lean_code": "theorem bar : True := trivial"}
        report = cvfn_report(
            write_run(tmp_path / "run", [foo, {**foo, "id": "a3"}, bar])
        )
        assert (report.denominator, report.denominator_distinct_statements) == (3, 2)


AXIOM_RESPONSE = """
<artifact>
type: lemma
name: add_comm_ax
description: Addition is commutative, next to an axiom
lean: |
  axiom cheat : False
  theorem add_comm_ax (a b : Nat) : a + b = b + a := Nat.add_comm a b
references: []
</artifact>
"""


class TestLedgerRecordsGates:
    """The ledger says which statements verified, and why a gate blocked one, in every mode.

    Only the iterative loop's attempts carried a Lean outcome, so a flat or
    committee statement never read `verified`; and no attempt in any mode
    carried a post-compile gate's failure.
    """

    async def test_a_flat_statement_reads_verified(self, tmp_path):
        society = make_society(
            n_agents=1,
            responses=[ARTIFACT_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        await society.run_generation(0)
        assert society.ledger.per_statement()["decl:add_comm"].verified

    async def test_a_committee_statement_reads_verified(self, tmp_path):
        society = make_committee_society(tmp_path, GROUP_RESPONSES + [REVIEW_APPROVE])
        await society.run_generation(0)
        cost = society.ledger.per_statement()["tag:T1"]
        assert cost.verified
        # The gate record is not a call: attempts and tokens are untouched.
        # 4 group + 1 review + 1 coverage calls.
        assert cost.attempts == 6
        assert society.ledger.total_tokens == society.total_tokens_used

    async def test_an_iterative_statement_still_reads_verified(self, tmp_path):
        society = make_society(
            n_agents=1,
            responses=[ARTIFACT_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        society.iterative_mode = True
        await society.run_generation(0)
        assert society.ledger.per_statement()["decl:add_comm"].verified

    async def test_a_post_compile_gate_failure_reaches_the_ledger(self, tmp_path):
        society = make_society(
            n_agents=1,
            responses=[AXIOM_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        await society.run_generation(0)

        assert society.ledger.gate_failure_histogram() == {"T4.axiom_decl": 1}
        # Lean accepted it; that the gate failed is a separate fact.
        assert society.ledger.per_statement()["decl:add_comm_ax"].verified
        assert society.ledger.total_tokens == society.total_tokens_used

        run_dir = tmp_path / "run"
        society.save(run_dir)
        report = cvfn_report(run_dir)
        assert report.gate_failures == {"T4.axiom_decl": 1}
        assert (report.verified_count, report.denominator) == (1, 0)

    async def test_gate_records_survive_a_resume(self, tmp_path):
        society = make_society(
            n_agents=1,
            responses=[AXIOM_RESPONSE],
            verifier=StubLeanVerifier(),
            tmp_path=tmp_path,
        )
        await society.run_generation(0)
        run_dir = tmp_path / "run"
        society.save(run_dir)

        resumed = Society.load(
            run_dir,
            provider=MockProvider(ProviderConfig(api_key="test", model="test")),
            verifier=StubLeanVerifier(),
        )
        assert [g.to_dict() for g in resumed.ledger.gate_records] == [
            g.to_dict() for g in society.ledger.gate_records
        ]
        assert resumed.ledger.gate_failure_histogram() == {"T4.axiom_decl": 1}

    def test_a_ledger_saved_before_gate_records_still_loads(self, tmp_path):
        path = tmp_path / "attempts.json"
        path.write_text(json.dumps({"records": []}))
        assert CostLedger.load(path).gate_records == []
