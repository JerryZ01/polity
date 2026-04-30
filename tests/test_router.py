"""
Unit tests for router.py: dual-dimension routing and cascade fallback.
"""

import pytest
from src.models import AgentProfile, Message, Priority
from src.router import Router, FallbackLevel, RoutingDecision


class TestRouter:
    """Test dual-dimension routing with cascade fallback."""

    @pytest.fixture
    def router(self):
        r = Router()
        # Register agents with various domain/stream combos
        r.register(AgentProfile(
            agent_id="a1",
            functional_domains={"reasoning"},
            workflow_streams={"user_query"}
        ))
        r.register(AgentProfile(
            agent_id="a2",
            functional_domains={"retrieval", "reasoning"},
            workflow_streams={"user_query", "batch_job"}
        ))
        r.register(AgentProfile(
            agent_id="a3",
            functional_domains={"code_generation"},
            workflow_streams={"batch_job"}
        ))
        r.register(AgentProfile(
            agent_id="a4",
            functional_domains={"analysis"},
            workflow_streams={"report_gen"}
        ))
        return r

    def test_exact_intersection(self, router):
        """Level 0: exact match on both dimensions."""
        msg = Message(functional_domain="reasoning", workflow_stream="user_query")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.EXACT
        assert len(decision.candidates) == 2  # a1 and a2
        ids = {a.agent_id for a in decision.candidates}
        assert ids == {"a1", "a2"}

    def test_intersection_single_match(self, router):
        """Only one agent matches both dimensions."""
        msg = Message(functional_domain="retrieval", workflow_stream="batch_job")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.EXACT
        assert len(decision.candidates) == 1
        assert decision.candidates[0].agent_id == "a2"

    def test_empty_intersection_approximate_fallback(self, router):
        """
        Level 1 fallback: no exact match, find similar domain.
        "code_generation" ∩ "user_query" is empty, but "reasoning" is
        similar to "code_generation" (0.6) and has agents in "user_query".
        """
        msg = Message(functional_domain="code_generation", workflow_stream="user_query")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.APPROXIMATE
        assert "reasoning" in decision.reason
        # a1 and a2 are in reasoning ∩ user_query
        ids = {a.agent_id for a in decision.candidates}
        assert ids == {"a1", "a2"}

    def test_domain_only_fallback(self, router):
        """
        Level 2 fallback: no approximate match, fall back to domain-only.
        "analysis" ∩ "user_query" is empty, and analysis has no similarity
        to domains with user_query agents.
        """
        # Override similarity to avoid approximate match
        router.similarity = {}
        msg = Message(functional_domain="analysis", workflow_stream="user_query")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.DOMAIN_ONLY
        assert len(decision.candidates) == 1
        assert decision.candidates[0].agent_id == "a4"

    def test_orchestrator_escalation_when_no_domain(self, router):
        """
        Level 3 fallback: domain doesn't exist at all.
        """
        msg = Message(functional_domain="nonexistent", workflow_stream="user_query")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.ORCHESTRATOR
        assert len(decision.candidates) == 0

    def test_metrics_tracking(self, router):
        """RouterMetrics records all fallback decisions."""
        # Exact match
        msg1 = Message(functional_domain="reasoning", workflow_stream="user_query")
        router.route(msg1)

        # Approximate fallback
        msg2 = Message(functional_domain="code_generation", workflow_stream="user_query")
        router.route(msg2)

        # Domain-only fallback
        router.similarity = {}
        msg3 = Message(functional_domain="analysis", workflow_stream="user_query")
        router.route(msg3)

        assert router.metrics.fallback_counts[FallbackLevel.EXACT] == 1
        assert router.metrics.fallback_counts[FallbackLevel.APPROXIMATE] == 1
        assert router.metrics.fallback_counts[FallbackLevel.DOMAIN_ONLY] == 1
        assert router.metrics.exact_rate == 1/3

    def test_unregister(self, router):
        """Unregistering an agent removes it from routing."""
        router.unregister("a1")
        msg = Message(functional_domain="reasoning", workflow_stream="user_query")
        decision = router.route(msg)

        assert decision.level == FallbackLevel.EXACT
        assert len(decision.candidates) == 1
        assert decision.candidates[0].agent_id == "a2"

    def test_least_loaded(self, router):
        """least_loaded picks agent with minimum load."""
        router._agents["a1"].load = 3.0
        router._agents["a2"].load = 1.0

        candidates = [router._agents["a1"], router._agents["a2"]]
        best = router.least_loaded(candidates)

        assert best.agent_id == "a2"
