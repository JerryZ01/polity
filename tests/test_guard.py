"""
Unit tests for guard.py: escalation channel abuse prevention.
"""

import time
import pytest
from src.guard import EscalationGuard, Verdict


class TestEscalationGuard:
    """Test the four defense lines against escalation abuse."""

    @pytest.fixture
    def guard(self):
        return EscalationGuard(
            max_escalations_per_hour=3,
            min_escalation_interval=0.0,  # no cooldown for testing
        )

    def test_critical_error_allowed(self, guard):
        """Security violations should be allowed to escalate."""
        can, reason = guard.can_escalate(
            "agent1",
            Exception("SecurityViolationError: API key leaked")
        )
        assert can is False  # Exception itself is not a SecurityViolationError
        # Let's use an actual error type name
        class SecurityViolationError(Exception):
            pass
        can, reason = guard.can_escalate("agent1", SecurityViolationError("leaked"))
        assert can is True
        assert reason == "ok"

    def test_normal_error_blocked(self, guard):
        """Regular exceptions should NOT be allowed to escalate."""
        can, reason = guard.can_escalate("agent1", ValueError("bad input"))
        assert can is False
        assert "not a CRITICAL error" in reason

    def test_rate_limit_enforced(self, guard):
        """Cannot exceed max escalations per hour."""
        guard.max_per_hour = 1

        class SecurityViolationError(Exception):
            pass

        can1, _ = guard.can_escalate("agent1", SecurityViolationError("first"))
        guard.record_escalation("agent1", "c1", SecurityViolationError("first"))

        can2, reason = guard.can_escalate("agent1", SecurityViolationError("second"))
        assert can2 is False
        assert "Rate limit" in reason

    def test_reputation_decay_on_false_alarm(self, guard):
        """False alarms reduce reputation."""
        class SecurityViolationError(Exception):
            pass

        guard.can_escalate("agent1", SecurityViolationError("test"))
        guard.record_escalation("agent1", "c1", SecurityViolationError("test"))

        # Initially 1.0
        assert guard.reputation("agent1") == 1.0

        # Audit as false alarm
        for record in guard.records:
            guard.audit(record, Verdict.FALSE_ALARM)

        assert guard.reputation("agent1") == 0.70  # 1.0 - 0.30

    def test_circuit_breaker_blocks_low_reputation(self, guard):
        """Agent with reputation below threshold gets blocked."""
        guard.agent_scores["agent1"] = 0.35

        class SecurityViolationError(Exception):
            pass

        can1, _ = guard.can_escalate("agent1", SecurityViolationError("test"))
        assert can1 is True  # Still above threshold

        # Push below threshold
        guard.agent_scores["agent1"] = 0.25

        can2, reason = guard.can_escalate("agent1", SecurityViolationError("test"))
        assert can2 is False
        assert "Reputation too low" in reason

    def test_multiple_false_alarms_trigger_block(self, guard):
        """Three false alarms should cause reputation to drop below threshold."""
        class SecurityViolationError(Exception):
            pass

        # Record 3 escalations
        for i in range(3):
            guard.can_escalate("agent1", SecurityViolationError(f"test{i}"))
            guard.record_escalation("agent1", f"c{i}", SecurityViolationError(f"test{i}"))

        # Audit all as false alarms
        for record in guard.records:
            guard.audit(record, Verdict.FALSE_ALARM)

        # 1.0 - 3*0.30 = 0.10
        assert guard.reputation("agent1") == pytest.approx(0.10)

        can, _ = guard.can_escalate("agent1", SecurityViolationError("another"))
        assert can is False

    def test_legitimate_escalations_increase_reputation(self, guard):
        """Correct escalations slightly improve reputation."""
        class SecurityViolationError(Exception):
            pass

        guard.can_escalate("agent1", SecurityViolationError("real"))
        guard.record_escalation("agent1", "c1", SecurityViolationError("real"))

        for record in guard.records:
            guard.audit(record, Verdict.LEGITIMATE)

        assert guard.reputation("agent1") > 1.0

    def test_unreviewed_escalations_in_stats(self, guard):
        """Unreviewed escalations appear in stats."""
        class SecurityViolationError(Exception):
            pass

        guard.can_escalate("agent1", SecurityViolationError("test"))
        guard.record_escalation("agent1", "c1", SecurityViolationError("test"))

        stats = guard.stats("agent1")
        assert stats["total"] == 1
        assert stats["unreviewed"] == 1
        assert stats["legitimate"] == 0
        assert stats["false_alarm"] == 0
