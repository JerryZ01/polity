"""
Escalation channel abuse prevention.

Four defense lines:
  1. Error classification: only CRITICAL-level errors can escalate
  2. Rate limiting: max N escalations per time window per agent
  3. Reputation scoring: agents who falsely escalate lose reputation
  4. Circuit breaker: agents with reputation below threshold are blocked

Design principle: allow urgent escalation, but hold agents accountable
for false alarms via async audit (human or LLM-judge).
"""

import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple


class Verdict(Enum):
    LEGITIMATE = auto()    # Escalation was justified
    FALSE_ALARM = auto()   # Normal problem marked as CRITICAL
    BORDERLINE = auto()    # Edge case


@dataclass
class EscalationRecord:
    agent_id: str
    timestamp: float
    contract_id: str
    error_type: str
    justification: str
    verdict: Optional[Verdict] = None


class EscalationGuard:
    """
    Guards the CRITICAL escalation channel against abuse.

    Online checks (lines 1-3): evaluated at escalation time.
    Offline audit (line 4): async evaluation of past escalations.
    """

    # Error types that qualify for CRITICAL escalation
    CRITICAL_ERROR_TYPES: Set[str] = {
        "SecurityViolationError",
        "SystemUnavailableError",
        "DataCorruptionError",
        "BudgetExhaustionError",
        "HarmfulOutputError",
    }

    # Reputation score adjustments per verdict
    REPUTATION_ADJUSTMENTS = {
        Verdict.LEGITIMATE: +0.05,
        Verdict.FALSE_ALARM: -0.30,
        Verdict.BORDERLINE: -0.05,
    }

    def __init__(
        self,
        max_escalations_per_hour: int = 3,
        min_escalation_interval: float = 120.0,
        reputation_threshold: float = 0.3,
        recovery_time: float = 3600.0,
        custom_critical_types: Set[str] = None,
    ):
        self.max_per_hour = max_escalations_per_hour
        self.min_interval = min_escalation_interval
        self.reputation_threshold = reputation_threshold
        self.recovery_time = recovery_time

        if custom_critical_types:
            self.CRITICAL_ERROR_TYPES = custom_critical_types

        self.records: List[EscalationRecord] = []
        self.agent_scores: Dict[str, float] = {}
        self._blocked: Set[str] = set()

    # ── Online Checks ──

    def can_escalate(self, agent_id: str,
                     error: Exception) -> Tuple[bool, str]:
        """
        Check whether an agent can use the CRITICAL escalation channel.
        Returns (allowed, reason).
        """
        error_type = type(error).__name__
        now = time.time()

        # Line 1: Error classification
        if error_type not in self.CRITICAL_ERROR_TYPES:
            return False, f"'{error_type}' is not a CRITICAL error type"

        # Line 2: Rate limiting
        recent = [r for r in self.records
                  if r.agent_id == agent_id and now - r.timestamp < 3600]
        if len(recent) >= self.max_per_hour:
            return False, f"Rate limit: {self.max_per_hour}/hour exceeded"

        if recent and now - recent[-1].timestamp < self.min_interval:
            remaining = int(self.min_interval - (now - recent[-1].timestamp))
            return False, f"Cooldown: {remaining}s remaining"

        # Line 3: Reputation check
        if agent_id in self._blocked:
            return False, "Agent is blocked (false-alarm history)"

        score = self.agent_scores.get(agent_id, 1.0)
        if score < self.reputation_threshold:
            return False, f"Reputation too low: {score:.2f} < {self.reputation_threshold}"

        return True, "ok"

    # ── Recording ──

    def record_escalation(self, agent_id: str, contract_id: str,
                          error: Exception):
        """Record a granted escalation for later audit."""
        record = EscalationRecord(
            agent_id=agent_id,
            timestamp=time.time(),
            contract_id=contract_id,
            error_type=type(error).__name__,
            justification=str(error)[:200],
        )
        self.records.append(record)

    # ── Offline Audit ──

    def audit(self, record: EscalationRecord, verdict: Verdict):
        """
        Post-hoc evaluation of an escalation (human or LLM-judge).

        Adjusts agent reputation and applies circuit breaker if needed.
        """
        record.verdict = verdict
        adjustment = self.REPUTATION_ADJUSTMENTS.get(verdict, 0)
        current = self.agent_scores.get(record.agent_id, 1.0)
        # Allow scores > 1.0 for consistently good agents; cap at 2.0 to avoid runaway
        new_score = max(0.0, min(2.0, current + adjustment))
        self.agent_scores[record.agent_id] = new_score

        # Line 4: Circuit breaker
        if new_score < self.reputation_threshold:
            self._blocked.add(record.agent_id)
            self._schedule_unblock(record.agent_id)

    def audit_by_error_type(self, agent_id: str, error_type: str,
                            verdict: Verdict):
        """Audit all un-audited escalations of a given error type for an agent."""
        for r in self.records:
            if r.agent_id == agent_id and r.error_type == error_type and r.verdict is None:
                self.audit(r, verdict)

    # ── Status Queries ──

    def is_blocked(self, agent_id: str) -> bool:
        return agent_id in self._blocked

    def reputation(self, agent_id: str) -> float:
        return self.agent_scores.get(agent_id, 1.0)

    def stats(self, agent_id: str) -> Dict[str, int]:
        """Count legit vs false escalations for an agent."""
        records = [r for r in self.records if r.agent_id == agent_id]
        return {
            "total": len(records),
            "legitimate": sum(1 for r in records if r.verdict == Verdict.LEGITIMATE),
            "false_alarm": sum(1 for r in records if r.verdict == Verdict.FALSE_ALARM),
            "borderline": sum(1 for r in records if r.verdict == Verdict.BORDERLINE),
            "unreviewed": sum(1 for r in records if r.verdict is None),
        }

    @property
    def false_alarm_rate(self) -> float:
        reviewed = [r for r in self.records if r.verdict is not None]
        if not reviewed:
            return 0.0
        false_count = sum(1 for r in reviewed if r.verdict == Verdict.FALSE_ALARM)
        return false_count / len(reviewed)

    # ── Internals ──

    def _schedule_unblock(self, agent_id: str):
        """Unblock agent after recovery period."""
        def unblock():
            time.sleep(self.recovery_time)
            self._blocked.discard(agent_id)
            # Restore to just above threshold
            self.agent_scores[agent_id] = max(
                self.agent_scores.get(agent_id, 0),
                self.reputation_threshold + 0.05
            )

        threading.Thread(target=unblock, daemon=True).start()
