"""
Dual-dimension message router with cascade fallback.

Core innovation: messages route via intersection of TWO dimensions
(functional_domain ∩ workflow_stream), not broadcast or single-key.

When intersection is empty, a 4-level cascade fallback activates:
  Level 0: Exact intersection (ideal)
  Level 1: Approximate (similar-domain substitution)
  Level 2: Domain-only (functional priority)
  Level 3: Orchestrator escalation (human/supervisor decision)

Related work:
  - RAPS (2025): publish-subscribe with content-based routing
  - CBDLO (2018): dual-layer overlay topology
"""

from collections import defaultdict, Counter
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Dict, List, Optional, Set, Tuple

from .models import AgentProfile, Message


class FallbackLevel(Enum):
    EXACT = 0
    APPROXIMATE = 1
    DOMAIN_ONLY = 2
    ORCHESTRATOR = 3


@dataclass
class RoutingDecision:
    """Result of a routing operation with transparency about fallback used."""
    candidates: List[AgentProfile]
    level: FallbackLevel
    reason: str


@dataclass
class RouterMetrics:
    """
    Tracks fallback frequency to detect systemic routing issues.
    When a (domain, stream) pair generates >10 fallbacks in 24h,
    it signals the need to re-register agents.
    """
    fallback_counts: Dict[FallbackLevel, int] = field(
        default_factory=lambda: defaultdict(int))
    empty_intersections: List[Tuple[str, str, float]] = field(
        default_factory=list)

    def record(self, decision: RoutingDecision, msg: Message):
        self.fallback_counts[decision.level] += 1
        if decision.level != FallbackLevel.EXACT:
            self.empty_intersections.append(
                (msg.functional_domain, msg.workflow_stream, msg.timestamp))

    def should_adjust_registry(self) -> List[Tuple[str, str, int]]:
        """Return (domain, stream) pairs with excessive fallbacks."""
        recent = [(d, s) for d, s, t in self.empty_intersections
                  if t > __import__('time').time() - 86400]
        pair_counts = Counter(recent)
        return [(d, s, c) for (d, s), c in pair_counts.items() if c > 10]

    @property
    def exact_rate(self) -> float:
        total = sum(self.fallback_counts.values())
        return self.fallback_counts[FallbackLevel.EXACT] / total if total else 1.0


class Router:
    """
    Dual-key message router.

    Registration: agents declare functional_domains and workflow_streams.
    Routing: matches domain ∩ stream intersection, with cascade fallback.
    """

    # Predefined domain similarity scores.
    # In production, this would be learned or LLM-assessed.
    DEFAULT_SIMILARITY: Dict[Tuple[str, str], float] = {
        ("reasoning", "analysis"): 0.8,
        ("reasoning", "code_generation"): 0.6,
        ("reasoning", "planning"): 0.7,
        ("retrieval", "knowledge_graph"): 0.9,
        ("retrieval", "search"): 0.85,
        ("code_generation", "debugging"): 0.9,
        ("code_generation", "refactoring"): 0.8,
        ("analysis", "summarization"): 0.7,
        ("reasoning", "compliance"): 0.5,
        ("reasoning", "legal"): 0.4,
    }

    def __init__(self, similarity_matrix: Dict[Tuple[str, str], float] = None):
        self._domain_registry: Dict[str, List[AgentProfile]] = defaultdict(list)
        self._stream_registry: Dict[str, List[AgentProfile]] = defaultdict(list)
        self._agents: Dict[str, AgentProfile] = {}
        self.similarity = similarity_matrix or dict(self.DEFAULT_SIMILARITY)
        self.metrics = RouterMetrics()

    # ── Registration ──

    def register(self, agent: AgentProfile):
        """Register an agent in both dimensional registries."""
        self._agents[agent.agent_id] = agent
        for domain in agent.functional_domains:
            self._domain_registry[domain].append(agent)
        for stream in agent.workflow_streams:
            self._stream_registry[stream].append(agent)

    def unregister(self, agent_id: str):
        """Remove agent from all registries."""
        agent = self._agents.pop(agent_id, None)
        if agent is None:
            return
        for domain in agent.functional_domains:
            self._domain_registry[domain] = [
                a for a in self._domain_registry[domain]
                if a.agent_id != agent_id
            ]
        for stream in agent.workflow_streams:
            self._stream_registry[stream] = [
                a for a in self._stream_registry[stream]
                if a.agent_id != agent_id
            ]

    # ── Routing ──

    def route(self, msg: Message) -> RoutingDecision:
        """Route a message with 4-level cascade fallback."""
        domain = msg.functional_domain
        stream = msg.workflow_stream

        # Level 0: Exact intersection
        exact = self._intersection(domain, stream)
        if exact:
            decision = RoutingDecision(exact, FallbackLevel.EXACT,
                                       f"exact: {domain} ∩ {stream}")
            self.metrics.record(decision, msg)
            return decision

        # Level 1: Approximate (domain substitution)
        similar = self._find_similar_domains(domain, threshold=0.5)
        for sim_domain, sim_score in similar:
            approx = self._intersection(sim_domain, stream)
            if approx:
                decision = RoutingDecision(
                    approx, FallbackLevel.APPROXIMATE,
                    f"approx: {domain}→{sim_domain} (similarity={sim_score:.2f})"
                )
                self.metrics.record(decision, msg)
                return decision

        # Level 2: Domain-only (functional priority)
        domain_candidates = self._domain_registry.get(domain, [])
        if domain_candidates:
            decision = RoutingDecision(
                domain_candidates, FallbackLevel.DOMAIN_ONLY,
                f"domain-only: '{domain}' (stream '{stream}' ignored)"
            )
            self.metrics.record(decision, msg)
            return decision

        # Level 3: Orchestrator escalation
        decision = RoutingDecision(
            [], FallbackLevel.ORCHESTRATOR,
            f"unroutable: no handler for '{domain}'"
        )
        self.metrics.record(decision, msg)
        return decision

    def route_by_capability(self, domain: str, capability_key: str,
                            min_value: float) -> List[AgentProfile]:
        """Find agents in a domain with a minimum capability level."""
        candidates = self._domain_registry.get(domain, [])
        return [
            a for a in candidates
            if a.capability.get(capability_key, 0) >= min_value
        ]

    def least_loaded(self, candidates: List[AgentProfile]) -> Optional[AgentProfile]:
        """Pick the agent with the lowest current load."""
        if not candidates:
            return None
        return min(candidates, key=lambda a: a.load)

    # ── Internals ──

    def _intersection(self, domain: str, stream: str) -> List[AgentProfile]:
        """Find agents belonging to BOTH domain AND stream."""
        domain_set = {a.agent_id for a in self._domain_registry.get(domain, [])}
        stream_set = {a.agent_id for a in self._stream_registry.get(stream, [])}
        common = domain_set & stream_set
        return [self._agents[aid] for aid in common]

    def _find_similar_domains(self, target: str,
                              threshold: float) -> List[Tuple[str, float]]:
        """Return domains similar to target, sorted by descending similarity."""
        matches = []
        for (a, b), sim in self.similarity.items():
            if a == target and sim >= threshold:
                matches.append((b, sim))
            elif b == target and sim >= threshold:
                matches.append((a, sim))
        matches.sort(key=lambda x: x[1], reverse=True)
        return matches

    def _similarity(self, a: str, b: str) -> float:
        if a == b:
            return 1.0
        return self.similarity.get((a, b), self.similarity.get((b, a), 0.0))
