"""
Core data models for the multi-agent-gov architecture.

Key concepts:
  - AgentProfile: dual-identity (functional domain + workflow stream)
  - Contract: constraint-based delegation (not instruction-based)
  - Message: dual-key routing (intersection matching)
  - Report: hierarchical result aggregation

Inspired by:
  - Agent Contracts (Ye & Tan, 2026): 7-tuple formal contract model
  - Berkeley MAST taxonomy (Cemri et al., 2025): failure mode classification
  - TalkHier (Sony, 2025): hierarchical verification patterns
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Set
from uuid import uuid4
import time


# ── LLM Response Models ──

@dataclass
class LLMUsage:
    """Token usage info, compatible with interceptor's _extract_usage."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass
class LLMResponse:
    """Standardized LLM response carrying content + usage."""
    content: str = ""
    usage: LLMUsage = field(default_factory=LLMUsage)
    model: str = ""
    finish_reason: str = ""

    @property
    def text(self) -> str:
        return self.content


# ── Agent Identity ──

@dataclass
class AgentProfile:
    """
    Each agent declares a dual-identity:
      - functional_domains: what I'm good at (vertical / "tiao")
      - workflow_streams: what workflows I participate in (horizontal / "kuai")
    """
    agent_id: str
    functional_domains: Set[str] = field(default_factory=set)
    workflow_streams: Set[str] = field(default_factory=set)
    capability: Dict[str, Any] = field(default_factory=dict)
    load: float = 0.0


# ── Priority Levels ──

class Priority(Enum):
    CRITICAL = 1   # Escalation channel: bypasses hierarchy
    HIGH = 2
    NORMAL = 3
    LOW = 4


# ── Contract: Constraint-based Delegation ──

@dataclass
class Contract:
    """
    Inspired by Agent Contracts 7-tuple (Ye & Tan, 2026):
      C = (I, O, S, R, T, Φ, Ψ)

    Orchestrator delegates via Contract: defines WHAT to achieve
    and CONSTRAINTS to respect, not HOW to achieve it.
    """
    contract_id: str = field(default_factory=lambda: str(uuid4()))
    goal: str = ""

    # --- Input/Output specs (I, O from Agent Contracts) ---
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None

    # --- Hard constraints (must satisfy) ---
    constraints: List[str] = field(default_factory=list)

    # --- Resource budget (R from Agent Contracts) ---
    resource_budget: Dict[str, float] = field(default_factory=lambda: {
        "max_tokens": 100000,
        "max_api_calls": 50,
        "max_iterations": 10,
        "max_cost_usd": 5.0,
        "max_duration_seconds": 300.0,
    })

    # --- Success criteria (Φ from Agent Contracts) ---
    verification: Optional[Dict[str, Any]] = None
    # e.g. {"type": "llm_judge", "prompt": "Verify: ..."}
    # or   {"type": "regex", "pattern": "..."}

    # --- Temporal bounds (T from Agent Contracts) ---
    deadline: Optional[float] = None

    # --- Termination conditions (Ψ from Agent Contracts) ---
    termination_conditions: List[str] = field(default_factory=list)
    # e.g. ["budget_exhausted", "unrecoverable_error", "cancelled"]

    # --- Hierarchy ---
    parent_contract_id: Optional[str] = None

    # --- Conservative resource tracking ---
    sub_contracts_allocated: Dict[str, float] = field(default_factory=dict)

    # --- Lifecycle ---
    status: str = "pending"  # pending -> assigned -> running -> done|failed|violated

    def can_allocate(self, resource: str, amount: float) -> bool:
        """Conservation law: sub-contracts cannot exceed parent budget."""
        limit = self.resource_budget.get(resource, float('inf'))
        used = sum(self.sub_contracts_allocated.get(r, 0)
                   for r in self.resource_budget
                   if r == resource)
        return used + amount <= limit

    def allocate(self, resource: str, amount: float):
        """Reserve resource for a sub-contract."""
        if not self.can_allocate(resource, amount):
            raise ValueError(
                f"Cannot allocate {amount} of '{resource}': "
                f"would exceed budget of {self.resource_budget.get(resource)}"
            )
        current = self.sub_contracts_allocated.get(resource, 0)
        self.sub_contracts_allocated[resource] = current + amount


# ── Message: Dual-Key Routing ──

@dataclass
class Message:
    """
    Messages carry dual routing keys:
      - functional_domain: primary key (tiao / vertical)
      - workflow_stream: secondary key (kuai / horizontal)

    Router finds agents matching BOTH keys (intersection).
    """
    msg_id: str = field(default_factory=lambda: str(uuid4()))
    functional_domain: str = ""
    workflow_stream: str = "default"
    contract_id: Optional[str] = None
    sender_id: str = ""
    payload: Any = None
    priority: Priority = Priority.NORMAL
    timestamp: float = field(default_factory=time.time)


# ── Report: Hierarchical Result ──

@dataclass
class Report:
    """
    Upward communication from Worker/DomainCoord to upper layer.
    Contains summary (information compression) and verifiable evidence.
    """
    contract_id: str = ""
    result: Any = None
    summary: str = ""
    confidence: float = 1.0
    evidence: List[Any] = field(default_factory=list)
    exceptions: List[str] = field(default_factory=list)
    resource_used: Dict[str, float] = field(default_factory=dict)


# ── Resource Usage Tracking ──

@dataclass
class ResourceUsage:
    """Tracks actual resource consumption during execution."""
    tokens_in: int = 0
    tokens_out: int = 0
    api_calls: int = 0
    iterations: int = 0
    cost_usd: float = 0.0
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None

    @property
    def total_tokens(self) -> int:
        return self.tokens_in + self.tokens_out

    @property
    def duration_seconds(self) -> float:
        t = self.end_time if self.end_time else time.time()
        return t - self.start_time
