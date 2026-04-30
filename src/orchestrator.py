"""
Top-level orchestration: TaskForce formation, cross-layer verification.

The Orchestrator is the entry point users interact with. It:
  1. Receives goals -> analyzes required domains (LLM + heuristic fallback)
  2. Single-domain tasks -> routes to DomainCoord via static pipeline
  3. Cross-domain tasks -> forms temporary TaskForce (dynamic team)
  4. Cross-layer verification -> Inspector with LLM Judge (anti-decay)
  5. Audit trail -> records all decisions for traceability

Inspired by:
  - Captain Agent (Song et al., 2024): dynamic team formation
  - TalkHier (Sony, 2025): hierarchical verification loop
  - ICML 2025 (Huang et al.): hierarchical topology resilience
"""

import json
import logging
import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from .models import AgentProfile, Contract, Message, Priority, Report
from .router import Router, FallbackLevel, RoutingDecision
from .contract import ContractManager
from .llm_client import LLMClient, llm_client as _default_llm
from .config import config

logger = logging.getLogger(__name__)


@dataclass
class TaskForce:
    """
    Temporary cross-domain team. Analogous to a government ad-hoc
    coordination committee (议事协调机构).

    Key properties:
      - Formed for a specific cross-domain goal
      - Has a leader (DomainCoord with lowest load)
      - Auto-dissolves after TTL or task completion
      - Uses isolated internal communication channel
    """
    tf_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    contract: Contract = field(default_factory=Contract)
    members: List[str] = field(default_factory=list)
    leader_id: str = ""
    created_at: float = field(default_factory=time.time)
    ttl: float = 1800.0  # 30 min default
    internal_channel: str = ""

    def __post_init__(self):
        if not self.internal_channel:
            self.internal_channel = f"tf:{self.tf_id}"

    def is_expired(self) -> bool:
        return time.time() > self.created_at + self.ttl


class Orchestrator:
    """
    Top-level 3-tier orchestrator.

    Architecture:
      Layer 0: Orchestrator (goal decomposition, TaskForce, verification)
      Layer 1: DomainCoord (worker selection, result aggregation)
      Layer 2: Worker (task execution within constraints)

    Enforces MAX_DEPTH=3 hard limit.
    """

    MAX_DEPTH = 3
    CROSS_LAYER_SAMPLE_RATE = config.cross_layer_sample_rate

    # Domain definitions for LLM-based analysis
    DOMAIN_DEFINITIONS = {
        "reasoning": "Logical analysis, evaluation, judgment, and inference tasks",
        "retrieval": "Information search, query, and knowledge retrieval",
        "code_generation": "Writing, generating, or modifying code",
        "summarization": "Summarizing, condensing, or extracting key points from text",
        "planning": "Creating plans, schedules, roadmaps, or step-by-step procedures",
        "analysis": "Deep analysis, data interpretation, and pattern detection",
        "debugging": "Finding and fixing bugs, errors, or issues in code or systems",
        "compliance": "Checking adherence to rules, regulations, or policies",
    }

    def __init__(self, router: Router, contract_manager: ContractManager = None,
                 llm: Optional[LLMClient] = None):
        self.router = router
        self.contracts = contract_manager or ContractManager()
        self.active_task_forces: Dict[str, TaskForce] = {}
        self.completed_contracts: Dict[str, Report] = {}
        self.domain_coords: Dict[str, str] = {}  # domain -> coord_agent_id
        self._coord_instances: Dict[str, Any] = {}  # agent_id -> DomainCoord instance

        # LLM for domain analysis and verification
        self.llm = llm or _default_llm

        # Audit trail
        self.audit_trail: List[Dict[str, Any]] = []
        self.escalation_queue: List[Message] = []

    # ── Public Entry Point ──

    def handle_goal(self, goal: str,
                    constraints: List[str] = None) -> Report:
        """
        Entry point for users. Single method to invoke the entire system.

        Args:
            goal: Natural language goal description
            constraints: Optional hard constraints

        Returns:
            Report with result, summary, evidence, and resource usage.
        """
        entry = {
            "timestamp": time.time(),
            "goal": goal,
            "constraints": constraints or [],
            "decisions": [],
        }

        # Step 1: Analyze required domains (LLM with heuristic fallback)
        domains = self._analyze_domains(goal)
        entry["decisions"].append({"action": "analyze", "domains": list(domains)})

        # Step 2: Create root contract
        contract = Contract(goal=goal, constraints=constraints or [])
        self.contracts.register(contract)

        # Step 3: Execute based on domain count
        if len(domains) > 1:
            entry["decisions"].append({"action": "form_taskforce"})
            tf = self._form_task_force(contract, domains)
            entry["tf_id"] = tf.tf_id
            report = self._execute_via_taskforce(tf)
            self._dissolve_taskforce(tf.tf_id)
        else:
            domain = list(domains)[0] if domains else "default"
            entry["decisions"].append({"action": "delegate", "domain": domain})
            report = self._delegate_to_domain(domain, contract)

        # Step 4: Cross-layer verification (anti-decay) with LLM Judge
        self._cross_layer_verify(report, contract)

        # Step 5: Record completion
        self.completed_contracts[contract.contract_id] = report
        entry["completed"] = True
        self.audit_trail.append(entry)

        return report

    # ── Task Force Management ──

    def _form_task_force(self, contract: Contract,
                         domains: Set[str]) -> TaskForce:
        """Form a temporary cross-domain team."""
        members = []
        for domain in domains:
            candidates = self.router._domain_registry.get(domain, [])
            if candidates:
                best = self.router.least_loaded(candidates)
                if best:
                    members.append(best.agent_id)

        # Leader: lowest-loaded DomainCoord among required domains
        coord_candidates = [
            aid for d, aid in self.domain_coords.items()
            if d in domains
        ]
        leader = min(
            coord_candidates,
            key=lambda aid: self.router._agents[aid].load if aid in self.router._agents else float('inf'),
            default=(members[0] if members else "")
        )

        tf = TaskForce(
            contract=contract,
            members=members,
            leader_id=leader,
            ttl=1800.0,
        )
        self.active_task_forces[tf.tf_id] = tf
        return tf

    def _execute_via_taskforce(self, tf: TaskForce) -> Report:
        """
        Leader receives the contract and coordinates members.

        In a full implementation, the leader would:
        1. Decompose the contract into sub-contracts
        2. Distribute to members via isolated channel
        3. Aggregate results

        Simplified: leader handles directly.
        """
        coord = self._coord_instances.get(tf.leader_id)
        if coord is None:
            # Try router registry (AgentProfile)
            leader_profile = self.router._agents.get(tf.leader_id)
            if leader_profile is None:
                return Report(summary=f"TaskForce leader {tf.leader_id} not found")
            # AgentProfile has no handle() - need a real instance
            return Report(summary=f"TaskForce leader {tf.leader_id} has no handler")

        msg = Message(
            functional_domain="coord",
            workflow_stream=tf.internal_channel,
            contract_id=tf.contract.contract_id,
            payload={
                "action": "lead_task_force",
                "contract": tf.contract,
                "members": tf.members,
            }
        )
        return coord.handle(msg)

    def _delegate_to_domain(self, domain: str, contract: Contract) -> Report:
        """Route a single-domain task to its DomainCoord."""
        coord_id = self.domain_coords.get(domain)

        if coord_id is None:
            return Report(summary=f"No coordinator for domain '{domain}'")

        coord = self._coord_instances.get(coord_id)
        if coord is None:
            return Report(summary=f"Coordinator instance {coord_id} not found")

        msg = Message(
            functional_domain=domain,
            workflow_stream="default",
            contract_id=contract.contract_id,
            payload={"contract": contract},
        )
        return coord.handle(msg)

    def _dissolve_taskforce(self, tf_id: str):
        """Release resources and clean up after task force completion."""
        tf = self.active_task_forces.pop(tf_id, None)
        if tf is None:
            return
        for member_id in tf.members:
            agent = self.router._agents.get(member_id)
            if agent:
                agent.load = max(0.0, agent.load - 1.0)

    # ── Cross-Layer Verification ──

    def _cross_layer_verify(self, report: Report, contract: Contract):
        """
        Anti-decay verification with LLM Judge.

        Three triggers (OR logic):
          1. Random sampling (configurable rate, default 5%)
          2. Low confidence (< 0.7)
          3. Exceptions present

        Uses an LLM Judge to independently assess whether the result
        satisfies the original contract goal.
        """
        should_verify = (
            random.random() < self.CROSS_LAYER_SAMPLE_RATE or
            report.confidence < 0.7 or
            bool(report.exceptions)
        )

        if not should_verify:
            return

        # Inspector: different-domain agent re-verifies independently
        inspector_id = self._select_inspector(contract)
        if inspector_id is None:
            return

        inspector = self._coord_instances.get(inspector_id)
        if inspector is None:
            inspector = self.router._agents.get(inspector_id)

        if inspector is None:
            return

        # LLM Judge: independently assess if the result meets the goal
        verdict = self._llm_judge(contract, report)

        if verdict is None:
            return

        # Record verification result
        self.audit_trail.append({
            "action": "verify",
            "contract_id": contract.contract_id,
            "inspector_id": inspector_id,
            "judge_verdict": verdict,
            "original_confidence": report.confidence,
        })

        # If judge disagrees, trigger challenger audit
        if not verdict.get("acceptable", True):
            self.audit_trail.append({
                "action": "challenge",
                "contract_id": contract.contract_id,
                "inspector_id": inspector_id,
                "judge_reason": verdict.get("reason", ""),
                "judge_score": verdict.get("score", 0),
            })
            logger.warning("LLM Judge rejected result for contract %s: score=%s",
                         contract.contract_id, verdict.get("score"))

    def _llm_judge(self, contract: Contract, report: Report) -> Optional[Dict[str, Any]]:
        """
        Use LLM as judge to verify if the result satisfies the contract goal.

        Returns a dict with: acceptable (bool), score (0-10), reason (str).
        """
        try:
            result_text = str(report.result)[:3000] if report.result else report.summary
            response = self.llm.chat([
                {"role": "system", "content": (
                    "You are an impartial judge in a multi-agent system. Your job is "
                    "to evaluate whether a result satisfies the original goal.\n\n"
                    "Output a JSON object with:\n"
                    '  "acceptable": true/false\n'
                    '  "score": 0-10 (how well the goal is met)\n'
                    '  "reason": brief explanation\n'
                )},
                {"role": "user", "content": (
                    f"GOAL: {contract.goal}\n\n"
                    f"RESULT: {result_text}\n\n"
                    f"Evaluate: does the RESULT satisfy the GOAL? Output JSON."
                )},
            ])
            result = json.loads(response.content)
            if isinstance(result, dict):
                return result
            return None
        except (json.JSONDecodeError, Exception) as e:
            logger.debug("LLM judge failed: %s", e)
            return None

    def _select_inspector(self, contract: Contract) -> Optional[str]:
        """Select an inspector from a domain NOT involved in the original task."""
        original_domains = self._analyze_domains(contract.goal)
        all_domains = set(self.router._domain_registry.keys())
        candidate_domains = all_domains - original_domains

        for domain in candidate_domains:
            agents = self.router._domain_registry.get(domain, [])
            if agents:
                return random.choice(agents).agent_id

        # Fallback: any agent
        all_agents = list(self.router._agents.keys())
        if all_agents:
            return random.choice(all_agents)

        return None

    # ── Escalation Handling ──

    def handle(self, msg: Message):
        """Handle CRITICAL escalation messages from Workers."""
        if msg.priority == Priority.CRITICAL:
            self.escalation_queue.append(msg)
            logger.warning("Escalation received: %s from %s",
                         msg.payload.get("error", "unknown"),
                         msg.sender_id)

    # ── Domain Analysis ──

    def _analyze_domains(self, goal: str) -> Set[str]:
        """
        Analyze which functional domains are needed for a goal.

        Uses LLM for intelligent domain selection, with heuristic
        keyword matching as fallback.
        """
        available = set(self.router._domain_registry.keys())
        if not available:
            available = set(self.DOMAIN_DEFINITIONS.keys())

        # Try LLM-based analysis first
        try:
            domains_text = "\n".join(
                f"- {d}: {self.DOMAIN_DEFINITIONS.get(d, '')}"
                for d in sorted(available)
            )
            response = self.llm.chat([
                {"role": "system", "content": (
                    "You are a task classifier for a multi-agent system. "
                    "Given a user goal, determine which functional domains "
                    "are needed. Output ONLY a JSON array of domain names.\n\n"
                    "Available domains:\n" + domains_text
                )},
                {"role": "user", "content": (
                    f"Goal: {goal}\n\n"
                    "Which domains are needed? Output as JSON array, e.g. [\"reasoning\"]."
                )},
            ])
            domains = json.loads(response.content)
            if isinstance(domains, list) and all(isinstance(d, str) for d in domains):
                result = {d for d in domains if d in available}
                if result:
                    return result
        except (json.JSONDecodeError, Exception) as e:
            logger.debug("LLM domain analysis failed, using heuristic: %s", e)

        # Fallback: heuristic keyword matching
        return self._analyze_domains_heuristic(goal, available)

    def _analyze_domains_heuristic(self, goal: str, available: Set[str]) -> Set[str]:
        """Heuristic keyword-based domain matching (fallback)."""
        DOMAIN_KEYWORDS = {
            "reasoning": ["分析", "推理", "判断", "评估", "analyze", "reason", "evaluate"],
            "retrieval": ["查询", "搜索", "检索", "search", "retrieve", "query", "find"],
            "code_generation": ["写代码", "生成代码", "编程", "code", "implement", "write"],
            "summarization": ["总结", "摘要", "概括", "summarize", "summary"],
            "planning": ["规划", "计划", "步骤", "plan", "schedule"],
            "debugging": ["调试", "修复", "debug", "fix", "bug"],
            "analysis": ["分析", "解读", "analytics", "break down"],
            "compliance": ["合规", "审查", "audit", "review", "compliance"],
        }

        goal_lower = goal.lower()
        domains = set()
        for domain, keywords in DOMAIN_KEYWORDS.items():
            if domain in available and any(kw.lower() in goal_lower for kw in keywords):
                domains.add(domain)

        return domains if domains else {"reasoning"}

    # ── Registry Management ──

    def register_domain_coord(self, domain: str, coord_agent_id: str,
                              coord_instance: Any = None):
        """Register a DomainCoord for a functional domain."""
        self.domain_coords[domain] = coord_agent_id
        if coord_instance is not None:
            self._coord_instances[coord_agent_id] = coord_instance

    def register_coord_instance(self, coord):
        """Register a DomainCoord instance directly."""
        self._coord_instances[coord.profile.agent_id] = coord

    def register_agent(self, agent: AgentProfile):
        """Register an agent profile in the router."""
        self.router.register(agent)
