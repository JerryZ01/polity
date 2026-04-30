"""
Basic usage example for multi-agent-gov.

Two modes:
  Mock mode (default):     python examples/basic_usage.py
  Real LLM mode:           LLM_BASE_URL=... LLM_MODEL=... python examples/basic_usage.py --real

Architecture:
  Orchestrator (Layer 0) → DomainCoord (Layer 1) → Worker (Layer 2)

Setup:
  # Local ollama
  export LLM_BASE_URL=http://localhost:11434/v1
  export LLM_MODEL=qwen2.5
  python examples/basic_usage.py --real

  # OpenAI
  export OPENAI_API_KEY=sk-...
  python examples/basic_usage.py --real
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.models import AgentProfile, Contract, LLMResponse, LLMUsage, Message, Report
from src.router import Router
from src.guard import EscalationGuard
from src.agents import Worker, DomainCoord
from src.orchestrator import Orchestrator, TaskForce


# ══════════════════════════════════════════════════════════════════════════════
# Mock LLM for demo (no API key needed)
# ══════════════════════════════════════════════════════════════════════════════

class MockLLM:
    """A simple LLM mock that returns realistic responses based on context."""

    def __init__(self, model="mock"):
        self.model = model

    def chat(self, messages, **kwargs):
        all_text = " ".join(m["content"] for m in messages)

        # Domain analysis (Orchestrator)
        if "Which domains are needed" in all_text:
            return self._respond_json(["reasoning"])

        # LLM judge verification
        if "evaluate whether a result satisfies" in all_text:
            return self._respond_json({
                "acceptable": True, "score": 8,
                "reason": "The result addresses the goal."
            })

        # Report compression (DomainCoord)
        if "report compressor" in all_text:
            return self._respond("Task completed successfully.")

        # Result summarization (Worker)
        if "Summarize the following result" in all_text:
            return self._respond("Task completed successfully as instructed.")

        # Normal task execution (Worker ReAct loop)
        return self._respond(
            "FINAL ANSWER: Resource budget enforcement is a mechanism that wraps "
            "every LLM call in a multi-agent system with a pre-check (budget remaining?) "
            "and post-record (tokens consumed). It enforces a conservation law: "
            "sub-contract consumption propagates to parent contracts in real-time, "
            "preventing runaway loops like the documented $47,000 incident."
        )

    def _respond(self, text):
        return LLMResponse(
            content=text,
            usage=LLMUsage(prompt_tokens=10, completion_tokens=len(text) // 4),
            model=self.model, finish_reason="stop",
        )

    def _respond_json(self, data):
        return LLMResponse(
            content=json.dumps(data),
            usage=LLMUsage(prompt_tokens=10, completion_tokens=20),
            model=self.model, finish_reason="stop",
        )


# ══════════════════════════════════════════════════════════════════════════════
# Setup
# ══════════════════════════════════════════════════════════════════════════════

def setup_orchestrator(use_real_llm=False):
    """Create and wire up all components. Returns orchestrator."""

    router = Router()
    guard = EscalationGuard(min_escalation_interval=0.0)

    # ── LLM client ──
    if use_real_llm:
        from src.llm_client import LLMClient
        base_llm = LLMClient()
        print(f"[real] LLM: {base_llm.model} @ {base_llm._client.base_url}")
    else:
        base_llm = MockLLM()
        print("[mock] Using mock LLM (no API calls)")

    # ── Agent profiles (registered in router for domain discovery) ──
    profiles = {
        "reasoning_1": AgentProfile(
            agent_id="reasoning_worker_1",
            functional_domains={"reasoning"},
            workflow_streams={"default", "analysis"},
        ),
        "code_1": AgentProfile(
            agent_id="code_worker_1",
            functional_domains={"code_generation"},
            workflow_streams={"default", "dev"},
        ),
        "retrieval_1": AgentProfile(
            agent_id="retrieval_worker_1",
            functional_domains={"retrieval"},
            workflow_streams={"default"},
        ),
    }
    for p in profiles.values():
        router.register(p)

    # ── Workers (Layer 2) ──
    workers = {
        "reasoning": Worker(profiles["reasoning_1"], router, guard, llm=base_llm),
        "code": Worker(profiles["code_1"], router, guard, llm=base_llm),
        "retrieval": Worker(profiles["retrieval_1"], router, guard, llm=base_llm),
    }

    # ── DomainCoords (Layer 1) ──
    coord_llm = base_llm  # reuse for compression calls
    coords = {}

    for domain in ["reasoning", "code_generation", "retrieval"]:
        agent_id = f"dc_{domain}"
        profile = AgentProfile(
            agent_id=agent_id,
            functional_domains={"coord"},
            workflow_streams={"default"},
        )
        coord = DomainCoord(profile, router, guard, domain=domain, llm=coord_llm)
        coords[domain] = coord

    # Register workers to their coords
    coords["reasoning"].register_worker(workers["reasoning"])
    coords["code_generation"].register_worker(workers["code"])
    coords["retrieval"].register_worker(workers["retrieval"])

    # ── Orchestrator (Layer 0) ──
    orchestrator = Orchestrator(router, llm=base_llm)

    for domain, coord in coords.items():
        orchestrator.register_domain_coord(
            domain, coord.profile.agent_id, coord_instance=coord
        )

    return orchestrator, workers, coords


# ══════════════════════════════════════════════════════════════════════════════
# Demos
# ══════════════════════════════════════════════════════════════════════════════

def demo_single_domain(orchestrator):
    """Single-domain task via Orchestrator.handle_goal()."""
    print("\n" + "=" * 60)
    print("DEMO 1: Single-Domain Task")
    print("=" * 60)

    goal = "Explain the concept of resource budget enforcement in AI agents"
    print(f"Goal: {goal}")

    report = orchestrator.handle_goal(goal)

    print(f"\nResult summary: {report.summary}")
    print(f"Tokens: {report.resource_used.get('tokens', 0)}")
    print(f"API calls: {report.resource_used.get('api_calls', 0)}")
    print(f"Exceptions: {report.exceptions}")
    return report


def demo_cross_domain(orchestrator, coords):
    """Cross-domain task via manual TaskForce formation."""
    print("\n" + "=" * 60)
    print("DEMO 2: Cross-Domain Task (TaskForce)")
    print("=" * 60)

    goal = ("Analyze the trade-offs between Python's asyncio and threading, "
            "then write example code demonstrating when to use each")
    print(f"Goal: {goal}")

    contract = Contract(goal=goal, constraints=["Must include runnable code"])
    orchestrator.contracts.register(contract)

    # Form TaskForce with both domains
    tf = TaskForce(
        contract=contract,
        members=["reasoning_worker_1", "code_worker_1"],
        leader_id="dc_reasoning",
        ttl=1800.0,
    )
    orchestrator.active_task_forces[tf.tf_id] = tf

    print(f"TaskForce: {tf.tf_id}")
    print(f"  Leader: dc_reasoning (reasoning)")
    print(f"  Members: reasoning_worker_1, code_worker_1")

    # Leader handles the contract
    msg = Message(
        functional_domain="coord",
        workflow_stream=tf.internal_channel,
        contract_id=contract.contract_id,
        payload={"action": "lead_task_force", "contract": contract, "members": tf.members},
    )
    report = coords["reasoning"].handle(msg)
    orchestrator._dissolve_taskforce(tf.tf_id)

    print(f"\nResult summary: {report.summary}")
    print(f"Tokens: {report.resource_used.get('tokens', 0)}")
    print(f"API calls: {report.resource_used.get('api_calls', 0)}")
    print("TaskForce dissolved")

    # Record in audit trail
    orchestrator.audit_trail.append({
        "timestamp": 0, "goal": goal,
        "decisions": [
            {"action": "analyze", "domains": ["reasoning", "code_generation"]},
            {"action": "form_taskforce", "tf_id": tf.tf_id},
        ],
    })
    return report


def demo_budget_enforcement(orchestrator, coords):
    """Budget enforcement: task with zero API call budget should fail."""
    print("\n" + "=" * 60)
    print("DEMO 3: Budget Enforcement")
    print("=" * 60)

    contract = Contract(
        goal="Explain quantum computing",
        resource_budget={"max_tokens": 100, "max_api_calls": 0},
    )

    msg = Message(functional_domain="reasoning", payload={"contract": contract})
    report = coords["reasoning"].handle(msg)

    print(f"Goal: {contract.goal}")
    print(f"Budget: max_api_calls=0 (no LLM calls allowed)")
    print(f"Result: {report.summary[:100]}")

    if report.exceptions:
        print(f"✓ Budget enforcement working: {report.exceptions[0][:80]}")


def demo_audit_trail(orchestrator):
    """Show the audit trail."""
    print("\n" + "=" * 60)
    print("DEMO 4: Audit Trail")
    print("=" * 60)

    for i, entry in enumerate(orchestrator.audit_trail):
        print(f"\nEntry {i}:")
        print(f"  Goal: {entry.get('goal', '')[:80]}")
        for d in entry.get("decisions", []):
            print(f"  → {json.dumps(d)}")


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    use_real = "--real" in sys.argv

    print("multi-agent-gov Framework Demo")
    print(f"Mode: {'REAL LLM' if use_real else 'MOCK (no API)'}")
    print(f"Use --real flag to connect to an OpenAI-compatible LLM backend")
    print()

    orchestrator, workers, coords = setup_orchestrator(use_real_llm=use_real)

    demo_single_domain(orchestrator)
    demo_cross_domain(orchestrator, coords)
    demo_budget_enforcement(orchestrator, coords)
    demo_audit_trail(orchestrator)

    print("\n" + "=" * 60)
    print("All demos completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
