# multi-agent-gov: Design Document

A multi-agent architecture inspired by governance patterns: dual-dimension
routing, contract-based delegation, dynamic team formation, and cross-layer
verification.

## Core Problem

Existing multi-agent frameworks (LangGraph, AutoGen, CrewAI) share three
structural gaps:

1. **Topology too simple**: static DAG or flat broadcast — no dual-dimension
   routing or dynamic team formation.
2. **No resource governance**: no formal budget enforcement. Agent Contracts
   (2026) documented a real $47,000 runaway-loop incident.
3. **Information decay**: Berkeley MAST (2025) found 36.9% of multi-agent
   failures come from inter-agent information misalignment.

## Architecture

```
Layer 0: Orchestrator
  - Receives user goals, analyzes required domains
  - Single-domain → routes to DomainCoord via static pipeline
  - Cross-domain → forms temporary TaskForce (dynamic team)
  - Cross-layer verification (Inspector/Challenger sampling)

Layer 1: DomainCoord
  - Selects best Worker in domain (least-loaded)
  - Aggregates results, generates compressed summaries
  - Handles Worker failures (retry/re-assign)

Layer 2: Worker
  - Executes Contracts within resource budgets
  - Reports results (summary + evidence) upward
  - CRITICAL errors → escalation guard → Orchestrator
```

Hard constraint: **MAX_DEPTH=3**. Research (Corti 2025, ICML 2025) shows
exponential reliability decay beyond 3 layers.

## Key Innovations

### 1. Dual-Dimension Routing (条块结合)

Messages carry two routing keys:
- `functional_domain` (条): what expertise is needed
- `workflow_stream` (块): what workflow context

Router matches using **intersection** (not broadcast or single-key).
When intersection is empty, a 4-level cascade fallback activates:
- Level 0: Exact intersection
- Level 1: Approximate (similar domain substitution)
- Level 2: Domain-only (functional priority)
- Level 3: Orchestrator escalation

### 2. Contract-Based Delegation (目标责任制)

Inspired by Agent Contracts (Ye & Tan, 2026) 7-tuple model:
```
C = (I, O, S, R, T, Φ, Ψ)
```

We delegate via Contract (what + constraints) not instructions (how):
```python
contract = Contract(
    goal="Analyze breaking changes in Python 3.13 for our codebase",
    constraints=["Must cite sources", "Max 30s"],
    resource_budget={"max_tokens": 50000, "max_cost_usd": 1.0},
    verification={"type": "llm_judge", "prompt": "Verify: ..."}
)
```

### 3. Dynamic Task Force (议事协调机构)

Cross-domain tasks automatically form temporary teams:
- Leader: lowest-loaded DomainCoord
- Members: one agent per required domain
- Isolated internal communication channel
- Auto-dissolves after TTL or completion

### 4. Cross-Layer Verification (抽样验证)

Three-trigger system (anti-information-decay):
1. 5% random sampling
2. Confidence < 0.7 → force verify
3. Exceptions present → force verify

Uses Inspector/Challenger patterns (ICML 2025) for independent re-verification.

### 5. Resource Budget Enforcement (运行时守恒)

TokenBudgetInterceptor wraps LLM calls, enforcing budgets at runtime.
Nested tracking ensures conservation law: child consumption propagates
to parent → grandparent in real-time.

### 6. Escalation Abuse Prevention (异常直报防护)

Four defense lines:
1. Error classification: only CRITICAL types qualify
2. Rate limiting: max N escalations per time window
3. Reputation scoring: false alarms reduce score
4. Circuit breaker: low-reputation agents blocked

Post-hoc audit (human or LLM-judge) adjusts reputation scores.

## Academic Foundations

| Concept | Source | Key Finding |
|---------|--------|-------------|
| Agent Contracts | Ye & Tan (2026) | 7-tuple formal model, 90% token reduction, zero conservation violations |
| MAST Failure Taxonomy | Berkeley/Cemri et al. (2025) | 14 failure modes, 36.9% from information misalignment |
| Hierarchical Resilience | Huang et al. (ICML 2025) | Hierarchical topology most robust (5.5% drop vs 23.7% linear) |
| TalkHier | Sony (2025) | Supervisor-Evaluator-Revisor loop, +11% accuracy |
| Captain Agent | Song et al. (2024) | Dynamic team formation, +21.94% improvement |
| DyLAN | (2023-2024) | Inference-time agent selection, +13% on MATH |
| RAPS | (2025) | Publish-subscribe agent routing with dual overlays |

## Project Structure

```
multi-agent-gov/
├── src/
│   ├── models.py          # Data models
│   ├── router.py          # Dual-dimension routing
│   ├── contract.py        # Contract lifecycle & conservation
│   ├── interceptor.py     # Runtime budget enforcement
│   ├── guard.py           # Escalation channel protection
│   ├── agents.py          # Worker & DomainCoord base classes
│   └── orchestrator.py    # Top-level orchestration
├── tests/
│   ├── test_router.py
│   ├── test_contract.py
│   ├── test_interceptor.py
│   └── test_guard.py
├── experiments/
│   └── cross_domain_bench.py
└── DESIGN.md              # This file
```

## Running Tests

```bash
cd multi-agent-gov
python -m pytest tests/ -v
```

## Open Problems

1. **Empty intersection fallback tuning**: similarity matrix needs empirical
   calibration. Wrong similarity scores cause routing degradation.
2. **Escalation audit**: requires human or LLM-judge for post-hoc evaluation.
   False positive tolerance needs domain-specific tuning.
3. **Resource monitoring depth**: interceptor only tracks LLM calls. Tool
   usage, network I/O, and compute time need separate monitoring.
4. **Empirical validation**: need actual benchmark runs against GAIA,
   SWE-bench Agent, or custom cross-domain tasks to quantify benefits.

## References

- Ye, Q. & Tan, J. (2026). "Agent Contracts: A Formal Framework for
  Resource-Bounded Autonomous AI Systems." arXiv:2601.08815.
- Cemri et al. (2025). "Why Do Multi-Agent LLM Systems Fail?"
  arXiv:2503.13657.
- Huang et al. (2025). "On the Resilience of LLM-Based Multi-Agent
  Collaboration with Faulty Agents." ICML 2025.
- Wang et al. (2025). "Talk Structurally, Act Hierarchically." arXiv:2502.11098.
- Song et al. (2024). "Adaptive In-Conversation Team Building for Language
  Model Agents." arXiv:2405.19425.
