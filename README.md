# multi-agent-gov

**A multi-agent collaboration framework with governance patterns: dual-dimension routing, contract-based delegation, resource budget enforcement, and cross-layer verification.**

把公司管理制度搬到 AI Agent 协作上 — 有项目经理、有预算控制、有述职汇报、有纪委审计。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-60%20passed-green.svg)](./tests/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](./LICENSE)

---

## Architecture

```
                          ┌─────────────────────────────┐
                          │          USER GOAL           │
                          │  "Research quantum computing │
                          │   + summarize + write code"  │
                          └─────────────┬───────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                          LAYER 0: Orchestrator                              │
│                                                                             │
│  ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────┐    │
│  │  Domain Analysis  │   │  TaskForce Form  │   │  Cross-Layer Verify  │    │
│  │  LLM + heuristic  │──▶│  (cross-domain)  │──▶│  5% sample + Judge   │    │
│  │  fallback         │   │  temporary team  │   │  Inspector/Challenger│    │
│  └──────────────────┘   └──────────────────┘   └──────────────────────┘    │
│                                                                             │
│  Audit Trail: records every decision (domain selection, delegation, TF)     │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                   ▼
┌───────────────────────┐ ┌──────────────────┐ ┌────────────────────────┐
│   LAYER 1:            │ │   LAYER 1:       │ │   LAYER 1:             │
│   DomainCoord         │ │   DomainCoord    │ │   DomainCoord          │
│   (reasoning)         │ │   (code_gen)     │ │   (retrieval)          │
│                       │ │                  │ │                        │
│  ┌─────────────────┐  │ │ ┌──────────────┐ │ │ ┌──────────────────┐   │
│  │ Select Worker   │  │ │ │ Select Worker│ │ │ │ Select Worker    │   │
│  │ (least loaded)  │  │ │ │              │ │ │ │                  │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│           │           │ │        │         │ │          │             │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ Aggregate       │  │ │ │ Aggregate    │ │ │ │ Aggregate        │   │
│  │ Results         │  │ │ │ Results      │ │ │ │ Results          │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│           │           │ │        │         │ │          │             │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ LLM Compression │  │ │ │LLM Compr.    │ │ │ │ LLM Compression  │   │
│  │ (faithful)      │  │ │ │              │ │ │ │                  │   │
│  └─────────────────┘  │ │ └──────────────┘ │ │ └──────────────────┘   │
└───────────┬───────────┘ └────────┬─────────┘ └────────────┬───────────┘
            │                      │                        │
            ▼                      ▼                        ▼
┌───────────────────────┐ ┌──────────────────┐ ┌────────────────────────┐
│   LAYER 2:            │ │   LAYER 2:       │ │   LAYER 2:             │
│   Worker              │ │   Worker         │ │   Worker               │
│   (reasoning)         │ │   (code_gen)     │ │   (retrieval)          │
│                       │ │                  │ │                        │
│  ┌─────────────────┐  │ │ ┌──────────────┐ │ │ ┌──────────────────┐   │
│  │ ReAct Loop      │  │ │ │ ReAct Loop   │ │ │ │ ReAct Loop       │   │
│  │ Thought → Action │  │ │ │              │ │ │ │                  │   │
│  │ → Observation    │  │ │ │              │ │ │ │                  │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│           │           │ │        │         │ │          │             │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ Budget Check    │  │ │ │ Budget Check │ │ │ │ Budget Check     │   │
│  │ (before call)   │  │ │ │              │ │ │ │                  │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│           │           │ │        │         │ │          │             │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ Record Usage    │  │ │ │ Record Usage │ │ │ │ Record Usage     │   │
│  │ (after call)    │  │ │ │              │ │ │ │                  │   │
│  └─────────────────┘  │ │ └──────────────┘ │ │ └──────────────────┘   │
│                       │ │                  │ │                        │
│  EscalationGuard ────▶│ │  EscalationGuard │ │  EscalationGuard       │
│  (CRITICAL errors)    │ │                  │ │                        │
└───────────────────────┘ └──────────────────┘ └────────────────────────┘
```

**Hard constraint: MAX_DEPTH = 3** (research shows exponential reliability decay beyond 3 layers)

---

## Core Innovations

### 1. Dual-Dimension Routing（条块结合）

Messages carry two routing keys, matched by **intersection** (not broadcast):

```
Message = (functional_domain, workflow_stream)
          ↑                    ↑
        vertical              horizontal
      "what expertise"    "what workflow context"
```

4-level cascade fallback when intersection is empty:
```
Level 0: Exact intersection → Level 1: Approximate substitution
→ Level 2: Domain-only → Level 3: Orchestrator escalation
```

### 2. Contract-Based Delegation（目标责任制）

Delegate **what + constraints**, not **how**:

```python
contract = Contract(
    goal="Analyze breaking changes in Python 3.13",
    constraints=["Must cite sources", "Max 30s"],
    resource_budget={"max_tokens": 50000, "max_cost_usd": 1.0},
)
```

Enforces conservation law: sub-contracts cannot exceed parent budget.

### 3. Resource Budget Enforcement（运行时守恒）

```
┌──────────────────────────────────────────────────┐
│               TokenBudgetInterceptor              │
│                                                  │
│   check_before_call()  ──▶  Budget exhausted?    │
│         │                          │              │
│         ▼                          ▼              │
│    LLM API Call              Raise Error          │
│         │                                         │
│         ▼                                         │
│   record_call(tokens)  ──▶  Propagate to parent   │
│                                                  │
└──────────────────────────────────────────────────┘
```

All LLM calls flow through the interceptor. Nested tracking: child consumption propagates to parent → grandparent in real-time.

### 4. Escalation Abuse Prevention（异常直报防护）

Four defense lines against noisy agents:

```
1. Error Classification ──▶ Only CRITICAL types qualify
2. Rate Limiting      ──▶ Max N escalations per window
3. Reputation Scoring ──▶ False alarms reduce score
4. Circuit Breaker    ──▶ Low-reputation agents blocked
```

---

## Quick Start

### Mock Mode (no LLM required)

```bash
python examples/basic_usage.py
```

Runs 4 demos:
1. **Single-domain task** — Orchestrator → DomainCoord → Worker ReAct
2. **Cross-domain TaskForce** — temporary team for multi-domain goal
3. **Budget enforcement** — task rejected when `max_api_calls=0`
4. **Audit trail** — every decision recorded

### Real LLM Mode

```bash
# ollama
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5
python examples/basic_usage.py --real

# OpenAI
export OPENAI_API_KEY=sk-...
python examples/basic_usage.py --real
```

### Programmatic Usage

```python
from src.router import Router
from src.guard import EscalationGuard
from src.agents import Worker, DomainCoord
from src.orchestrator import Orchestrator
from src.llm_client import LLMClient
from src.models import AgentProfile

router, guard = Router(), EscalationGuard()
llm = LLMClient()

# Worker (Layer 2)
worker = Worker(
    AgentProfile("w1", functional_domains={"reasoning"}),
    router, guard, llm=llm
)

# DomainCoord (Layer 1)
coord = DomainCoord(
    AgentProfile("dc1", functional_domains={"coord"}),
    router, guard, domain="reasoning", llm=llm
)
coord.register_worker(worker)

# Orchestrator (Layer 0)
orchestrator = Orchestrator(router, llm=llm)
orchestrator.register_domain_coord("reasoning", "dc1", coord_instance=coord)

# Run
report = orchestrator.handle_goal("Explain quantum computing")
print(report.summary)
```

---

## Project Structure

```
multi-agent-gov/
├── pyproject.toml              # Dependencies: openai>=1.0
├── src/
│   ├── models.py               # Data models + LLMUsage/LLMResponse
│   ├── config.py               # Environment variable config
│   ├── llm_client.py           # OpenAI-compatible LLM client
│   ├── router.py               # Dual-dimension routing (4-level fallback)
│   ├── contract.py             # Contract lifecycle + conservation law
│   ├── interceptor.py          # Runtime budget tracking (wrap_llm_call)
│   ├── guard.py                # Escalation protection (4 defense lines)
│   ├── agents.py               # ReAct Worker + DomainCoord (LLM compress)
│   └── orchestrator.py         # Entry point (domain analysis + LLM judge)
├── tests/
│   ├── test_contract.py        # 10 tests: lifecycle + conservation
│   ├── test_guard.py           # 8 tests: 4 defense lines
│   ├── test_interceptor.py     # 9 tests: budget tracking + nesting
│   ├── test_router.py          # 10 tests: 4 fallback levels
│   └── test_llm_integration.py # 23 tests: full LLM integration
├── examples/
│   └── basic_usage.py          # Runnable example (mock + real)
├── experiments/
│   └── cross_domain_bench.py   # Benchmark framework
└── DESIGN.md                   # Full design document
```

---

## Configuration

All via environment variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | API endpoint |
| `LLM_API_KEY` | `ollama` | API key |
| `LLM_MODEL` | `gpt-4o-mini` | Model name |
| `DEFAULT_MAX_TOKENS` | `100000` | Default token budget |
| `DEFAULT_MAX_API_CALLS` | `50` | Default API call budget |
| `CROSS_LAYER_SAMPLE_RATE` | `0.05` | Verification sample rate |

---

## Running Tests

```bash
python -m pytest tests/ -v     # 60 tests
python -m pytest tests/ -q     # quiet mode
```

---

## Academic Foundations

| Concept | Source | Key Finding |
|---------|--------|-------------|
| Agent Contracts | Ye & Tan (2026) | 7-tuple formal model, 90% token reduction |
| MAST Failure Taxonomy | Berkeley/Cemri et al. (2025) | 36.9% failures from info misalignment |
| Hierarchical Resilience | Huang et al. (ICML 2025) | 5.5% drop vs 23.7% linear |
| TalkHier | Sony (2025) | Supervisor-Evaluator-Revisor, +11% accuracy |
| Captain Agent | Song et al. (2024) | Dynamic team formation, +21.94% |
| DyLAN | (2023-2024) | Inference-time agent selection, +13% on MATH |

---

## Comparison with Other Frameworks

| Framework | Core Approach | Governance |
|-----------|:------------:|:----------:|
| LangGraph | DAG-based pipeline | No |
| AutoGen | Free-form agent chat | No |
| CrewAI | Role-based hierarchy | No |
| **multi-agent-gov** | **Governance patterns** | **Budget, audit, escalation** |

The key difference: this framework treats multi-agent systems as **organizations** that need rules, not just communication channels.
