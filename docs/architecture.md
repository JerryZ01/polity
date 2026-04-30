# Architecture Diagrams

## 1. Three-Layer Hierarchy

```mermaid
graph TD
    User((User Goal)) --> Orch

    subgraph Layer0["Layer 0: Orchestrator"]
        Orch[Orchestrator]
        DA[Domain Analysis<br/>LLM + heuristic]
        TF[TaskForce Formation<br/>cross-domain teams]
        CV[Cross-Layer Verify<br/>5% sample + Judge]
        AT[Audit Trail]
        Orch --> DA
        Orch --> TF
        Orch --> CV
        Orch --> AT
    end

    Orch --> DC1
    Orch --> DC2
    Orch --> DC3

    subgraph Layer1["Layer 1: DomainCoords"]
        DC1[DomainCoord<br/>reasoning]
        DC2[DomainCoord<br/>code_gen]
        DC3[DomainCoord<br/>retrieval]
    end

    DC1 --> W1
    DC2 --> W2
    DC3 --> W3

    subgraph Layer2["Layer 2: Workers"]
        W1[Worker<br/>ReAct Loop]
        W2[Worker<br/>ReAct Loop]
        W3[Worker<br/>ReAct Loop]
    end

    style User fill:#4a9eff,color:#fff
    style Orch fill:#ff6b6b,color:#fff
    style DA fill:#ffd93d
    style TF fill:#ffd93d
    style CV fill:#ffd93d
    style AT fill:#ffd93d
    style DC1 fill:#6bff6b
    style DC2 fill:#6bff6b
    style DC3 fill:#6bff6b
    style W1 fill:#c9b1ff
    style W2 fill:#c9b1ff
    style W3 fill:#c9b1ff
```

## 2. Message Routing: Dual-Dimension + 4-Level Fallback

```mermaid
graph LR
    Sender((Sender)) --> Msg[Message<br/>domain=X, stream=Y]

    Msg --> R{Router}
    R -->|"Level 0: Exact (X,Y)"| Target[Target Agent]
    R -->|"Level 1: Approximate"| Similar[Similar Domain]
    R -->|"Level 2: Domain-only"| Domain[Any in Domain X]
    R -->|"Level 3: Escalate"| Orch[Orchestrator]

    style Sender fill:#4a9eff,color:#fff
    style Target fill:#6bff6b
    style Similar fill:#ffd93d
    style Domain fill:#ff8c42
    style Orch fill:#ff6b6b,color:#fff
```

## 3. Contract Lifecycle (FSM)

```mermaid
stateDiagram-v2
    [*] --> Created
    Created --> Active: assign
    Active --> Completed: finish
    Active --> Failed: error
    Active --> Cancelled: cancel
    Failed --> Active: retry
    Failed --> Cancelled: abandon
    Completed --> Verified: verify
    Verified --> [*]
    Completed --> [*]
    Cancelled --> [*]
```

## 4. Budget Enforcement Flow

```mermaid
sequenceDiagram
    participant W as Worker
    participant I as TokenBudgetInterceptor
    participant L as LLM API
    participant P as Parent Interceptor

    W->>I: check_before_call()
    alt budget available
        I-->>W: OK
        W->>L: chat(messages)
        L-->>W: LLMResponse
        W->>I: record_call(tokens_in, tokens_out)
        I->>P: propagate to parent
    else budget exhausted
        I-->>W: BudgetExhaustionError
        W->>W: handle error (escalate if CRITICAL)
    end
```

## 5. Escalation Guard: Four Defense Lines

```mermaid
graph TD
    E[Error from Worker] --> L1

    subgraph L1d["Line 1: Classification"]
        L1{CRITICAL type?}
        L1 -->|No| Block[BLOCK - Normal flow]
        L1 -->|Yes| L2
    end

    subgraph L2d["Line 2: Rate Limit"]
        L2{Within rate limit?}
        L2 -->|No| Block
        L2 -->|Yes| L3
    end

    subgraph L3d["Line 3: Reputation"]
        L3{Reputation score<br/>above threshold?}
        L3 -->|No| Block
        L3 -->|Yes| L4
    end

    subgraph L4d["Line 4: Circuit Breaker"]
        L4[Check breaker status]
        L4 --> Allow[ALLOW - Escalate to Orchestrator]
        L4 --> Block
    end

    style Block fill:#ff6b6b,color:#fff
    style Allow fill:#6bff6b
    style L1 fill:#ffd93d
    style L2 fill:#ffd93d
    style L3 fill:#ffd93d
    style L4 fill:#ffd93d
```

## 6. Full End-to-End Flow

```mermaid
sequenceDiagram
    actor User
    participant O as Orchestrator
    participant DC as DomainCoord
    participant W as Worker

    User->>O: handle_goal("Research X + write code")
    O->>O: _analyze_domains(goal) → {reasoning, code_gen}
    O->>O: create Contract

    alt cross-domain
        O->>O: form TaskForce
        O->>DC: Message(contract, members)
        DC->>W: delegate to Worker
    else single-domain
        O->>DC: Message(contract)
        DC->>W: delegate to Worker
    end

    loop ReAct
        W->>W: check_before_call()
        W->>W: LLM chat()
        W->>W: record_call()
        W->>W: FINAL ANSWER? → break
    end

    W->>DC: Report(result, summary, evidence)
    DC->>DC: LLM faithful compression
    DC->>O: compressed Report

    O->>O: cross_layer_verify(report)
    Note over O: 5% sample OR confidence<0.7 OR exceptions

    O->>O: LLM Judge: acceptable?
    O->>User: Report(result, summary, audit trail)
```
