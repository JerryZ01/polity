# multi-agent-gov

**将公司治理模式引入多 Agent 协作：双维度路由、契约委托、资源预算强制、跨层验证。**

> 把公司管理制度搬到 AI Agent 协作上 — 有项目经理、有预算控制、有述职汇报、有纪委审计。

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Tests](https://img.shields.io/badge/tests-60%20passed-green.svg)](./tests/)

---

## 一句话解释

你有三个 AI 一起干活 — 一个管调度、一个管分工、一个管执行。每花一分钱都记账，汇报要过审计，乱报警告会被扣分。这套制度来自公司治理的实战经验。

---

## 架构总览

```
                          ┌─────────────────────────────┐
                          │          用户目标             │
                          │   "研究量子计算进展 +          │
                          │    总结3个突破 + 写模拟代码"   │
                          └─────────────┬───────────────┘
                                        │
                                        ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                    第 0 层：编排器 (Orchestrator)                             │
│                                                                             │
│  ┌──────────────────┐   ┌──────────────────┐   ┌──────────────────────┐    │
│  │  领域分析         │   │  组建专项工作组    │   │  跨层抽查验证         │    │
│  │  LLM + 关键词兜底 │──▶│  (跨领域任务)     │──▶│  5%抽样 + LLM法官     │    │
│  └──────────────────┘   └──────────────────┘   └──────────────────────┘    │
│                                                                             │
│  审计追踪：记录每一步决策（领域选择、委托/组队、验证结果）                       │
└─────────────────────────────────────┬───────────────────────────────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    ▼                 ▼                   ▼
┌───────────────────────┐ ┌──────────────────┐ ┌────────────────────────┐
│   第 1 层：领域协调器   │ │ 第 1 层：领域协调器│ │ 第 1 层：领域协调器     │
│   DomainCoord         │ │ DomainCoord      │ │ DomainCoord           │
│   (推理分析)           │ │ (代码生成)        │ │ (信息检索)             │
│                       │ │                  │ │                        │
│  ┌─────────────────┐  │ │ ┌──────────────┐ │ │ ┌──────────────────┐   │
│  │ 选人(负载最低)   │  │ │ │选人(负载最低) │ │ │ │选人(负载最低)    │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ 汇总结果         │  │ │ │ 汇总结果      │ │ │ │ 汇总结果          │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ 忠实压缩(LLM)    │  │ │ │忠实压缩(LLM) │ │ │ │忠实压缩(LLM)     │   │
│  └─────────────────┘  │ │ └──────────────┘ │ │ └──────────────────┘   │
└───────────┬───────────┘ └────────┬─────────┘ └────────────┬───────────┘
            │                      │                        │
            ▼                      ▼                        ▼
┌───────────────────────┐ ┌──────────────────┐ ┌────────────────────────┐
│   第 2 层：执行者       │ │ 第 2 层：执行者   │ │ 第 2 层：执行者         │
│   Worker              │ │ Worker           │ │ Worker                │
│   (推理分析)           │ │ (代码生成)        │ │ (信息检索)             │
│                       │ │                  │ │                        │
│  ┌─────────────────┐  │ │ ┌──────────────┐ │ │ ┌──────────────────┐   │
│  │ ReAct 循环       │  │ │ │ ReAct 循环   │ │ │ │ ReAct 循环       │   │
│  │ 思考→行动→观察   │  │ │ │              │ │ │ │                  │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ 预算检查(调用前) │  │ │ │预算检查      │ │ │ │预算检查           │   │
│  └────────┬────────┘  │ │ └──────┬───────┘ │ │ └────────┬─────────┘   │
│  ┌────────┴────────┐  │ │ ┌──────┴───────┐ │ │ ┌────────┴─────────┐   │
│  │ 消费记账(调用后) │  │ │ │消费记账      │ │ │ │消费记账           │   │
│  └─────────────────┘  │ │ └──────────────┘ │ │ └──────────────────┘   │
│                       │ │                  │ │                        │
│  异常上报守卫 ───────▶ │ │  异常上报守卫    │ │  异常上报守卫          │
│  (仅限严重错误)        │ │                  │ │                        │
└───────────────────────┘ └──────────────────┘ └────────────────────────┘
```

**硬约束：MAX_DEPTH = 3**（研究证明超过 3 层后可靠性指数级衰减）

---

## 它解决了什么问题？

### 问题 1：AI 跑飞了，烧钱

> 真实案例：某多 Agent 系统一次跑了 $47,000。（来源：Agent Contracts 2026）

**解决方案**：每个 Worker 调 LLM 前先查"预算还剩多少"，调完记账。超了直接停，消费实时向上级传播——子任务花的钱会计入父任务。

### 问题 2：信息传着传着就丢了

> 36.9% 的多 Agent 失败是因为信息传递中失真（Berkeley MAST 2025）

**解决方案**：DomainCoord 向上汇报时用 LLM 做"忠实压缩"（保留关键事实 + 不确定性信号），还会随机抽 5% 找另一个 Agent 独立复核。

### 问题 3：Agent 乱报紧急情况

> Worker 动不动就喊"救命"，干扰上层判断

**解决方案**：四道防线——
1. 只看严重错误
2. 限制上报频率
3. 假报扣信誉分
4. 信誉太低直接屏蔽

### 问题 4：消息路由混乱

> 你让写代码的去分析需求，或者广播给所有人造成噪音

**解决方案**：双维度路由 — 消息同时标注"需要什么领域"+"在什么工作流中"，只发给真正该收的人。找不到精确匹配就走 4 级级联回退。

---

## 核心机制

### 1. 契约委托制

只交代**目标和约束**，不规定怎么做：

```python
contract = Contract(
    goal="分析 Python 3.13 中会影响到我们项目的破坏性变更",
    constraints=["必须引用来源", "不超过 30s"],
    resource_budget={"max_tokens": 50000, "max_cost_usd": 1.0},
)
```

子契约的预算总和不能超过父契约（守恒律）。

### 2. 双维度路由（条块结合）

```
Message = (功能领域, 工作流)
          ↑           ↑
         条           块
      "懂什么"      "什么场景"
```

交集匹配，精确找不到就走 4 级回退：
`精确匹配 → 近似替换 → 只看领域 → 上报编排器`

### 3. 预算强制执行

```
每次 LLM 调用前   →  token/api次数/费用 还剩多少？
每次 LLM 调用后   →  记账，实时传播到父级
预算耗尽          →  BudgetExhaustionError，终止任务
```

### 4. 异常上报防护（四道防线）

```
严重程度分类 → 频率限制 → 信誉评分 → 熔断器
```

---

## 和其他框架的区别

| 框架 | 核心思路 | 有没有管钱？ |
|------|:------:|:----------:|
| LangGraph | 流程图编排 | 没有 |
| AutoGen | 自由对话 | 没有 |
| CrewAI | 角色分工 | 没有 |
| **multi-agent-gov** | **公司治理制度** | **有** |

关键区别：这个框架把多 Agent 系统当作**需要制度的组织**，而不只是通信管道。

**它适合什么场景？** 复杂研究任务、需要严格管控成本的自动化流程、多 Agent 架构对比实验。

**不适合什么场景？** 简单问答、翻译、聊天等单 LLM 就够了的事。

---

## 快速开始

### Mock 模式（不需要 LLM）

```bash
python examples/basic_usage.py
```

演示 4 个场景：
1. **单领域任务** — 编排器 → 领域协调器 → 执行者 ReAct 循环
2. **跨领域专项工作组** — 推理 + 代码生成协作
3. **预算强制** — 设置 `max_api_calls=0`，任务被拦截
4. **审计追踪** — 每一步决策都有记录

### 真实 LLM 模式

```bash
# ollama 本地模型
export LLM_BASE_URL=http://localhost:11434/v1
export LLM_MODEL=qwen2.5
python examples/basic_usage.py --real

# OpenAI
export OPENAI_API_KEY=sk-...
python examples/basic_usage.py --real
```

### 编程式调用

```python
from src.router import Router
from src.guard import EscalationGuard
from src.agents import Worker, DomainCoord
from src.orchestrator import Orchestrator
from src.llm_client import LLMClient
from src.models import AgentProfile

router, guard = Router(), EscalationGuard()
llm = LLMClient()

# 第 2 层：执行者
worker = Worker(
    AgentProfile("w1", functional_domains={"reasoning"}),
    router, guard, llm=llm
)

# 第 1 层：领域协调器
coord = DomainCoord(
    AgentProfile("dc1", functional_domains={"coord"}),
    router, guard, domain="reasoning", llm=llm
)
coord.register_worker(worker)

# 第 0 层：编排器
orchestrator = Orchestrator(router, llm=llm)
orchestrator.register_domain_coord("reasoning", "dc1", coord_instance=coord)

# 开干
report = orchestrator.handle_goal("解释量子计算的基本原理")
print(report.summary)
```

---

## 项目结构

```
multi-agent-gov/
├── pyproject.toml              # 依赖：openai>=1.0
├── src/
│   ├── models.py               # 数据模型 + LLMUsage/LLMResponse
│   ├── config.py               # 环境变量配置
│   ├── llm_client.py           # OpenAI 兼容 LLM 客户端
│   ├── router.py               # 双维度路由（4级回退）
│   ├── contract.py             # 契约生命周期 + 守恒律
│   ├── interceptor.py          # 运行时预算追踪
│   ├── guard.py                # 异常上报防护（4道防线）
│   ├── agents.py               # ReAct Worker + DomainCoord
│   └── orchestrator.py         # 顶层编排（领域分析+LLM法官）
├── tests/
│   ├── test_contract.py        # 10 个测试
│   ├── test_guard.py           # 8 个测试
│   ├── test_interceptor.py     # 9 个测试
│   ├── test_router.py          # 10 个测试
│   └── test_llm_integration.py # 23 个测试
├── examples/
│   └── basic_usage.py          # 可运行示例（mock + 真实）
├── experiments/
│   └── cross_domain_bench.py   # 基准测试框架
├── docs/
│   └── architecture.md         # Mermaid 架构图集
└── README.md                   # 英文说明
```

---

## 配置

全部通过环境变量：

| 变量 | 默认值 | 说明 |
|------|---------|------|
| `LLM_BASE_URL` | `http://localhost:11434/v1` | API 地址 |
| `LLM_API_KEY` | `ollama` | API 密钥 |
| `LLM_MODEL` | `gpt-4o-mini` | 模型名 |
| `DEFAULT_MAX_TOKENS` | `100000` | 默认 token 预算 |
| `DEFAULT_MAX_API_CALLS` | `50` | 默认 API 调用次数上限 |
| `CROSS_LAYER_SAMPLE_RATE` | `0.05` | 跨层抽样率 |

---

## 运行测试

```bash
python -m pytest tests/ -v     # 60 个测试
python -m pytest tests/ -q     # 精简模式
```

---

## 学术基础

| 概念 | 来源 | 关键发现 |
|------|------|----------|
| Agent 契约 | Ye & Tan (2026) | 7 元组形式化模型，token 减少 90% |
| MAST 失败分类 | Berkeley/Cemri et al. (2025) | 36.9% 失败来自信息不一致 |
| 层级韧性 | Huang et al. (ICML 2025) | 层级拓扑最鲁棒（5.5% vs 23.7%） |
| TalkHier | Sony (2025) | 监督-评估-修正循环，+11% 准确率 |
| Captain Agent | Song et al. (2024) | 动态组队，+21.94% 提升 |
| DyLAN | (2023-2024) | 推理时选择 Agent，MATH 上 +13% |
