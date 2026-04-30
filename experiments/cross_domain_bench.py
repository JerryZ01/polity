"""
Experiment 1: Cross-Domain Collaboration Benchmark Framework

Evaluates whether the dual-dimension routing + TaskForce architecture
improves performance on tasks requiring multiple functional domains.

Task categories:
  - single_domain: one domain suffices
  - dual_domain: requires 2 domains cooperating
  - triple_domain: requires 3+ domains cooperating

Metrics:
  - completion_rate: % of tasks correctly completed
  - avg_tokens_per_task: token efficiency
  - avg_api_calls: number of LLM calls per task
  - cross_domain_success_rate: completion rate on multi-domain tasks specifically

Comparison targets:
  - Baseline A: Flat broadcast (AutoGen-inspired)
  - Baseline B: Static DAG (LangGraph-inspired)
  - Baseline C: Hierarchical (CrewAI-inspired)
  - Ours: Dual-dim routing + TaskForce
"""

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class TaskCategory(Enum):
    SINGLE_DOMAIN = "single"
    DUAL_DOMAIN = "dual"
    TRIPLE_DOMAIN = "triple"


@dataclass
class BenchmarkTask:
    """A single test task for cross-domain evaluation."""
    task_id: str
    category: TaskCategory
    description: str
    required_domains: List[str]
    expected_output_type: str  # "json", "text", "code", etc.
    ground_truth_keywords: List[str]  # minimal verification
    constraints: List[str] = field(default_factory=list)


# ── Example Tasks ──

SAMPLE_TASKS = [
    # --- Single domain ---
    BenchmarkTask(
        task_id="S01",
        category=TaskCategory.SINGLE_DOMAIN,
        description="Summarize the key points from the following article...",
        required_domains=["summarization"],
        expected_output_type="text",
        ground_truth_keywords=["summary", "key points"],
    ),
    BenchmarkTask(
        task_id="S02",
        category=TaskCategory.SINGLE_DOMAIN,
        description="Write a Python function that sorts a list using quicksort.",
        required_domains=["code_generation"],
        expected_output_type="code",
        ground_truth_keywords=["def", "quicksort", "return"],
    ),
    # --- Dual domain ---
    BenchmarkTask(
        task_id="D01",
        category=TaskCategory.DUAL_DOMAIN,
        description=(
            "Search for the latest Python 3.13 release notes. "
            "Analyze how 3 breaking changes would affect a typical web application, "
            "and suggest concrete migration steps."
        ),
        required_domains=["retrieval", "reasoning"],
        expected_output_type="text",
        ground_truth_keywords=["breaking change", "migration", "Python 3.13"],
    ),
    BenchmarkTask(
        task_id="D02",
        category=TaskCategory.DUAL_DOMAIN,
        description=(
            "Find the top 3 most downloaded Python packages in 2024. "
            "For each, write a minimal example showing its main feature."
        ),
        required_domains=["retrieval", "code_generation"],
        expected_output_type="text",
        ground_truth_keywords=["package", "example", "import"],
    ),
    # --- Triple domain ---
    BenchmarkTask(
        task_id="T01",
        category=TaskCategory.TRIPLE_DOMAIN,
        description=(
            "Research the current state of quantum computing. "
            "Summarize 3 key developments in 2024. "
            "Write a Python script that simulates a simple 2-qubit circuit, "
            "and analyze the computational advantage over classical simulation."
        ),
        required_domains=["retrieval", "code_generation", "reasoning"],
        expected_output_type="text",
        ground_truth_keywords=["quantum", "qubit", "simulation", "circuit"],
    ),
]


# ── Benchmark Runner ──

@dataclass
class TaskResult:
    task_id: str
    success: bool
    tokens_used: int
    api_calls: int
    duration: float
    output_summary: str = ""
    error: Optional[str] = None


@dataclass
class ExperimentResult:
    """Aggregate results for one experimental condition."""
    condition_name: str
    single_domain_rate: float = 0.0
    dual_domain_rate: float = 0.0
    triple_domain_rate: float = 0.0
    overall_rate: float = 0.0
    avg_tokens: float = 0.0
    avg_api_calls: float = 0.0
    task_results: List[TaskResult] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"=== {self.condition_name} ===",
            f"Overall:     {self.overall_rate:.1%}",
            f"Single:      {self.single_domain_rate:.1%}",
            f"Dual:        {self.dual_domain_rate:.1%}",
            f"Triple:      {self.triple_domain_rate:.1%}",
            f"Avg tokens:  {self.avg_tokens:,.0f}",
            f"Avg calls:   {self.avg_api_calls:.1f}",
        ]
        return "\n".join(lines)


class CrossDomainBenchmark:
    """
    Runner for cross-domain collaboration experiments.

    Usage:
        bench = CrossDomainBenchmark(tasks=SAMPLE_TASKS)
        result = bench.run(agent_system, condition_name="ours")
    """

    def __init__(self, tasks: List[BenchmarkTask] = None):
        self.tasks = tasks or SAMPLE_TASKS

    def run(self, agent_system: Callable, condition_name: str) -> ExperimentResult:
        """
        Run all benchmark tasks through an agent system.

        Args:
            agent_system: Callable that takes (task: BenchmarkTask) -> TaskResult
            condition_name: Label for this condition (e.g., "ours", "baseline_a")
        """
        results = []
        for task in self.tasks:
            result = agent_system(task)
            results.append(result)

        # Aggregate
        by_category = {}
        for cat in TaskCategory:
            cat_results = [r for r in results
                          if self._task_by_id(r.task_id).category == cat]
            rate = sum(1 for r in cat_results if r.success) / len(cat_results) if cat_results else 0.0
            by_category[cat] = rate

        all_tokens = [r.tokens_used for r in results]
        all_calls = [r.api_calls for r in results]

        return ExperimentResult(
            condition_name=condition_name,
            single_domain_rate=by_category.get(TaskCategory.SINGLE_DOMAIN, 0.0),
            dual_domain_rate=by_category.get(TaskCategory.DUAL_DOMAIN, 0.0),
            triple_domain_rate=by_category.get(TaskCategory.TRIPLE_DOMAIN, 0.0),
            overall_rate=sum(1 for r in results if r.success) / len(results) if results else 0.0,
            avg_tokens=sum(all_tokens) / len(all_tokens) if all_tokens else 0.0,
            avg_api_calls=sum(all_calls) / len(all_calls) if all_calls else 0.0,
            task_results=results,
        )

    def compare(self, *results: ExperimentResult) -> str:
        """Generate a comparison report for multiple conditions."""
        lines = ["=" * 60, "CROSS-DOMAIN BENCHMARK COMPARISON", "=" * 60, ""]
        for r in results:
            lines.append(r.summary())
            lines.append("")
        return "\n".join(lines)

    def _task_by_id(self, task_id: str) -> BenchmarkTask:
        for t in self.tasks:
            if t.task_id == task_id:
                return t
        raise KeyError(f"Task {task_id} not found")


# ── Verification Helper ──

def verify_output(result: str, task: BenchmarkTask) -> bool:
    """
    Minimal output verification: check that ground-truth keywords
    appear in the result.

    For production: replace with LLM judge or structured comparison.
    """
    result_lower = result.lower()
    return all(kw.lower() in result_lower for kw in task.ground_truth_keywords)


# ── Quick Smoke Test ──

def smoke_test():
    """Verify the benchmark framework runs without errors."""
    bench = CrossDomainBenchmark()

    def dummy_system(task: BenchmarkTask) -> TaskResult:
        import random
        return TaskResult(
            task_id=task.task_id,
            success=random.random() > 0.3,
            tokens_used=random.randint(500, 5000),
            api_calls=random.randint(1, 10),
            duration=random.uniform(1.0, 30.0),
        )

    result = bench.run(dummy_system, "dummy")
    print(result.summary())
    assert 0.0 <= result.overall_rate <= 1.0
    print("Smoke test passed.")


if __name__ == "__main__":
    smoke_test()
