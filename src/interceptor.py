"""
Runtime resource budget enforcement via LLM call interception.

Key mechanism: TokenBudgetInterceptor wraps every LLM call, checking
against the contract's resource budget BEFORE and AFTER each call.

Nested tracking: When a sub-contract exists, its consumption propagates
upward to its parent interceptor, enforcing the conservation law at
runtime (not just at allocation time).

Usage:
    interceptor = TokenBudgetInterceptor(contract, parent=parent_interceptor)

    @interceptor.wrap_llm_call
    def my_llm(prompt: str) -> LLMResponse:
        return llm_client.complete(prompt)
"""

import functools
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional

from .models import Contract, ResourceUsage


class BudgetExhaustionError(Exception):
    """Raised when a resource budget is exceeded. Qualifies as CRITICAL for escalation."""
    def __init__(self, resource: str, used: float, limit: float):
        self.resource = resource
        self.used = used
        self.limit = limit
        super().__init__(f"Budget exhausted: {resource} ({used}/{limit})")


class TokenBudgetInterceptor:
    """
    Intercepts LLM calls to enforce resource budgets at runtime.

    Each agent creates one interceptor per contract. If the agent is
    executing a sub-contract, it passes the parent interceptor to
    enable nested tracking.
    """

    # Approximate cost per 1K tokens (adjust for target model)
    COST_PER_1K_INPUT = 0.03   # GPT-4 class
    COST_PER_1K_OUTPUT = 0.06

    def __init__(self, contract: Contract,
                 parent: Optional['TokenBudgetInterceptor'] = None):
        self.contract = contract
        self.parent = parent
        self.usage = ResourceUsage()
        self._budget = dict(contract.resource_budget)
        self._exhausted = False
        self._lock = threading.Lock()

    @property
    def remaining_budget(self) -> Dict[str, float]:
        return dict(self._budget)

    def check_before_call(self, estimated_tokens: int = 0,
                          estimated_cost: float = 0.0):
        """
        Pre-check: reject before the LLM call if budget is insufficient.
        Avoids the "call-then-discover-it-was-too-expensive" problem.
        """
        with self._lock:
            if self._exhausted:
                raise BudgetExhaustionError("already_exhausted", 0, 0)

            checks = [
                ("api_calls", 1, self._budget.get("max_api_calls", float('inf'))),
                ("total_tokens", estimated_tokens, self._budget.get("max_tokens", float('inf'))),
                ("cost_usd", estimated_cost, self._budget.get("max_cost_usd", float('inf'))),
                ("iterations", 1, self._budget.get("max_iterations", float('inf'))),
            ]

            for attr, increment, limit in checks:
                current = getattr(self.usage, attr, 0)
                if current + increment > limit:
                    raise BudgetExhaustionError(attr, current, limit)

    def record_call(self, tokens_in: int, tokens_out: int,
                    cost: float = 0.0, api_calls: int = 1):
        """
        Record consumption AFTER the LLM call.
        Propagates upward to parent interceptor (nested tracking).
        """
        with self._lock:
            self.usage.tokens_in += tokens_in
            self.usage.tokens_out += tokens_out
            self.usage.api_calls += api_calls
            self.usage.cost_usd += cost

            # Mark exhausted if any budget exceeded
            if self.usage.total_tokens > self._budget.get("max_tokens", float('inf')):
                self._exhausted = True
            if self.usage.api_calls > self._budget.get("max_api_calls", float('inf')):
                self._exhausted = True

        # Propagate to parent (conservation law enforcement)
        if self.parent:
            self.parent.record_call(tokens_in, tokens_out, cost, api_calls)

    def close(self):
        """Finalize resource tracking."""
        self.usage.end_time = time.time()

    def _estimate_cost(self, tokens_in: int, tokens_out: int) -> float:
        return (tokens_in * self.COST_PER_1K_INPUT +
                tokens_out * self.COST_PER_1K_OUTPUT) / 1000

    def wrap_llm_call(self, llm_func: Callable):
        """
        Decorator to wrap any LLM call with budget enforcement.

        The wrapped function's result must have a 'usage' attribute
        with 'prompt_tokens' and 'completion_tokens', or be a dict
        with 'usage' key.
        """
        @functools.wraps(llm_func)
        def wrapper(*args, **kwargs):
            # 1. Pre-check budget
            self.check_before_call()

            # 2. Execute
            result = llm_func(*args, **kwargs)

            # 3. Extract usage from result
            tokens_in, tokens_out = self._extract_usage(result)

            # 4. Record consumption (propagates to parent)
            cost = self._estimate_cost(tokens_in, tokens_out)
            self.record_call(tokens_in, tokens_out, cost)

            return result

        return wrapper

    def _extract_usage(self, result: Any) -> tuple:
        """Extract token counts from various LLM response formats."""
        # LLMResponse (our internal model)
        from .models import LLMResponse as _LR
        if isinstance(result, _LR):
            return result.usage.prompt_tokens, result.usage.completion_tokens

        # OpenAI SDK style: result.usage.prompt_tokens
        if hasattr(result, 'usage') and hasattr(result.usage, 'prompt_tokens'):
            prompt = getattr(result.usage, 'prompt_tokens', 0) or 0
            completion = getattr(result.usage, 'completion_tokens', 0) or 0
            return prompt, completion

        # Dict style: result["usage"]["prompt_tokens"]
        if isinstance(result, dict):
            usage = result.get("usage", {})
            return usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0)

        # Fallback: estimate based on text length (crude)
        text = str(result)
        estimated = len(text) // 4  # rough: 4 chars per token
        return estimated, 0
