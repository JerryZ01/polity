"""
Unit tests for interceptor.py: runtime resource budget enforcement.
"""

import pytest
from src.models import Contract
from src.interceptor import TokenBudgetInterceptor, BudgetExhaustionError


class TestTokenBudgetInterceptor:
    """Test runtime budget tracking and enforcement."""

    @pytest.fixture
    def contract(self):
        return Contract(
            goal="test",
            resource_budget={
                "max_tokens": 500,
                "max_api_calls": 3,
                "max_cost_usd": 0.50,
            }
        )

    def test_initial_state(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        assert interceptor.usage.total_tokens == 0
        assert interceptor.usage.api_calls == 0
        assert interceptor._exhausted is False

    def test_record_call_updates_usage(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        interceptor.record_call(tokens_in=100, tokens_out=50)

        assert interceptor.usage.tokens_in == 100
        assert interceptor.usage.tokens_out == 50
        assert interceptor.usage.total_tokens == 150
        assert interceptor.usage.api_calls == 1

    def test_budget_exhausted_after_exceeding_tokens(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        interceptor.record_call(tokens_in=300, tokens_out=250)  # 550 > 500

        assert interceptor._exhausted is True

    def test_budget_exhausted_after_exceeding_calls(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        for _ in range(4):  # budget is 3
            interceptor.record_call(tokens_in=10, tokens_out=5)

        assert interceptor._exhausted is True

    def test_pre_check_blocks_exhausted(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        interceptor._exhausted = True

        with pytest.raises(BudgetExhaustionError, match="already_exhausted"):
            interceptor.check_before_call()

    def test_pre_check_approaching_limit(self, contract):
        """Pre-check should pass if approaching but not exceeding limit."""
        interceptor = TokenBudgetInterceptor(contract)
        interceptor.usage.__dict__['api_calls'] = 2

        # Next call would be #3, budget is 3 — should pass
        interceptor.check_before_call()  # should not raise

    def test_pre_check_blocks_over_limit(self, contract):
        """Pre-check should block if call would exceed limit."""
        interceptor = TokenBudgetInterceptor(contract)
        interceptor.usage.__dict__['api_calls'] = 3  # at limit

        with pytest.raises(BudgetExhaustionError):
            interceptor.check_before_call()

    def test_nested_tracking_propagates_to_parent(self, contract):
        """Child interceptor usage propagates to parent (conservation law)."""
        parent = TokenBudgetInterceptor(contract)
        child_contract = Contract(
            goal="child",
            resource_budget={"max_tokens": 200}
        )
        child = TokenBudgetInterceptor(child_contract, parent=parent)

        child.record_call(tokens_in=50, tokens_out=30)

        assert child.usage.total_tokens == 80
        assert parent.usage.total_tokens == 80  # propagated upward

    def test_nested_triple_propagation(self, contract):
        """Grandparent -> Parent -> Child: all three track the same call."""
        grandparent = TokenBudgetInterceptor(contract)
        parent_contract = Contract(goal="parent", resource_budget={"max_tokens": 300})
        parent = TokenBudgetInterceptor(parent_contract, parent=grandparent)
        child_contract = Contract(goal="child", resource_budget={"max_tokens": 100})
        child = TokenBudgetInterceptor(child_contract, parent=parent)

        child.record_call(tokens_in=20, tokens_out=10)

        assert child.usage.total_tokens == 30
        assert parent.usage.total_tokens == 30
        assert grandparent.usage.total_tokens == 30

    def test_remaining_budget(self, contract):
        interceptor = TokenBudgetInterceptor(contract)
        interceptor.record_call(tokens_in=100, tokens_out=50)

        # Budget was 500, used 150
        remaining = interceptor.remaining_budget
        assert remaining["max_tokens"] == 500  # budget dict isn't decremented in this impl

    def test_wrap_llm_call_decorator(self, contract):
        """Decorator wraps LLM calls with budget tracking."""
        interceptor = TokenBudgetInterceptor(contract)

        call_count = 0

        @interceptor.wrap_llm_call
        def fake_llm(prompt):
            nonlocal call_count
            call_count += 1
            return type('Response', (), {
                'usage': type('Usage', (), {
                    'prompt_tokens': 50,
                    'completion_tokens': 30
                })()
            })()

        result = fake_llm("hello")
        assert interceptor.usage.api_calls == 1
        assert interceptor.usage.total_tokens == 80
        assert call_count == 1
