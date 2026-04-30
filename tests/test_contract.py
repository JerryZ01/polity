"""
Unit tests for contract.py: lifecycle transitions and conservation law.
"""

import pytest
from src.models import Contract
from src.contract import ContractManager


class TestContractLifecycle:
    """Test valid and invalid status transitions."""

    @pytest.fixture
    def cm(self):
        return ContractManager()

    @pytest.fixture
    def contract(self, cm):
        c = Contract(goal="test")
        cm.register(c)
        return c

    def test_valid_transitions(self, cm, contract):
        """Valid lifecycle: pending -> assigned -> running -> done."""
        cm.transition(contract.contract_id, "assigned")
        assert contract.status == "assigned"

        cm.transition(contract.contract_id, "running")
        assert contract.status == "running"

        cm.transition(contract.contract_id, "done")
        assert contract.status == "done"

    def test_invalid_transition_raises(self, cm, contract):
        """Cannot go from pending directly to done."""
        with pytest.raises(ValueError, match="Invalid transition"):
            cm.transition(contract.contract_id, "done")

    def test_retry_from_failed(self, cm, contract):
        """Failed contracts can be retried (assigned)."""
        contract.status = "failed"
        cm.transition(contract.contract_id, "assigned")
        assert contract.status == "assigned"

    def test_terminal_state_cannot_transition(self, cm, contract):
        """Done is terminal."""
        contract.status = "done"
        with pytest.raises(ValueError):
            cm.transition(contract.contract_id, "failed")

    def test_cancelled_terminal(self, cm, contract):
        """Cancelled is terminal."""
        contract.status = "cancelled"
        with pytest.raises(ValueError):
            cm.transition(contract.contract_id, "running")


class TestConservationLaw:
    """Test resource conservation for sub-contracts."""

    @pytest.fixture
    def cm(self):
        return ContractManager()

    @pytest.fixture
    def parent(self, cm):
        c = Contract(
            goal="parent task",
            resource_budget={"max_tokens": 1000, "max_api_calls": 5}
        )
        cm.register(c)
        return c

    def test_sub_contract_within_budget(self, cm, parent):
        """Creating a sub-contract within parent budget succeeds."""
        sub = cm.create_sub_contract(
            parent.contract_id,
            goal="sub task",
            resource_allocation={"max_tokens": 300, "max_api_calls": 2}
        )
        assert sub.status == "pending"
        assert sub.parent_contract_id == parent.contract_id

    def test_sub_contract_exceeds_budget_raises(self, cm, parent):
        """Creating a sub-contract exceeding parent budget should raise."""
        with pytest.raises(ValueError, match="Cannot allocate"):
            cm.create_sub_contract(
                parent.contract_id,
                goal="too expensive",
                resource_allocation={"max_tokens": 2000}
            )

    def test_multiple_sub_contracts_cumulative_check(self, cm, parent):
        """Two sub-contracts within total budget should work."""
        sub1 = cm.create_sub_contract(
            parent.contract_id, goal="sub1",
            resource_allocation={"max_tokens": 400, "max_api_calls": 2}
        )
        sub2 = cm.create_sub_contract(
            parent.contract_id, goal="sub2",
            resource_allocation={"max_tokens": 400, "max_api_calls": 2}
        )
        # Total: 800 tokens, 4 calls — within 1000/5
        assert sub1.status == "pending"
        assert sub2.status == "pending"

        # Third sub-contract would exceed budget
        with pytest.raises(ValueError, match="Cannot allocate"):
            cm.create_sub_contract(
                parent.contract_id, goal="sub3",
                resource_allocation={"max_tokens": 300}  # 400+400+300=1100 > 1000
            )

    def test_release_resources(self, cm, parent):
        """Releasing resources returns them to parent."""
        sub = cm.create_sub_contract(
            parent.contract_id, goal="sub",
            resource_allocation={"max_tokens": 200}
        )
        cm.release_resources(sub.contract_id)
        # After release, should be able to allocate again
        sub2 = cm.create_sub_contract(
            parent.contract_id, goal="sub2",
            resource_allocation={"max_tokens": 1000}
        )
        assert sub2.status == "pending"

    def test_can_allocate_returns_boolean(self, parent):
        """can_allocate is a safe check without modifying state."""
        assert parent.can_allocate("max_tokens", 500)
        assert parent.can_allocate("max_tokens", 1000)
        assert not parent.can_allocate("max_tokens", 1001)
