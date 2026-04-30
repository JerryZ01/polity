"""
Contract lifecycle manager with resource conservation enforcement.

Valid status transitions:
  pending ──→ assigned ──→ running ──→ done
     │           │            │
     └───────────┴────────────┴──→ failed
     │                            │
     └────────────────────────────┴──→ violated
                                          │
                                 cancelled ←┘

Key invariant (Agent Contracts 2026):
  sum(sub_contracts.resource_allocation) <= parent.resource_budget
"""

from typing import Dict, List, Optional
from .models import Contract


class ContractManager:
    """Manages contract lifecycle and enforces resource conservation."""

    VALID_TRANSITIONS = {
        "pending": {"assigned", "cancelled"},
        "assigned": {"running", "cancelled", "failed"},
        "running": {"done", "failed", "violated", "cancelled"},
        "done": set(),          # terminal
        "failed": {"assigned"},  # can retry
        "violated": set(),      # terminal
        "cancelled": set(),     # terminal
    }

    def __init__(self):
        self._contracts: Dict[str, Contract] = {}

    def register(self, contract: Contract):
        self._contracts[contract.contract_id] = contract

    def get(self, contract_id: str) -> Optional[Contract]:
        return self._contracts.get(contract_id)

    def transition(self, contract_id: str, new_status: str):
        """Enforce valid status transitions."""
        contract = self._contracts.get(contract_id)
        if contract is None:
            raise ValueError(f"Contract {contract_id} not found")
        valid = self.VALID_TRANSITIONS.get(contract.status, set())
        if new_status not in valid:
            raise ValueError(
                f"Invalid transition: {contract.status} -> {new_status}. "
                f"Valid: {valid}"
            )
        contract.status = new_status

    def create_sub_contract(
        self,
        parent_id: str,
        goal: str,
        constraints: List[str] = None,
        resource_allocation: Dict[str, float] = None,
    ) -> Contract:
        """
        Create a sub-contract with resource budget carved from parent.

        Enforces conservation law: sub-contract allocation <= parent's remaining budget.
        """
        parent = self._contracts.get(parent_id)
        if parent is None:
            raise ValueError(f"Parent contract {parent_id} not found")

        allocation = resource_allocation or {}

        # Check and reserve resources from parent
        for resource, amount in allocation.items():
            parent.allocate(resource, amount)

        sub = Contract(
            goal=goal,
            constraints=constraints or [],
            resource_budget=dict(allocation),
            parent_contract_id=parent_id,
            verification=parent.verification,
            deadline=parent.deadline,
            status="pending",
        )

        self._contracts[sub.contract_id] = sub
        return sub

    def release_resources(self, contract_id: str):
        """
        Return unused resources to parent when a sub-contract completes.

        Note: This is a simplification. A full implementation would track
        actual usage and return the delta.
        """
        contract = self._contracts.get(contract_id)
        if contract is None or contract.parent_contract_id is None:
            return

        parent = self._contracts.get(contract.parent_contract_id)
        if parent is None:
            return

        # Return allocation to parent (release child's budget back)
        for resource, amount in contract.resource_budget.items():
            current = parent.sub_contracts_allocated.get(resource, 0)
            parent.sub_contracts_allocated[resource] = max(0, current - amount)
