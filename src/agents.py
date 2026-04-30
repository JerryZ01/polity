"""
Agent base classes: Worker (execution layer) and DomainCoord (coordination layer).

Worker: executes Contracts within resource budgets via ReAct loop + LLM.
DomainCoord: receives Contracts from Orchestrator, routes to best Worker,
              aggregates results, generates summaries for upward reporting.

All LLM calls flow through TokenBudgetInterceptor for budget enforcement.
"""

import json
import logging
from typing import Any, Dict, List, Optional

from .models import AgentProfile, Contract, Message, Priority, Report, LLMResponse
from .router import Router
from .interceptor import TokenBudgetInterceptor, BudgetExhaustionError
from .guard import EscalationGuard, Verdict
from .llm_client import LLMClient, llm_client as _default_llm

logger = logging.getLogger(__name__)


class Worker:
    """
    Execution-layer agent. Bottom of the 3-tier hierarchy.

    Responsibilities:
      - Execute a Contract within resource budget (ReAct loop)
      - Report results (summary + evidence) upward
      - Escalate CRITICAL errors directly to Orchestrator via guard
    """

    def __init__(self, profile: AgentProfile, router: Router,
                 guard: EscalationGuard,
                 orchestrator_id: Optional[str] = None,
                 llm: Optional[LLMClient] = None):
        self.profile = profile
        self.router = router
        self.guard = guard
        self.orchestrator_id = orchestrator_id
        self.llm = llm or _default_llm
        self._interceptor: Optional[TokenBudgetInterceptor] = None

    def handle(self, msg: Message) -> Report:
        """
        Entry point for task execution.

        Creates a budget interceptor, executes via ReAct loop,
        handles errors with escalation fallback.
        """
        contract = msg.payload.get("contract")
        parent_interceptor = msg.payload.get("parent_interceptor")

        self._interceptor = TokenBudgetInterceptor(
            contract, parent=parent_interceptor
        )

        try:
            result = self._execute(contract)
            self._interceptor.close()

            return Report(
                contract_id=contract.contract_id,
                result=result,
                summary=self._generate_summary(contract, result),
                evidence=self._collect_evidence(result),
                resource_used={
                    "tokens": self._interceptor.usage.total_tokens,
                    "api_calls": self._interceptor.usage.api_calls,
                    "cost_usd": self._interceptor.usage.cost_usd,
                    "duration": self._interceptor.usage.duration_seconds,
                },
            )

        except BudgetExhaustionError as e:
            report = self._handle_error(contract, e, critical=True)
            return report

        except Exception as e:
            is_critical = type(e).__name__ in EscalationGuard.CRITICAL_ERROR_TYPES
            report = self._handle_error(contract, e, critical=is_critical)
            return report

    def _execute(self, contract: Contract) -> str:
        """
        Execute the contract using a ReAct (Reasoning + Acting) loop.

        Each LLM call is tracked through the budget interceptor.
        The loop runs until the LLM signals completion or budget is exhausted.
        """
        max_iterations = int(contract.resource_budget.get("max_iterations", 10))
        domain = next(iter(self.profile.functional_domains), "general") if self.profile.functional_domains else "general"

        # Build system prompt from contract
        system_prompt = self._build_system_prompt(contract, domain)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": contract.goal},
        ]

        final_result = ""
        observations: List[str] = []

        for iteration in range(1, max_iterations + 1):
            # Pre-check budget before each LLM call
            self._interceptor.check_before_call()

            try:
                response = self.llm.chat(messages)
            except Exception as e:
                logger.error("Worker %s: LLM call failed at iteration %d: %s",
                           self.profile.agent_id, iteration, e)
                raise

            # Record consumption (propagates to parent interceptor)
            self._interceptor.record_call(
                tokens_in=response.usage.prompt_tokens,
                tokens_out=response.usage.completion_tokens,
                cost=self._interceptor._estimate_cost(
                    response.usage.prompt_tokens, response.usage.completion_tokens
                ),
            )

            content = response.content
            messages.append({"role": "assistant", "content": content})

            # Check for final answer marker
            if "FINAL ANSWER:" in content:
                parts = content.split("FINAL ANSWER:", 1)
                final_result = parts[1].strip()
                break

            # Check for observation/tool-use pattern
            observation = self._process_reasoning_step(content, contract, iteration)
            if observation:
                observations.append(observation)
                messages.append({"role": "user", "content": observation})

            # If no FINAL ANSWER and no observation, treat as final
            if not observation and "FINAL ANSWER:" not in content:
                final_result = content.strip()
                break

            # Fallback: if we're on the last iteration, force wrap-up
            if iteration == max_iterations:
                messages.append({
                    "role": "user",
                    "content": "You have reached the iteration limit. Provide your FINAL ANSWER now."
                })
                self._interceptor.check_before_call()
                try:
                    response = self.llm.chat(messages)
                except Exception:
                    final_result = content.strip()
                    break
                self._interceptor.record_call(
                    tokens_in=response.usage.prompt_tokens,
                    tokens_out=response.usage.completion_tokens,
                    cost=self._interceptor._estimate_cost(
                        response.usage.prompt_tokens, response.usage.completion_tokens
                    ),
                )
                final_result = response.content.strip()
                if "FINAL ANSWER:" in final_result:
                    final_result = final_result.split("FINAL ANSWER:", 1)[1].strip()
                break

        return final_result or content.strip()

    def _build_system_prompt(self, contract: Contract, domain: str) -> str:
        """Build the system prompt for ReAct execution."""
        constraints_text = "\n".join(f"- {c}" for c in contract.constraints) if contract.constraints else "None"
        output_schema = ""
        if contract.output_schema:
            output_schema = f"\nOutput format: {json.dumps(contract.output_schema)}"

        return f"""You are a {domain} agent in a multi-agent governance system. Your task is to complete the user's goal within given constraints.

## Constraints
{constraints_text}
{output_schema}

## Instructions
1. Analyze the goal and think step by step.
2. If you need to search, calculate, or reason about something, do it in your response.
3. When you have a complete answer, write "FINAL ANSWER:" followed by your response.
4. Be thorough and cite sources when possible.
5. If you cannot complete the task, explain why and provide what you can."""

    def _process_reasoning_step(self, content: str, contract: Contract,
                                iteration: int) -> Optional[str]:
        """
        Process a ReAct reasoning step. Returns an observation if the
        agent requested a tool or action that can be simulated.

        For now, we recognize basic patterns. Tool integration is a
        future extension point.
        """
        # If content contains a thought pattern, acknowledge it
        if "Thought:" in content:
            return None  # LLM is reasoning internally

        # If content asks a question, we could do retrieval here
        if "?" in content:
            return None

        return None

    def _generate_summary(self, contract: Contract, result: Any) -> str:
        """Generate a concise summary of the result."""
        result_text = str(result)[:2000]

        # Use LLM for summarization if we have budget remaining
        if self._interceptor and not self._interceptor._exhausted:
            try:
                self._interceptor.check_before_call()
                response = self.llm.chat([
                    {"role": "system", "content": "Summarize the following result in 1-3 concise sentences. Preserve key facts, numbers, and conclusions."},
                    {"role": "user", "content": f"Goal: {contract.goal}\n\nResult: {result_text}"},
                ])
                self._interceptor.record_call(
                    tokens_in=response.usage.prompt_tokens,
                    tokens_out=response.usage.completion_tokens,
                    cost=self._interceptor._estimate_cost(
                        response.usage.prompt_tokens, response.usage.completion_tokens
                    ),
                )
                return response.content.strip()
            except (BudgetExhaustionError, Exception):
                pass  # Fall back to truncation

        return str(result)[:300]

    def _collect_evidence(self, result: Any) -> List[Any]:
        """Collect verifiable evidence (citations, intermediate outputs)."""
        return [{"timestamp": __import__('time').time(), "result_snippet": str(result)[:500]}]

    def _handle_error(self, contract: Contract, error: Exception,
                      critical: bool = False) -> Report:
        """
        Handle execution errors.

        CRITICAL errors: attempt escalation via guard.
        Normal errors: report to DomainCoord normally.
        """
        if critical:
            can, reason = self.guard.can_escalate(
                self.profile.agent_id, error
            )
            if can:
                self.guard.record_escalation(
                    self.profile.agent_id, contract.contract_id, error
                )
                self._send_escalation(contract.contract_id, str(error))

        return Report(
            contract_id=contract.contract_id,
            result=None,
            summary=f"Execution failed: {error}",
            exceptions=[str(error)],
        )

    def _send_escalation(self, contract_id: str, error_msg: str):
        """Send CRITICAL message directly to Orchestrator."""
        if self.orchestrator_id:
            msg = Message(
                functional_domain="__escalation__",
                workflow_stream="__critical__",
                contract_id=contract_id,
                sender_id=self.profile.agent_id,
                payload={"error": error_msg},
                priority=Priority.CRITICAL,
            )
            orchestrator = self.router._agents.get(self.orchestrator_id)
            if orchestrator and hasattr(orchestrator, 'handle'):
                orchestrator.handle(msg)


class DomainCoord(Worker):
    """
    Coordination-layer agent. Middle of the 3-tier hierarchy.

    Responsibilities:
      - Receive Contract from Orchestrator
      - Select best Worker in the domain (or execute directly as fallback)
      - Aggregate Worker results
      - Generate compressed summary for upward reporting
      - Handle Worker failures (retry, re-assign)
    """

    def __init__(self, profile: AgentProfile, router: Router,
                 guard: EscalationGuard,
                 domain: str,
                 orchestrator_id: Optional[str] = None,
                 llm: Optional[LLMClient] = None):
        super().__init__(profile, router, guard, orchestrator_id, llm=llm)
        self.domain = domain
        # Map agent_id -> Worker instance for delegation
        self._workers: Dict[str, Worker] = {}

    def register_worker(self, worker: Worker):
        """Register a Worker instance for this domain."""
        self._workers[worker.profile.agent_id] = worker

    def handle(self, msg: Message) -> Report:
        """DomainCoord's handle: route to best Worker, or execute directly."""
        contract = msg.payload.get("contract")
        if contract is None:
            return Report(summary="No contract in message")

        # Try to delegate to a registered Worker
        worker = self._select_worker()
        if worker is not None:
            worker.profile.load += 1.0
            task_msg = Message(
                functional_domain=self.domain,
                workflow_stream=msg.workflow_stream,
                contract_id=contract.contract_id,
                payload={
                    "contract": contract,
                    "parent_interceptor": getattr(self, '_interceptor', None),
                },
            )
            try:
                worker_report = worker.handle(task_msg)
            finally:
                worker.profile.load = max(0.0, worker.profile.load - 1.0)
        else:
            # No workers registered — execute ourselves
            return super().handle(msg)

        # Compress Worker report for upward reporting
        summary = self._compress(worker_report, contract)

        return Report(
            contract_id=contract.contract_id,
            result=worker_report.result,
            summary=summary,
            evidence=worker_report.evidence,
            exceptions=worker_report.exceptions,
            resource_used=worker_report.resource_used,
        )

    def _select_worker(self) -> Optional[Worker]:
        """Select the least-loaded Worker instance for this domain."""
        if not self._workers:
            return None
        worker_list = list(self._workers.values())
        return min(worker_list, key=lambda w: w.profile.load)

    def _execute(self, contract: Contract) -> Any:
        """Execute contract directly when no workers are available."""
        return super()._execute(contract)

    def _compress(self, report: Report, contract: Optional[Contract] = None) -> str:
        """
        Compress Worker report using LLM for faithful compression.

        Preserves key facts and uncertainty signals to combat
        information decay in hierarchical reporting.
        """
        context = report.summary if report.summary else str(report.result)[:2000]
        confidence_note = f"Confidence: {report.confidence:.2f}" if report.confidence < 0.8 else ""
        exceptions_note = f"Exceptions: {', '.join(report.exceptions)}" if report.exceptions else ""

        # Try LLM-based compression
        if self.llm:
            try:
                response = self.llm.chat([
                    {"role": "system", "content": (
                        "You are a report compressor. Create a faithful compression "
                        "of the agent's report in 1-3 sentences. Preserve: key facts, "
                        "numbers, conclusions, uncertainty signals, and any errors. "
                        "Do not fabricate or embellish."
                    )},
                    {"role": "user", "content": (
                        f"Domain: {self.domain}\n"
                        f"{confidence_note}\n"
                        f"{exceptions_note}\n\n"
                        f"Report:\n{context}"
                    )},
                ])
                return response.content.strip()
            except Exception:
                pass  # Fall back to prefix compression

        # Fallback: prefix-based compression
        prefix = f"[{self.domain}] "
        if report.exceptions:
            prefix += f"(errors: {len(report.exceptions)}) "
        if report.confidence < 0.8:
            prefix += f"(low conf: {report.confidence:.2f}) "
        return prefix + (report.summary[:300] if report.summary else "no summary")
