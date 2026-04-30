"""
Integration tests for LLM integration: Worker, DomainCoord, Orchestrator.

Uses mock LLM responses to avoid real API calls.
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    AgentProfile, Contract, LLMResponse, LLMUsage, Message, Priority, Report
)
from src.router import Router
from src.contract import ContractManager
from src.interceptor import TokenBudgetInterceptor, BudgetExhaustionError
from src.guard import EscalationGuard
from src.llm_client import LLMClient
from src.agents import Worker, DomainCoord
from src.orchestrator import Orchestrator, TaskForce


# ── Helpers ──

def make_llm_response(content: str, prompt_tokens: int = 10,
                      completion_tokens: int = 20,
                      model: str = "test-model") -> LLMResponse:
    """Create a mock LLMResponse."""
    return LLMResponse(
        content=content,
        usage=LLMUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
        model=model,
        finish_reason="stop",
    )


def make_mock_llm(*responses: LLMResponse) -> LLMClient:
    """Create an LLMClient whose chat() returns the given responses in order."""
    client = MagicMock(spec=LLMClient)
    client.model = "test-model"
    if len(responses) == 1:
        client.chat.return_value = responses[0]
    else:
        client.chat.side_effect = list(responses)
    return client


def setup_orchestrator():
    """Create an Orchestrator with a reasoning worker registered."""
    router = Router()
    guard = EscalationGuard(min_escalation_interval=0.0)

    # Register agent profiles in router
    reasoning_profile = AgentProfile(
        agent_id="w1",
        functional_domains={"reasoning"},
        workflow_streams={"default"},
    )
    retrieval_profile = AgentProfile(
        agent_id="w2",
        functional_domains={"retrieval"},
        workflow_streams={"default"},
    )
    router.register(reasoning_profile)
    router.register(retrieval_profile)

    llm = make_mock_llm(
        make_llm_response("FINAL ANSWER: The answer is 42."),
        make_llm_response("Summary of result."),
    )

    worker = Worker(reasoning_profile, router, guard,
                    orchestrator_id="orch", llm=llm)

    # Register worker in router
    class WorkerWrapper:
        def __init__(self, profile, worker_inst):
            self.profile = profile
            self._worker = worker_inst

        def handle(self, msg):
            return self._worker.handle(msg)

    wrapper = WorkerWrapper(reasoning_profile, worker)
    router.register(wrapper)

    # DomainCoord for reasoning
    coord_llm = make_mock_llm(
        make_llm_response("Compressed: answer is 42."),
    )
    coord_profile = AgentProfile(
        agent_id="dc1",
        functional_domains={"reasoning"},
        workflow_streams={"default"},
    )
    coord = DomainCoord(coord_profile, router, guard,
                        domain="reasoning",
                        orchestrator_id="orch",
                        llm=coord_llm)
    coord.register_worker(worker)

    # Orchestrator
    orch_llm = make_mock_llm(
        make_llm_response(json.dumps(["reasoning"])),  # domain analysis
    )
    orch = Orchestrator(router, llm=orch_llm)
    orch.register_domain_coord("reasoning", "dc1", coord_instance=coord)

    # Register orchestrator as an agent in router for escalation
    orch_profile = AgentProfile(
        agent_id="orch",
        functional_domains={"__orchestration__"},
        workflow_streams={"__all__"},
    )
    router.register(orch_profile)

    return orch, orch_llm


# ── Tests: LLMClient ──

class TestLLMClient:
    """Test the LLM client abstraction layer."""

    def test_chat_returns_llm_response(self):
        """chat() should return LLMResponse with usage."""
        mock = make_mock_llm(make_llm_response("Hello, world!"))
        resp = mock.chat([{"role": "user", "content": "Hi"}])

        assert isinstance(resp, LLMResponse)
        assert resp.content == "Hello, world!"
        assert resp.usage.prompt_tokens == 10
        assert resp.usage.completion_tokens == 20

    def test_llm_response_content(self):
        """LLMResponse should have content and text property."""
        resp = make_llm_response("Test content")
        assert resp.content == "Test content"
        assert resp.text == "Test content"


# ── Tests: Worker ReAct Execution ──

class TestWorkerReAct:
    """Test Worker execution with ReAct loop."""

    def test_worker_execute_with_final_answer(self):
        """Worker should stop at FINAL ANSWER marker."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(profile)

        contract = Contract(goal="What is 6 * 7?")
        contract_manager = ContractManager()
        contract_manager.register(contract)

        llm = make_mock_llm(
            make_llm_response(
                "Let me think... 6 * 7 = 42\n\nFINAL ANSWER: The answer is 42.",
                prompt_tokens=15, completion_tokens=10,
            ),
            make_llm_response("Summary of: The answer is 42.",
                             prompt_tokens=10, completion_tokens=5),
        )
        worker = Worker(profile, router, guard, llm=llm)

        msg = Message(
            functional_domain="reasoning",
            payload={"contract": contract},
        )
        report = worker.handle(msg)

        assert report.result == "The answer is 42."
        token_usage = 15 + 10 + 10 + 5  # execute + summary
        assert report.resource_used["tokens"] == token_usage
        assert report.resource_used["api_calls"] == 2  # execute + summary

    def test_worker_execute_without_marker_treats_as_final(self):
        """Without FINAL ANSWER marker, entire response is treated as final."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(profile)

        contract = Contract(goal="Say hello")
        llm = make_mock_llm(
            make_llm_response("Hello, world!", prompt_tokens=5, completion_tokens=3),
            make_llm_response("Short summary."),
        )
        worker = Worker(profile, router, guard, llm=llm)

        msg = Message(
            functional_domain="reasoning",
            payload={"contract": contract},
        )
        report = worker.handle(msg)

        assert report.result == "Hello, world!"

    def test_worker_nested_budget_tracking(self):
        """Child interceptor propagation to parent interceptor."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(profile)

        parent_contract = Contract(
            goal="parent",
            resource_budget={"max_tokens": 200, "max_api_calls": 10},
        )
        child_contract = Contract(
            goal="child",
            resource_budget={"max_tokens": 100},
        )

        parent_interceptor = TokenBudgetInterceptor(parent_contract)

        llm = make_mock_llm(
            make_llm_response("FINAL ANSWER: done", prompt_tokens=10, completion_tokens=5),
            make_llm_response("ok", prompt_tokens=5, completion_tokens=3),
        )
        worker = Worker(profile, router, guard, llm=llm)

        msg = Message(
            functional_domain="reasoning",
            payload={
                "contract": child_contract,
                "parent_interceptor": parent_interceptor,
            },
        )
        report = worker.handle(msg)

        # Parent should have tracked child's usage (execute + summary)
        assert parent_interceptor.usage.total_tokens == 10 + 5 + 5 + 3
        assert parent_interceptor.usage.api_calls == 2

    def test_worker_error_handling(self):
        """LLM call failure should produce error report."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(profile)

        contract = Contract(goal="Will fail")
        llm = make_mock_llm()
        llm.chat.side_effect = RuntimeError("LLM unavailable")

        worker = Worker(profile, router, guard, llm=llm)

        msg = Message(
            functional_domain="reasoning",
            payload={"contract": contract},
        )
        report = worker.handle(msg)

        assert "Execution failed" in report.summary
        assert len(report.exceptions) == 1
        assert "LLM unavailable" in report.exceptions[0]

    def test_worker_budget_exhaustion(self):
        """When budget is exhausted, error is treated as CRITICAL."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(profile)

        contract = Contract(
            goal="expensive task",
            resource_budget={"max_tokens": 10, "max_api_calls": 0},
        )

        llm = make_mock_llm()
        worker = Worker(profile, router, guard, llm=llm)

        msg = Message(
            functional_domain="reasoning",
            payload={"contract": contract},
        )
        report = worker.handle(msg)

        assert "Execution failed" in report.summary


# ── Tests: DomainCoord ──

class TestDomainCoord:
    """Test DomainCoord delegation and compression."""

    def test_delegates_to_registered_worker(self):
        """DomainCoord should delegate to the least-loaded registered worker."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)

        coord_profile = AgentProfile(
            agent_id="dc1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        worker_profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(coord_profile)
        router.register(worker_profile)

        contract = Contract(goal="Solve 6*7")

        worker_llm = make_mock_llm(
            make_llm_response("FINAL ANSWER: 42", prompt_tokens=5, completion_tokens=3),
            make_llm_response("Summary"),
        )
        worker = Worker(worker_profile, router, guard, llm=worker_llm)

        coord_llm = make_mock_llm(
            make_llm_response("Compressed via LLM: 42"),
        )
        coord = DomainCoord(coord_profile, router, guard,
                           domain="reasoning", llm=coord_llm)
        coord.register_worker(worker)

        msg = Message(
            functional_domain="reasoning",
            workflow_stream="default",
            contract_id=contract.contract_id,
            payload={"contract": contract},
        )
        report = coord.handle(msg)

        assert "42" in report.summary
        assert report.result is not None

    def test_executes_directly_when_no_workers(self):
        """DomainCoord falls back to executing itself when no workers registered."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)

        coord_profile = AgentProfile(
            agent_id="dc1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(coord_profile)

        contract = Contract(goal="Self-execute")

        coord_llm = make_mock_llm(
            make_llm_response("FINAL ANSWER: self result", prompt_tokens=5, completion_tokens=3),
            make_llm_response("Self summary"),
        )
        coord = DomainCoord(coord_profile, router, guard,
                           domain="reasoning", llm=coord_llm)

        msg = Message(
            functional_domain="reasoning",
            payload={"contract": contract},
        )
        report = coord.handle(msg)

        assert report.result == "self result"

    def test_compress_llm_fallback(self):
        """When LLM compression fails, falls back to prefix compression."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)

        coord_profile = AgentProfile(
            agent_id="dc1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(coord_profile)

        # LLM that fails on compression
        llm = make_mock_llm()
        llm.chat.side_effect = RuntimeError("compress failed")

        coord = DomainCoord(coord_profile, router, guard,
                           domain="reasoning", llm=llm)

        report = Report(
            contract_id="c1",
            result="some result",
            summary="A worker report summary",
            confidence=0.9,
        )
        compressed = coord._compress(report)

        assert "[reasoning]" in compressed
        assert "worker report summary" in compressed


# ── Tests: Orchestrator ──

class TestOrchestratorDomainAnalysis:
    """Test domain analysis with LLM."""

    def test_llm_domain_analysis_returns_domains(self):
        """LLM should return domain list for a goal."""
        router = Router()
        orch_llm = make_mock_llm(
            make_llm_response(json.dumps(["reasoning", "code_generation"]))
        )
        orch = Orchestrator(router, llm=orch_llm)

        domains = orch._analyze_domains("Analyze and implement a solution")

        assert "reasoning" in domains
        assert "code_generation" in domains

    def test_heuristic_fallback_on_llm_failure(self):
        """When LLM fails, fall back to heuristic matching."""
        router = Router()
        # Register agents so domains are "available"
        router.register(AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning", "code_generation"},
            workflow_streams={"default"},
        ))

        orch_llm = make_mock_llm()
        orch_llm.chat.side_effect = RuntimeError("LLM down")
        orch = Orchestrator(router, llm=orch_llm)

        domains = orch._analyze_domains("write some code")

        # Heuristic should match "code" keyword
        assert "code_generation" in domains

    def test_heuristic_defaults_to_reasoning(self):
        """When no keywords match, default to reasoning."""
        router = Router()
        router.register(AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        ))

        orch_llm = make_mock_llm()
        orch_llm.chat.side_effect = RuntimeError("LLM down")
        orch = Orchestrator(router, llm=orch_llm)

        domains = orch._analyze_domains("xyzzy arbitrary text")

        assert "reasoning" in domains


class TestOrchestratorLLMJudge:
    """Test LLM Judge for cross-layer verification."""

    def test_llm_judge_accepts_valid_result(self):
        """LLM Judge should accept a result that satisfies the goal."""
        router = Router()
        orch_llm = make_mock_llm(
            make_llm_response(json.dumps({
                "acceptable": True,
                "score": 9,
                "reason": "Result fully satisfies the goal."
            })),
        )
        orch = Orchestrator(router, llm=orch_llm)

        contract = Contract(goal="Calculate 2+2")
        report = Report(
            contract_id=contract.contract_id,
            result="4",
            summary="The result is 4",
            confidence=1.0,
        )
        verdict = orch._llm_judge(contract, report)

        assert verdict is not None
        assert verdict["acceptable"] is True
        assert verdict["score"] == 9

    def test_llm_judge_rejects_invalid_result(self):
        """LLM Judge should reject a result that doesn't satisfy the goal."""
        router = Router()
        orch_llm = make_mock_llm(
            make_llm_response(json.dumps({
                "acceptable": False,
                "score": 2,
                "reason": "Wrong answer, expected 4 got 5."
            })),
        )
        orch = Orchestrator(router, llm=orch_llm)

        contract = Contract(goal="Calculate 2+2")
        report = Report(
            contract_id=contract.contract_id,
            result="5",
            summary="The result is 5",
            confidence=0.8,
        )
        verdict = orch._llm_judge(contract, report)

        assert verdict is not None
        assert verdict["acceptable"] is False

    def test_llm_judge_handles_non_json(self):
        """When LLM returns non-JSON, judge returns None gracefully."""
        router = Router()
        orch_llm = make_mock_llm(
            make_llm_response("The result is acceptable because...")
        )
        orch = Orchestrator(router, llm=orch_llm)

        contract = Contract(goal="test")
        report = Report(contract_id="c1", result="ok", summary="ok")
        verdict = orch._llm_judge(contract, report)

        # Non-JSON responses return None (graceful degradation)
        assert verdict is None


class TestOrchestratorFullFlow:
    """Test the complete Orchestrator flow with mock LLM."""

    def test_single_domain_handler(self):
        """Full flow: goal -> analyze -> delegate -> return."""

        class FakeLLM:
            """Simple non-MagicMock LLM that returns responses by index."""
            def __init__(self, responses):
                self.responses = responses
                self._idx = 0
                self.model = "test"

            def chat(self, *args, **kwargs):
                resp = self.responses[self._idx % len(self.responses)]
                self._idx += 1
                return resp

        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)

        # Register agent profiles
        worker_profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        coord_profile = AgentProfile(
            agent_id="dc1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        router.register(worker_profile)
        router.register(coord_profile)

        # Worker LLM: execute + summary
        worker_llm = FakeLLM([
            make_llm_response("FINAL ANSWER: The answer is 42."),
            make_llm_response("Summary of result."),
        ])
        worker = Worker(worker_profile, router, guard, llm=worker_llm)

        # Coord LLM: compress
        coord_llm = FakeLLM([
            make_llm_response("Compressed via LLM: answer is 42."),
        ])
        coord = DomainCoord(coord_profile, router, guard,
                           domain="reasoning", llm=coord_llm)
        coord.register_worker(worker)

        # Orchestrator LLM: domain analysis
        orch_llm = FakeLLM([
            make_llm_response(json.dumps(["reasoning"])),
        ])
        orch = Orchestrator(router, llm=orch_llm)
        orch.register_domain_coord("reasoning", "dc1", coord_instance=coord)

        # Also register orchestrator as agent for escalation
        orch_profile = AgentProfile(
            agent_id="orch_self",
            functional_domains={"__orchestration__"},
            workflow_streams={"__all__"},
        )
        router.register(orch_profile)

        # Execute
        report = orch.handle_goal("What is 6 times 7?")

        assert report.result == "The answer is 42."
        assert "answer is 42" in report.summary.lower()

    def test_handle_goal_cross_domain(self):
        """Cross-domain goal forms TaskForce (may fail gracefully)."""
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)

        # Register profiles for both domains
        reasoning_profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        code_profile = AgentProfile(
            agent_id="w2",
            functional_domains={"code_generation"},
            workflow_streams={"default"},
        )
        router.register(reasoning_profile)
        router.register(code_profile)

        # Need enough responses for domain analysis + potential LLM judge
        llm = make_mock_llm(
            make_llm_response(json.dumps(["reasoning", "code_generation"])),
            make_llm_response(json.dumps({"acceptable": True, "score": 8, "reason": "ok"})),
        )
        orch = Orchestrator(router, llm=llm)

        # Need coord instances for the task force
        coord_llm = make_mock_llm(make_llm_response("compressed"))
        coord = DomainCoord(
            AgentProfile(agent_id="dc1", functional_domains={"reasoning"},
                        workflow_streams={"default"}),
            router, guard, domain="reasoning", llm=coord_llm,
        )
        orch.register_domain_coord("reasoning", "dc1", coord_instance=coord)

        orch.register_domain_coord("code_generation", "w2")

        # The task force may fail gracefully (no handler for w2)
        report = orch.handle_goal("Analyze requirements and write code")
        assert isinstance(report, Report)


# ── Tests: LLMResponse Compatibility ──

class TestLLMResponseCompatibility:
    """Test that LLMResponse works with the interceptor."""

    def test_interceptor_extracts_llm_response_usage(self):
        """_extract_usage should recognize LLMResponse."""
        contract = Contract(goal="test", resource_budget={"max_tokens": 1000})
        interceptor = TokenBudgetInterceptor(contract)

        resp = make_llm_response("Hello", prompt_tokens=15, completion_tokens=25)
        tokens_in, tokens_out = interceptor._extract_usage(resp)

        assert tokens_in == 15
        assert tokens_out == 25

    def test_interceptor_extracts_openai_style(self):
        """_extract_usage should handle OpenAI SDK-style objects."""
        contract = Contract(goal="test", resource_budget={"max_tokens": 1000})
        interceptor = TokenBudgetInterceptor(contract)

        class Usage:
            prompt_tokens = 30
            completion_tokens = 40

        class Response:
            usage = Usage()

        tokens_in, tokens_out = interceptor._extract_usage(Response())
        assert tokens_in == 30
        assert tokens_out == 40

    def test_interceptor_extracts_dict_style(self):
        """_extract_usage should handle dict-style responses."""
        contract = Contract(goal="test", resource_budget={"max_tokens": 1000})
        interceptor = TokenBudgetInterceptor(contract)

        result = {"usage": {"prompt_tokens": 50, "completion_tokens": 60}}
        tokens_in, tokens_out = interceptor._extract_usage(result)

        assert tokens_in == 50
        assert tokens_out == 60


# ── Tests: ReAct System Prompt ──

class TestReActSystemPrompt:
    """Test the system prompt construction for ReAct."""

    def test_system_prompt_includes_constraints(self):
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"code_generation"},
            workflow_streams={"default"},
        )
        worker = Worker(profile, router, guard)

        contract = Contract(
            goal="Write a function",
            constraints=["Must use Python 3.10+", "Must include type hints"],
        )
        prompt = worker._build_system_prompt(contract, "code_generation")

        assert "code_generation agent" in prompt
        assert "Must use Python 3.10+" in prompt
        assert "Must include type hints" in prompt
        assert "FINAL ANSWER:" in prompt

    def test_system_prompt_no_constraints(self):
        router = Router()
        guard = EscalationGuard(min_escalation_interval=0.0)
        profile = AgentProfile(
            agent_id="w1",
            functional_domains={"reasoning"},
            workflow_streams={"default"},
        )
        worker = Worker(profile, router, guard)

        contract = Contract(goal="Simple task")
        prompt = worker._build_system_prompt(contract, "reasoning")

        assert "None" in prompt  # No constraints
