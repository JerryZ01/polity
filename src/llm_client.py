"""
LLM client abstraction over OpenAI-compatible APIs.

Supports: OpenAI, Anthropic (via litellm), vLLM, ollama,
and most Chinese LLM providers that expose /v1/chat/completions.

Returns LLMResponse with .usage for interceptor compatibility.
"""

import logging
from typing import Any, Dict, List, Optional

from openai import OpenAI

from .config import config
from .models import LLMResponse, LLMUsage

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Thin wrapper around OpenAI SDK for OpenAI-compatible backends.

    Usage:
        client = LLMClient()
        resp = client.chat([{"role": "user", "content": "Hello"}])
        # resp.usage.prompt_tokens, resp.usage.completion_tokens
    """

    def __init__(
        self,
        base_url: str = None,
        api_key: str = None,
        model: str = None,
        timeout: float = None,
        max_retries: int = None,
    ):
        base_url = base_url or config.llm_base_url
        api_key = api_key or config.llm_api_key
        self.model = model or config.llm_model
        self.timeout = timeout or config.llm_timeout
        self.max_retries = max_retries or config.llm_max_retries

        self._client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=self.timeout,
            max_retries=self.max_retries,
        )
        logger.debug("LLMClient initialized: model=%s base_url=%s", self.model, base_url)

    def complete(self, prompt: str, **kwargs) -> LLMResponse:
        """
        Send a single text prompt and get completion.
        Compatible with models that support text completion, or wraps in chat format.
        """
        messages = [{"role": "user", "content": prompt}]
        return self.chat(messages, **kwargs)

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 4096,
        **kwargs,
    ) -> LLMResponse:
        """
        Send chat messages to the LLM.

        Returns LLMResponse with .usage for interceptor compatibility.
        All interceptor subclasses depend on response.usage.prompt_tokens
        and response.usage.completion_tokens.

        Raises:
            RuntimeError: on API call failure.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                **kwargs,
            )
        except Exception as e:
            logger.error("LLM call failed: %s", e)
            raise RuntimeError(f"LLM call failed: {e}") from e

        choice = response.choices[0]
        content = choice.message.content or ""

        usage = LLMUsage()
        if response.usage:
            usage = LLMUsage(
                prompt_tokens=response.usage.prompt_tokens or 0,
                completion_tokens=response.usage.completion_tokens or 0,
                total_tokens=response.usage.total_tokens or 0,
            )

        return LLMResponse(
            content=content,
            usage=usage,
            model=response.model,
            finish_reason=choice.finish_reason or "",
        )

    def chat_json(
        self,
        messages: List[Dict[str, str]],
        **kwargs,
    ) -> LLMResponse:
        """
        Convenience: request JSON-formatted output from the LLM.
        Falls back to raw text if JSON mode is not supported.
        """
        try:
            return self.chat(
                messages,
                response_format={"type": "json_object"},
                **kwargs,
            )
        except Exception:
            # Some local models don't support response_format
            return self.chat(messages, **kwargs)


# Singleton
llm_client = LLMClient()
