"""
Configuration management via environment variables.

All LLM settings read from env vars with sensible defaults for local models.
Single global config instance for the entire application.
"""

import os
from dataclasses import dataclass, field


@dataclass
class Config:
    """Application configuration from environment variables."""

    # ── LLM Backend ──
    llm_base_url: str = field(default_factory=lambda: os.getenv(
        "LLM_BASE_URL", "http://localhost:11434/v1"
    ))
    llm_api_key: str = field(default_factory=lambda: os.getenv(
        "LLM_API_KEY", "ollama"
    ))
    llm_model: str = field(default_factory=lambda: os.getenv(
        "LLM_MODEL", "gpt-4o-mini"
    ))
    llm_timeout: float = float(os.getenv("LLM_TIMEOUT", "120.0"))
    llm_max_retries: int = int(os.getenv("LLM_MAX_RETRIES", "2"))

    # ── Budget Defaults ──
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "100000"))
    default_max_api_calls: int = int(os.getenv("DEFAULT_MAX_API_CALLS", "50"))
    default_max_iterations: int = int(os.getenv("DEFAULT_MAX_ITERATIONS", "10"))
    default_max_cost_usd: float = float(os.getenv("DEFAULT_MAX_COST_USD", "5.0"))
    default_max_duration: float = float(os.getenv("DEFAULT_MAX_DURATION", "300.0"))

    # ── Architecture ──
    cross_layer_sample_rate: float = float(os.getenv(
        "CROSS_LAYER_SAMPLE_RATE", "0.05"
    ))
    max_escalations_per_hour: int = int(os.getenv(
        "MAX_ESCALATIONS_PER_HOUR", "3"
    ))


# Singleton
config = Config()
