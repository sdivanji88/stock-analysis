"""
Configuration management using Pydantic for type-safe settings.

Design rationale: Centralizes all configuration in one place, providing type safety,
validation, and clear documentation of all settings. This follows the "deep module"
principle - complex environment variable handling and validation is hidden behind
a simple interface.

The Config class handles:
- Environment variable loading with .env file support
- Type validation and conversion
- Default values for optional settings
- Clear error messages for missing required configuration
"""

import os
from typing import Any, Optional

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    """
    Application configuration loaded from environment variables.

    All settings are loaded from environment variables or a .env file. Required settings
    will raise a clear error if not provided. Optional settings have sensible defaults.

    Usage:
        config = Config()
        # Access settings as typed attributes
        api_key = config.anthropic_api_key
        max_tokens = config.max_tokens
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # Ignore extra env vars not defined here
    )

    # Required API Keys
    anthropic_api_key: str = Field(
        ...,
        description="Anthropic API key for Claude model access",
    )
    tavily_api_key: str = Field(
        ...,
        description="Tavily API key for web search functionality",
    )

    # Model Configuration
    default_model: str = Field(
        default="claude-3-5-sonnet-20241022",
        description="Default Claude model to use for main orchestrator",
    )
    subagent_model: str = Field(
        default="claude-3-5-haiku-20241022",
        description="Claude model to use for subagents (Haiku has higher rate limits)",
    )
    max_tokens: int = Field(
        default=8192,
        ge=1,
        le=200000,
        description="Maximum tokens per API request for main orchestrator (increased to accommodate full reports with many sources)",
    )
    subagent_max_tokens: int = Field(
        default=2048,
        ge=1,
        le=200000,
        description="Maximum tokens per API request for subagents (lower to avoid rate limits)",
    )
    temperature: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Model temperature for response generation",
    )

    # Orchestrator Configuration
    max_iterations: int = Field(
        default=10,
        ge=1,
        le=50,
        description="Maximum iterations for the research workflow",
    )
    timeout_seconds: int = Field(
        default=300,
        ge=10,
        le=3600,
        description="Timeout for API requests in seconds",
    )

    # Network Configuration
    verify_ssl: bool = Field(
        default=True,
        description="Whether to verify SSL certificates (set False only for dev with proxies)",
    )

    # Evaluation Configuration (optional, for testing/evaluation)
    eval_quality_threshold: float = Field(
        default=4.0,
        ge=0.0,
        le=5.0,
        description="Minimum average quality score for evaluation (1-5 scale)",
    )
    eval_authoritative_source_threshold: float = Field(
        default=0.6,
        ge=0.0,
        le=1.0,
        description="Minimum percentage of authoritative financial sources",
    )
    eval_report_recency_threshold: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Minimum percentage of financial reports from last 2 years",
    )

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, v: float) -> float:
        """Ensure temperature is within valid range for Claude API."""
        if not (0.0 <= v <= 1.0):
            raise ValueError("Temperature must be between 0.0 and 1.0")
        return v

    @field_validator("max_tokens", "subagent_max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        """Ensure max_tokens is reasonable for Claude API."""
        if v < 1:
            raise ValueError("max_tokens must be at least 1")
        if v > 200000:
            raise ValueError("max_tokens cannot exceed 200000")
        return v

    @field_validator("anthropic_api_key", "tavily_api_key")
    @classmethod
    def validate_api_keys(cls, v: str, info: Any) -> str:
        """
        Ensure API keys are not placeholder values.

        Design note: This prevents the common mistake of forgetting to replace
        placeholder values from .env.example.
        """
        if not v or v.startswith("your_") or v == "":
            field_name = info.field_name
            raise ValueError(
                f"{field_name} must be set to a valid API key. "
                f"Please update your .env file with a real API key."
            )
        return v

    def get_authoritative_domains(self) -> list[str]:
        """
        Return list of authoritative financial news/data domains.

        Design note: Centralizing this list here makes it easy to update and ensures
        consistency across all agents and evaluation code. These domains are considered
        highly reliable for stock analysis.
        """
        return [
            "yahoo.com",
            "finance.yahoo.com",
            "wsj.com",
            "marketwatch.com",
            "bloomberg.com",
            "reuters.com",
            "sec.gov",
            "google.com/finance",
            "seekingalpha.com",
            "fool.com",
            "morningstar.com",
            "cnbc.com",
            "barrons.com",
            "ft.com",  # Financial Times
            "investopedia.com",
        ]

    def get_sec_filing_types(self) -> list[str]:
        """
        Return list of SEC filing types relevant to stock analysis.

        These are the primary regulatory filings that contain official financial data
        for US public companies.
        """
        return [
            "10-K",  # Annual report
            "10-Q",  # Quarterly report
            "8-K",   # Current report (material events)
            "S-1",   # Initial registration
            "DEF 14A",  # Proxy statement
        ]


# Global configuration instance
# This singleton pattern provides a single source of truth for configuration
# across the entire application.
_config: Optional[Config] = None


def get_config() -> Config:
    """
    Get the global configuration instance.

    Returns:
        Config: The application configuration

    Design rationale: Using a singleton pattern with lazy initialization ensures:
    1. Configuration is loaded only once
    2. All modules use the same configuration
    3. Environment variables are validated at startup
    4. Easy to mock in tests by replacing the global _config

    Usage:
        from stock_analysis.utils.config import get_config

        config = get_config()
        api_key = config.anthropic_api_key
    """
    global _config
    if _config is None:
        _config = Config()
    return _config


def reset_config() -> None:
    """
    Reset the global configuration instance.

    This is primarily useful for testing, allowing tests to reload configuration
    with different environment variables.
    """
    global _config
    _config = None
