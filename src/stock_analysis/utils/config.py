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

from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import Field, field_validator, model_validator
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

    # Provider credentials
    anthropic_api_key: str | None = Field(
        default=None,
        description="Anthropic API key, required when LLM_PROVIDER is anthropic",
    )
    tavily_api_key: str = Field(
        ...,
        description="Tavily API key for web search functionality",
    )
    sec_user_agent: str = Field(
        default="Stock Analysis research contact@example.com",
        min_length=8,
        description="Identifying User-Agent sent to SEC EDGAR endpoints",
    )
    langfuse_public_key: str | None = Field(
        default=None,
        description="Langfuse public key; enable tracing only with the complete Langfuse configuration",
    )
    langfuse_secret_key: str | None = Field(
        default=None,
        description="Langfuse secret key; enable tracing only with the complete Langfuse configuration",
    )
    langfuse_base_url: str | None = Field(
        default=None,
        description="Langfuse Cloud region or self-hosted URL (HTTP allowed only for loopback hosts)",
    )
    langfuse_eval_dataset_name: str | None = Field(
        default=None,
        description="Hosted Langfuse dataset used by the prompt-evaluation example",
    )

    # Model Provider Configuration
    llm_provider: Literal["anthropic", "ollama"] = Field(
        default="anthropic",
        description="Provider used for the orchestrator and its subagents",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Base URL of the Ollama server when LLM_PROVIDER is ollama",
    )
    ollama_num_ctx: int = Field(
        default=8192,
        ge=512,
        le=200000,
        description="Context window reserved for Ollama model requests",
    )
    eval_judge_model: str | None = Field(
        default=None,
        description="Local Ollama model used only by the prompt-evaluation judge",
    )

    # Model Configuration
    default_model: str = Field(
        default="claude-3-5-sonnet-20241022",
        description="Main orchestrator model name for the selected provider",
    )
    subagent_model: str = Field(
        default="claude-3-5-haiku-20241022",
        description="Subagent model name for the selected provider",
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
        """Ensure temperature is supported by all configured chat providers."""
        if not (0.0 <= v <= 1.0):
            raise ValueError("Temperature must be between 0.0 and 1.0")
        return v

    @field_validator("max_tokens", "subagent_max_tokens")
    @classmethod
    def validate_max_tokens(cls, v: int) -> int:
        """Ensure max_tokens is reasonable for the configured provider."""
        if v < 1:
            raise ValueError("max_tokens must be at least 1")
        if v > 200000:
            raise ValueError("max_tokens cannot exceed 200000")
        return v

    @field_validator("tavily_api_key")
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

    @field_validator("langfuse_public_key", "langfuse_secret_key")
    @classmethod
    def validate_langfuse_keys(cls, v: str | None, info: Any) -> str | None:
        """Reject values copied from example configuration when tracing is enabled."""
        if v is None:
            return None
        if not v.strip() or v.startswith("your_") or v.endswith("..."):
            raise ValueError(f"{info.field_name} must be set to a valid Langfuse key.")
        return v

    @field_validator("langfuse_base_url")
    @classmethod
    def validate_langfuse_base_url(cls, v: str | None) -> str | None:
        """Allow HTTPS endpoints, plus HTTP only for a local loopback Langfuse server."""
        if v is None:
            return None
        parsed = urlparse(v)
        loopback_hosts = {"localhost", "127.0.0.1", "::1"}
        is_local_http = parsed.scheme == "http" and parsed.hostname in loopback_hosts
        if not parsed.netloc or (parsed.scheme != "https" and not is_local_http):
            raise ValueError(
                "langfuse_base_url must be an HTTPS URL, or an HTTP URL for a loopback host."
            )
        return v.rstrip("/")

    @field_validator("langfuse_eval_dataset_name", "eval_judge_model")
    @classmethod
    def validate_evaluation_identifiers(cls, v: str | None, info: Any) -> str | None:
        """Reject blank evaluation settings before an experiment can be started."""
        if v is None:
            return None
        normalized = v.strip()
        if not normalized or normalized.startswith("your_") or normalized.endswith("..."):
            raise ValueError(f"{info.field_name} must be set to a valid identifier.")
        return normalized

    @model_validator(mode="after")
    def validate_selected_provider(self) -> "Config":
        """
        Validate only the credentials required by the active provider.

        Keeping this decision in configuration means local Ollama usage does not
        require a placeholder Anthropic key, while Anthropic failures still occur
        at startup rather than during an analysis request.
        """
        if self.llm_provider == "anthropic":
            if (
                not self.anthropic_api_key
                or self.anthropic_api_key.startswith("your_")
            ):
                raise ValueError(
                    "anthropic_api_key must be set to a valid API key when "
                    "LLM_PROVIDER is anthropic."
                )
        langfuse_values = (
            self.langfuse_public_key,
            self.langfuse_secret_key,
            self.langfuse_base_url,
        )
        if any(value is not None for value in langfuse_values) and not all(langfuse_values):
            raise ValueError(
                "LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL "
                "must either all be set or all be omitted."
            )
        return self

    @property
    def langfuse_enabled(self) -> bool:
        """Whether complete Langfuse credentials are configured for this process."""
        return self.langfuse_public_key is not None

    def require_langfuse_evaluation_settings(self) -> None:
        """Raise a focused error when the standalone evaluation runner lacks settings."""
        if not self.langfuse_enabled:
            raise ValueError(
                "LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL "
                "are required to run prompt evaluation."
            )
        if self.langfuse_eval_dataset_name is None:
            raise ValueError(
                "LANGFUSE_EVAL_DATASET_NAME is required to run prompt evaluation."
            )
        if self.eval_judge_model is None:
            raise ValueError("EVAL_JUDGE_MODEL is required to run prompt evaluation.")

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
_config: Config | None = None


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
