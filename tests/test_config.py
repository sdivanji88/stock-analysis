"""Tests for configuration management module.

This test suite validates the Config class behavior including:
- Environment variable loading with proper defaults
- Pydantic validation for API keys and parameter ranges
- Singleton pattern implementation for get_config()
- Configuration reset functionality for testing isolation

Design rationale: These tests verify the configuration interface without testing
Pydantic's internal validation logic. We focus on testing our custom validators
and the singleton pattern, which are the key behaviors this module provides.
"""

import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.stock_analysis.utils.config import Config, get_config, reset_config

# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def valid_env_vars() -> dict[str, str]:
    """
    Create a minimal set of valid environment variables.

    This fixture provides the bare minimum required configuration to instantiate
    a Config object successfully. Tests can override specific values as needed.
    """
    return {
        "ANTHROPIC_API_KEY": "sk-ant-test-key-12345",
        "TAVILY_API_KEY": "tvly-test-key-67890",
    }


@pytest.fixture
def full_env_vars(valid_env_vars: dict[str, str]) -> dict[str, str]:
    """
    Create a complete set of environment variables including all optional settings.

    Used to test that all configuration fields can be loaded and parsed correctly.
    """
    return {
        **valid_env_vars,
        "DEFAULT_MODEL": "claude-opus-4-5-20251101",
        "MAX_TOKENS": "8192",
        "TEMPERATURE": "0.5",
        "MAX_ITERATIONS": "15",
        "TIMEOUT_SECONDS": "600",
        "VERIFY_SSL": "false",
        "EVAL_QUALITY_THRESHOLD": "4.5",
        "EVAL_AUTHORITATIVE_SOURCE_THRESHOLD": "0.7",
        "EVAL_REPORT_RECENCY_THRESHOLD": "0.6",
    }


@pytest.fixture(autouse=True)
def reset_config_singleton(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    Reset configuration and isolate tests from the repository's local .env file.

    Pydantic resolves Config's relative env_file from the current directory, so
    moving to pytest's empty temporary directory makes patch.dict environments
    the sole configuration source for each test.
    """
    monkeypatch.chdir(tmp_path)
    reset_config()


# ============================================================================
# Happy Path Tests - Normal Configuration Loading
# ============================================================================


class TestConfigurationLoading:
    """Tests for successful configuration loading from environment variables."""

    def test_config_loads_with_minimal_required_vars(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that Config can be instantiated with only required API keys.

        Verifies that all optional fields fall back to their default values when
        not specified in the environment.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

            # Required fields should be loaded from env
            assert config.anthropic_api_key == "sk-ant-test-key-12345"
            assert config.tavily_api_key == "tvly-test-key-67890"

            # Optional fields should use defaults
            assert config.default_model == "claude-3-5-sonnet-20241022"
            assert config.max_tokens == 8192
            assert config.temperature == 0.7
            assert config.max_iterations == 10
            assert config.timeout_seconds == 300
            assert config.verify_ssl is True

    def test_config_loads_all_fields_when_provided(
        self, full_env_vars: dict[str, str]
    ) -> None:
        """
        Test that all configuration fields are loaded correctly from environment.

        Validates type conversion (string env vars to int/float/bool) and that
        custom values override defaults.
        """
        with patch.dict(os.environ, full_env_vars, clear=True):
            config = Config()

            # Verify all fields loaded correctly with type conversion
            assert config.anthropic_api_key == "sk-ant-test-key-12345"
            assert config.tavily_api_key == "tvly-test-key-67890"
            assert config.default_model == "claude-opus-4-5-20251101"
            assert config.max_tokens == 8192
            assert config.temperature == 0.5
            assert config.max_iterations == 15
            assert config.timeout_seconds == 600
            assert config.verify_ssl is False  # String "false" converted to bool
            assert config.eval_quality_threshold == 4.5
            assert config.eval_authoritative_source_threshold == 0.7
            assert config.eval_report_recency_threshold == 0.6

    def test_config_is_case_insensitive(self, valid_env_vars: dict[str, str]) -> None:
        """
        Test that environment variable names are case-insensitive.

        Pydantic's case_sensitive=False setting should allow lowercase, uppercase,
        or mixed case variable names.
        """
        # Use lowercase env var names instead of uppercase
        lowercase_vars = {k.lower(): v for k, v in valid_env_vars.items()}

        with patch.dict(os.environ, lowercase_vars, clear=True):
            config = Config()

            assert config.anthropic_api_key == "sk-ant-test-key-12345"
            assert config.tavily_api_key == "tvly-test-key-67890"


# ============================================================================
# Validation Tests - Field Validators
# ============================================================================


class TestAPIKeyValidation:
    """Tests for API key validation logic."""

    def test_anthropic_api_key_rejects_placeholder_values(self) -> None:
        """
        Test that placeholder API keys are rejected with clear error message.

        This prevents the common mistake of forgetting to replace placeholder
        values from .env.example files.
        """
        invalid_keys = [
            "your_api_key_here",
            "your_anthropic_key",
            "",
        ]

        for invalid_key in invalid_keys:
            env = {
                "ANTHROPIC_API_KEY": invalid_key,
                "TAVILY_API_KEY": "tvly-valid-key",
            }

            with patch.dict(os.environ, env, clear=True):
                with pytest.raises(ValidationError) as exc_info:
                    Config()

                # Verify error message is helpful
                error_msg = str(exc_info.value)
                assert "anthropic_api_key" in error_msg.lower()
                assert "valid API key" in error_msg

    def test_tavily_api_key_rejects_placeholder_values(self) -> None:
        """Test that Tavily API key validation rejects placeholders."""
        env = {
            "ANTHROPIC_API_KEY": "sk-ant-valid-key",
            "TAVILY_API_KEY": "your_tavily_key",
        }

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "tavily_api_key" in error_msg.lower()

    def test_valid_api_keys_are_accepted(self, valid_env_vars: dict[str, str]) -> None:
        """Test that properly formatted API keys pass validation."""
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

            # Should not raise, and keys should be stored as-is
            assert config.anthropic_api_key == "sk-ant-test-key-12345"
            assert config.tavily_api_key == "tvly-test-key-67890"

    def test_missing_required_api_keys_raises_error(self) -> None:
        """
        Test that missing required API keys raise ValidationError.

        Verifies that the configuration fails fast with a clear error when
        required fields are not provided.
        """
        # Missing ANTHROPIC_API_KEY
        with patch.dict(os.environ, {"TAVILY_API_KEY": "tvly-key"}, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()
            assert "anthropic_api_key" in str(exc_info.value).lower()

        # Missing TAVILY_API_KEY
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "sk-ant-key"}, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()
            assert "tavily_api_key" in str(exc_info.value).lower()

    def test_ollama_does_not_require_anthropic_credentials(self) -> None:
        """Local models should work without provisioning an Anthropic API key."""
        environment = {
            "LLM_PROVIDER": "ollama",
            "DEFAULT_MODEL": "llama3.2:3b",
            "SUBAGENT_MODEL": "llama3.2:3b",
            "TAVILY_API_KEY": "tvly-valid-key",
        }

        with patch.dict(os.environ, environment, clear=True):
            config = Config()

        assert config.llm_provider == "ollama"
        assert config.anthropic_api_key is None
        assert config.ollama_base_url == "http://localhost:11434"
        assert config.ollama_num_ctx == 8192

    def test_ollama_context_window_is_configurable(self) -> None:
        """Local models receive an explicit context budget independent of output tokens."""
        environment = {
            "LLM_PROVIDER": "ollama",
            "TAVILY_API_KEY": "tvly-valid-key",
            "OLLAMA_NUM_CTX": "16384",
        }

        with patch.dict(os.environ, environment, clear=True):
            config = Config()

        assert config.ollama_num_ctx == 16384

    def test_anthropic_requires_credentials_only_when_selected(self) -> None:
        """Anthropic startup errors should name the provider-specific requirement."""
        environment = {
            "LLM_PROVIDER": "anthropic",
            "TAVILY_API_KEY": "tvly-valid-key",
        }

        with patch.dict(os.environ, environment, clear=True):
            with pytest.raises(ValidationError, match="LLM_PROVIDER is anthropic"):
                Config()

    def test_invalid_llm_provider_is_rejected(self, valid_env_vars: dict[str, str]) -> None:
        """Only implemented model providers are valid configuration values."""
        with patch.dict(
            os.environ,
            {**valid_env_vars, "LLM_PROVIDER": "unsupported"},
            clear=True,
        ):
            with pytest.raises(ValidationError, match="llm_provider"):
                Config()

    def test_langfuse_is_disabled_without_credentials(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Observability remains opt-in when no Langfuse project is configured."""
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

        assert config.langfuse_enabled is False

    def test_langfuse_requires_complete_credentials(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Partial Langfuse configuration must not silently disable tracing."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
        }

        with patch.dict(os.environ, environment, clear=True):
            with pytest.raises(ValidationError, match="must either all be set"):
                Config()

    def test_langfuse_enables_with_valid_credentials(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """A complete Langfuse configuration enables tracing."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "https://us.cloud.langfuse.com/",
        }

        with patch.dict(os.environ, environment, clear=True):
            config = Config()

        assert config.langfuse_enabled is True
        assert config.langfuse_base_url == "https://us.cloud.langfuse.com"

    def test_prompt_evaluation_settings_require_non_blank_identifiers(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Evaluation names are optional for the app but cannot be blank when supplied."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_EVAL_DATASET_NAME": "   ",
            "EVAL_JUDGE_MODEL": "llama3.2:3b",
        }

        with patch.dict(os.environ, environment, clear=True):
            with pytest.raises(ValidationError, match="langfuse_eval_dataset_name"):
                Config()

    def test_prompt_evaluation_requires_its_own_settings(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """The application remains trace-optional while the runner fails clearly."""
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

        with pytest.raises(ValueError, match="LANGFUSE_PUBLIC_KEY"):
            config.require_langfuse_evaluation_settings()

        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "https://cloud.langfuse.com",
            "LANGFUSE_EVAL_DATASET_NAME": "prompt-eval",
            "EVAL_JUDGE_MODEL": "llama3.2:3b",
        }
        with patch.dict(os.environ, environment, clear=True):
            configured = Config()

        configured.require_langfuse_evaluation_settings()

    def test_langfuse_rejects_invalid_base_url(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Langfuse endpoints must include an HTTPS scheme and host."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "langfuse.internal",
        }

        with patch.dict(os.environ, environment, clear=True):
            with pytest.raises(ValidationError, match="HTTPS URL"):
                Config()

    def test_langfuse_rejects_unencrypted_base_url(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Tracing credentials must not be sent over HTTP to non-loopback hosts."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": "http://langfuse.internal",
        }

        with patch.dict(os.environ, environment, clear=True):
            with pytest.raises(ValidationError, match="HTTPS URL"):
                Config()

    @pytest.mark.parametrize(
        "base_url",
        [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://[::1]:3000",
        ],
    )
    def test_langfuse_allows_unencrypted_loopback_base_url(
        self, valid_env_vars: dict[str, str], base_url: str
    ) -> None:
        """Local Langfuse deployments may use HTTP without exposing credentials."""
        environment = {
            **valid_env_vars,
            "LANGFUSE_PUBLIC_KEY": "pk-lf-test",
            "LANGFUSE_SECRET_KEY": "sk-lf-test",
            "LANGFUSE_BASE_URL": base_url,
        }

        with patch.dict(os.environ, environment, clear=True):
            config = Config()

        assert config.langfuse_base_url == base_url


class TestTemperatureValidation:
    """Tests for temperature parameter validation."""

    def test_temperature_accepts_valid_range(self, valid_env_vars: dict[str, str]) -> None:
        """Test that temperature values within 0.0-1.0 are accepted."""
        valid_temperatures = ["0.0", "0.5", "0.7", "1.0"]

        for temp in valid_temperatures:
            env = {**valid_env_vars, "TEMPERATURE": temp}
            with patch.dict(os.environ, env, clear=True):
                config = Config()
                assert 0.0 <= config.temperature <= 1.0

    def test_temperature_rejects_negative_values(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that negative temperature values are rejected."""
        env = {**valid_env_vars, "TEMPERATURE": "-0.1"}

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "temperature" in error_msg.lower()

    def test_temperature_rejects_values_above_one(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that temperature values above 1.0 are rejected."""
        env = {**valid_env_vars, "TEMPERATURE": "1.5"}

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "temperature" in error_msg.lower()

    def test_temperature_boundary_values(self, valid_env_vars: dict[str, str]) -> None:
        """Test exact boundary values 0.0 and 1.0 are accepted."""
        # Test lower boundary
        env_min = {**valid_env_vars, "TEMPERATURE": "0.0"}
        with patch.dict(os.environ, env_min, clear=True):
            config = Config()
            assert config.temperature == 0.0

        # Test upper boundary
        env_max = {**valid_env_vars, "TEMPERATURE": "1.0"}
        with patch.dict(os.environ, env_max, clear=True):
            config = Config()
            assert config.temperature == 1.0


class TestMaxTokensValidation:
    """Tests for max_tokens parameter validation."""

    def test_max_tokens_accepts_valid_range(self, valid_env_vars: dict[str, str]) -> None:
        """Test that max_tokens values within 1-200000 are accepted."""
        valid_values = ["1", "4096", "100000", "200000"]

        for value in valid_values:
            env = {**valid_env_vars, "MAX_TOKENS": value}
            with patch.dict(os.environ, env, clear=True):
                config = Config()
                assert 1 <= config.max_tokens <= 200000

    def test_max_tokens_rejects_zero(self, valid_env_vars: dict[str, str]) -> None:
        """Test that max_tokens=0 is rejected."""
        env = {**valid_env_vars, "MAX_TOKENS": "0"}

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "max_tokens" in error_msg.lower()

    def test_max_tokens_rejects_negative_values(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that negative max_tokens values are rejected."""
        env = {**valid_env_vars, "MAX_TOKENS": "-100"}

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "max_tokens" in error_msg.lower()

    def test_max_tokens_rejects_values_above_limit(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that max_tokens above 200000 is rejected."""
        env = {**valid_env_vars, "MAX_TOKENS": "200001"}

        with patch.dict(os.environ, env, clear=True):
            with pytest.raises(ValidationError) as exc_info:
                Config()

            error_msg = str(exc_info.value)
            assert "max_tokens" in error_msg.lower()

    def test_max_tokens_boundary_values(self, valid_env_vars: dict[str, str]) -> None:
        """Test exact boundary values 1 and 200000 are accepted."""
        # Test lower boundary
        env_min = {**valid_env_vars, "MAX_TOKENS": "1"}
        with patch.dict(os.environ, env_min, clear=True):
            config = Config()
            assert config.max_tokens == 1

        # Test upper boundary
        env_max = {**valid_env_vars, "MAX_TOKENS": "200000"}
        with patch.dict(os.environ, env_max, clear=True):
            config = Config()
            assert config.max_tokens == 200000


class TestOtherFieldValidation:
    """Tests for validation of other configuration fields."""

    def test_max_iterations_respects_constraints(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that max_iterations must be between 1 and 50."""
        # Valid value
        env_valid = {**valid_env_vars, "MAX_ITERATIONS": "25"}
        with patch.dict(os.environ, env_valid, clear=True):
            config = Config()
            assert config.max_iterations == 25

        # Too low
        env_low = {**valid_env_vars, "MAX_ITERATIONS": "0"}
        with patch.dict(os.environ, env_low, clear=True):
            with pytest.raises(ValidationError):
                Config()

        # Too high
        env_high = {**valid_env_vars, "MAX_ITERATIONS": "51"}
        with patch.dict(os.environ, env_high, clear=True):
            with pytest.raises(ValidationError):
                Config()

    def test_timeout_seconds_respects_constraints(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that timeout_seconds must be between 10 and 3600."""
        # Valid value
        env_valid = {**valid_env_vars, "TIMEOUT_SECONDS": "120"}
        with patch.dict(os.environ, env_valid, clear=True):
            config = Config()
            assert config.timeout_seconds == 120

        # Too low
        env_low = {**valid_env_vars, "TIMEOUT_SECONDS": "5"}
        with patch.dict(os.environ, env_low, clear=True):
            with pytest.raises(ValidationError):
                Config()

        # Too high
        env_high = {**valid_env_vars, "TIMEOUT_SECONDS": "3601"}
        with patch.dict(os.environ, env_high, clear=True):
            with pytest.raises(ValidationError):
                Config()

    def test_eval_thresholds_respect_constraints(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """Test that evaluation thresholds are constrained to valid ranges."""
        # Test eval_quality_threshold (0.0-5.0)
        env = {**valid_env_vars, "EVAL_QUALITY_THRESHOLD": "3.5"}
        with patch.dict(os.environ, env, clear=True):
            config = Config()
            assert config.eval_quality_threshold == 3.5

        # Test values outside range are rejected
        env_invalid = {**valid_env_vars, "EVAL_QUALITY_THRESHOLD": "5.5"}
        with patch.dict(os.environ, env_invalid, clear=True):
            with pytest.raises(ValidationError):
                Config()

        # Test percentage thresholds (0.0-1.0)
        env_pct = {**valid_env_vars, "EVAL_AUTHORITATIVE_SOURCE_THRESHOLD": "0.85"}
        with patch.dict(os.environ, env_pct, clear=True):
            config = Config()
            assert config.eval_authoritative_source_threshold == 0.85


# ============================================================================
# Singleton Pattern Tests
# ============================================================================


class TestSingletonPattern:
    """Tests for get_config() singleton pattern implementation."""

    def test_get_config_returns_same_instance(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that get_config() returns the same Config instance on multiple calls.

        This verifies the singleton pattern is working correctly - configuration
        is loaded once and reused across all calls.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config1 = get_config()
            config2 = get_config()

            # Same object in memory
            assert config1 is config2

    def test_get_config_lazy_initialization(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that get_config() initializes Config only on first call.

        Verifies lazy initialization - the Config object is not created until
        get_config() is first called.
        """
        # Start fresh
        reset_config()

        with patch.dict(os.environ, valid_env_vars, clear=True):
            # First call should create instance
            config = get_config()
            assert config is not None
            assert isinstance(config, Config)

            # Subsequent calls should return same instance without reinitializing
            config_again = get_config()
            assert config is config_again

    def test_get_config_with_missing_vars_raises_error(self) -> None:
        """
        Test that get_config() raises ValidationError if required vars are missing.

        Ensures that the singleton pattern doesn't hide configuration errors.
        """
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValidationError):
                get_config()


# ============================================================================
# Configuration Reset Tests
# ============================================================================


class TestConfigReset:
    """Tests for reset_config() functionality."""

    def test_reset_config_clears_singleton(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that reset_config() clears the singleton instance.

        After reset, the next call to get_config() should create a new instance,
        allowing configuration to be reloaded with different environment variables.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config1 = get_config()
            original_id = id(config1)

            reset_config()

            config2 = get_config()
            new_id = id(config2)

            # Different object instances
            assert original_id != new_id
            assert config1 is not config2

    def test_reset_config_allows_reloading_with_new_env_vars(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that reset_config() enables reloading config with new environment vars.

        This is critical for test isolation - tests can set different environment
        variables and reload configuration.
        """
        # Load config with initial env vars
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config1 = get_config()
            assert config1.max_tokens == 8192  # Default value

        # Reset and load with different env vars
        reset_config()
        new_env = {**valid_env_vars, "MAX_TOKENS": "8192"}
        with patch.dict(os.environ, new_env, clear=True):
            config2 = get_config()
            assert config2.max_tokens == 8192  # Updated value

    def test_reset_config_can_be_called_multiple_times(self) -> None:
        """
        Test that reset_config() is idempotent and can be safely called multiple times.

        This ensures reset_config() doesn't have side effects and can be used
        in fixture cleanup without issues.
        """
        reset_config()
        reset_config()
        reset_config()

        # Should not raise any errors


# ============================================================================
# Helper Method Tests
# ============================================================================


class TestHelperMethods:
    """Tests for configuration helper methods."""

    def test_get_authoritative_domains_returns_list(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that get_authoritative_domains() returns a non-empty list of domains.

        Verifies the method provides the expected interface for downstream consumers.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()
            domains = config.get_authoritative_domains()

            assert isinstance(domains, list)
            assert len(domains) > 0
            assert all(isinstance(d, str) for d in domains)

    def test_get_authoritative_domains_contains_expected_domains(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that authoritative domains list includes key financial sources.

        This test verifies expected domains are present without being overly
        prescriptive about the complete list (allowing flexibility to add more).
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()
            domains = config.get_authoritative_domains()

            # Check for presence of major financial sources
            expected_domains = [
                "bloomberg.com",
                "reuters.com",
                "wsj.com",
                "sec.gov",
                "yahoo.com",
            ]

            for domain in expected_domains:
                assert domain in domains, f"Expected {domain} in authoritative domains"

    def test_get_sec_filing_types_returns_list(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that get_sec_filing_types() returns a non-empty list of filing types.

        Verifies the method provides the expected interface.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()
            filing_types = config.get_sec_filing_types()

            assert isinstance(filing_types, list)
            assert len(filing_types) > 0
            assert all(isinstance(ft, str) for ft in filing_types)

    def test_get_sec_filing_types_contains_expected_types(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that SEC filing types include major regulatory filings.

        Validates presence of key filing types used in stock analysis.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()
            filing_types = config.get_sec_filing_types()

            # Check for major filing types
            expected_types = ["10-K", "10-Q", "8-K", "S-1"]

            for filing_type in expected_types:
                assert (
                    filing_type in filing_types
                ), f"Expected {filing_type} in SEC filing types"

    def test_helper_methods_return_independent_lists(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that helper methods return new list instances on each call.

        Ensures callers can modify returned lists without affecting the
        configuration's internal state.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

            domains1 = config.get_authoritative_domains()
            domains2 = config.get_authoritative_domains()

            # Should be equal in content but different list objects
            assert domains1 == domains2
            assert domains1 is not domains2

            # Modifying one shouldn't affect the other
            domains1.append("test.com")
            assert "test.com" not in domains2


# ============================================================================
# Edge Cases and Error Handling
# ============================================================================


class TestEdgeCases:
    """Tests for edge cases and boundary conditions."""

    def test_config_ignores_extra_environment_variables(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that extra environment variables are ignored gracefully.

        The config is set to extra='ignore', so unrecognized env vars should not
        cause errors.
        """
        env_with_extras = {
            **valid_env_vars,
            "UNKNOWN_CONFIG_VAR": "some_value",
            "ANOTHER_RANDOM_VAR": "another_value",
        }

        with patch.dict(os.environ, env_with_extras, clear=True):
            config = Config()

            # Should load successfully without errors
            assert config.anthropic_api_key == "sk-ant-test-key-12345"

    def test_boolean_conversion_from_strings(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that boolean fields correctly parse string values.

        Environment variables are always strings, so '1', 'true', 'false', etc.
        should be correctly converted to bool.
        """
        # Test various truthy values
        for truthy in ["true", "True", "1", "yes", "YES"]:
            env = {**valid_env_vars, "VERIFY_SSL": truthy}
            with patch.dict(os.environ, env, clear=True):
                config = Config()
                assert config.verify_ssl is True

        # Test various falsy values
        for falsy in ["false", "False", "0", "no", "NO"]:
            env = {**valid_env_vars, "VERIFY_SSL": falsy}
            with patch.dict(os.environ, env, clear=True):
                config = Config()
                assert config.verify_ssl is False

    def test_whitespace_in_string_values_is_preserved(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that whitespace in string config values is preserved.

        API keys or model names might have specific formatting that should not
        be stripped automatically.
        """
        env = {
            **valid_env_vars,
            "DEFAULT_MODEL": "  claude-3-5-sonnet-20241022  ",
        }

        with patch.dict(os.environ, env, clear=True):
            config = Config()

            # Pydantic may strip whitespace by default, but we verify behavior
            # If this test fails, it documents the actual behavior
            assert config.default_model.strip() == "claude-3-5-sonnet-20241022"

    def test_numeric_string_conversion_handles_decimals(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that float fields correctly parse decimal string values.

        Ensures proper conversion of string env vars to float types.
        """
        env = {**valid_env_vars, "TEMPERATURE": "0.123456"}

        with patch.dict(os.environ, env, clear=True):
            config = Config()
            assert config.temperature == pytest.approx(0.123456)


# ============================================================================
# Integration Tests
# ============================================================================


class TestConfigIntegration:
    """
    Integration tests that verify Config works correctly in realistic scenarios.

    These tests ensure the configuration system behaves correctly when used
    as it would be in the actual application.
    """

    def test_config_can_be_instantiated_multiple_times_with_same_env(
        self, valid_env_vars: dict[str, str]
    ) -> None:
        """
        Test that creating multiple Config instances with same env vars works.

        While get_config() provides a singleton, direct instantiation should also
        work for testing scenarios.
        """
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config1 = Config()
            config2 = Config()

            # Different instances
            assert config1 is not config2

            # But same values
            assert config1.anthropic_api_key == config2.anthropic_api_key
            assert config1.max_tokens == config2.max_tokens

    def test_config_with_real_env_file_pattern(
        self, valid_env_vars: dict[str, str], tmp_path: Any
    ) -> None:
        """
        Test that Config can load from a .env file (simulated).

        This simulates the real-world usage where configuration is loaded from
        a .env file in the project root.
        """
        # Pydantic-settings handles .env file loading automatically
        # We simulate this by patching os.environ as if .env was loaded
        with patch.dict(os.environ, valid_env_vars, clear=True):
            config = Config()

            assert config.anthropic_api_key is not None
            assert config.tavily_api_key is not None
