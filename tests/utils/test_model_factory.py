"""Tests for provider-neutral model construction."""

from unittest.mock import patch

from stock_analysis.utils.config import Config
from stock_analysis.utils.model_factory import create_chat_model


def test_creates_anthropic_model_with_anthropic_token_budget() -> None:
    """The factory translates the shared budget to Anthropic's max_tokens option."""
    config = Config(
        llm_provider="anthropic",
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
    )

    with patch("stock_analysis.utils.model_factory.ChatAnthropic") as chat_anthropic:
        create_chat_model(config, "claude-test", 512)

    chat_anthropic.assert_called_once_with(
        model="claude-test",
        api_key="sk-ant-test-key",
        temperature=0.7,
        max_tokens=512,
    )


def test_creates_ollama_model_with_local_base_url() -> None:
    """The factory translates the shared budget to Ollama's num_predict option."""
    config = Config(
        llm_provider="ollama",
        tavily_api_key="tvly-test-key",
        ollama_base_url="http://ollama.internal:11434",
        ollama_num_ctx=16384,
    )

    with patch("stock_analysis.utils.model_factory.ChatOllama") as chat_ollama:
        create_chat_model(config, "llama3.2:3b", 512)

    chat_ollama.assert_called_once_with(
        model="llama3.2:3b",
        base_url="http://ollama.internal:11434",
        temperature=0.7,
        num_predict=512,
        num_ctx=16384,
    )
