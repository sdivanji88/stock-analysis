"""Tests for optional Langfuse callback configuration."""

from unittest.mock import Mock, patch

from stock_analysis.utils.config import Config
from stock_analysis.utils.langfuse_tracing import (
    TRACE_NAME,
    TRACE_TAG,
    configure_langfuse_tracing,
    shutdown_langfuse_tracing,
)


def test_disabled_tracing_returns_original_runnable() -> None:
    """No callback or Langfuse client is created without complete credentials."""
    runnable = Mock()
    config = Config(
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
        langfuse_public_key=None,
        langfuse_secret_key=None,
        langfuse_base_url=None,
    )

    result = configure_langfuse_tracing(runnable, config)

    assert result is runnable
    runnable.with_config.assert_not_called()


def test_enabled_tracing_configures_root_langgraph_run() -> None:
    """The graph receives one callback with stable, filterable run attributes."""
    runnable = Mock()
    traced_runnable = Mock()
    runnable.with_config.return_value = traced_runnable
    config = Config(
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        langfuse_base_url="https://cloud.langfuse.com",
    )

    with (
        patch("langfuse.Langfuse") as langfuse_client,
        patch("langfuse.langchain.CallbackHandler") as callback_handler,
    ):
        result = configure_langfuse_tracing(runnable, config)

    assert result is traced_runnable
    langfuse_client.assert_called_once_with(
        public_key="pk-lf-test",
        secret_key="sk-lf-test",
        base_url="https://cloud.langfuse.com",
    )
    callback_handler.assert_called_once_with(public_key="pk-lf-test")
    runnable.with_config.assert_called_once_with(
        {
            "callbacks": [callback_handler.return_value],
            "run_name": TRACE_NAME,
            "tags": [TRACE_TAG],
        }
    )


def test_shutdown_flushes_enabled_tracing() -> None:
    """A short-lived process stops the background exporter after its final run."""
    config = Config(
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
        langfuse_public_key="pk-lf-test",
        langfuse_secret_key="sk-lf-test",
        langfuse_base_url="https://cloud.langfuse.com",
    )

    with patch("langfuse.get_client") as get_client:
        shutdown_langfuse_tracing(config)

    get_client.return_value.shutdown.assert_called_once_with()


def test_shutdown_skips_disabled_tracing() -> None:
    """Disabled tracing must not initialize a client merely to exit."""
    config = Config(
        anthropic_api_key="sk-ant-test-key",
        tavily_api_key="tvly-test-key",
        langfuse_public_key=None,
        langfuse_secret_key=None,
        langfuse_base_url=None,
    )

    with patch("langfuse.get_client") as get_client:
        shutdown_langfuse_tracing(config)

    get_client.assert_not_called()
