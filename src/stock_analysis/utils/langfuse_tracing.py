"""Attach optional Langfuse tracing at the LangGraph runnable boundary."""

import logging
from typing import Any

from stock_analysis.utils.config import Config

logger = logging.getLogger(__name__)

TRACE_NAME = "stock-analysis.agent-run"
TRACE_TAG = "stock-analysis"


def configure_langfuse_tracing(runnable: Any, config: Config) -> Any:
    """
    Return the runnable with Langfuse's LangChain callback when configured.

    The callback observes the complete LangGraph run, including its agent, tool,
    and model-generation children. Keeping the callback at this boundary avoids
    tracing configuration or credentials passed to individual models and tools.
    """
    if not config.langfuse_enabled:
        logger.info("Langfuse tracing is disabled because no Langfuse credentials are configured.")
        return runnable

    # Imports are deferred so a disabled application has no tracing side effects.
    from langfuse import Langfuse
    from langfuse.langchain import CallbackHandler

    Langfuse(
        public_key=config.langfuse_public_key,
        secret_key=config.langfuse_secret_key,
        base_url=config.langfuse_base_url,
    )
    handler = CallbackHandler(public_key=config.langfuse_public_key)

    logger.info("Langfuse tracing is enabled for stock-analysis agent runs.")
    return runnable.with_config(
        {
            "callbacks": [handler],
            "run_name": TRACE_NAME,
            "tags": [TRACE_TAG],
        }
    )


def shutdown_langfuse_tracing(config: Config) -> None:
    """Flush and stop Langfuse's background exporter before process exit."""
    if not config.langfuse_enabled:
        return

    from langfuse import get_client

    try:
        get_client().shutdown()
    except Exception:
        logger.exception("Langfuse tracing shutdown failed.")
