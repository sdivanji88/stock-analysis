"""Create chat models without exposing provider details to the orchestrator."""

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama

from stock_analysis.utils.config import Config


def create_chat_model(config: Config, model_name: str, max_tokens: int) -> BaseChatModel:
    """
    Create a chat model for the configured provider.

    `max_tokens` is translated to the provider-specific setting here so callers
    use one token-budget concept regardless of whether the model is remote or local.
    """
    if config.llm_provider == "anthropic":
        # Config validates this at startup; the guard preserves the narrow factory contract.
        if config.anthropic_api_key is None:
            raise RuntimeError("Anthropic API key is missing for the configured provider.")
        return ChatAnthropic(
            model=model_name,
            api_key=config.anthropic_api_key,
            temperature=config.temperature,
            max_tokens=max_tokens,
        )

    return ChatOllama(
        model=model_name,
        base_url=config.ollama_base_url,
        temperature=config.temperature,
        num_predict=max_tokens,
        num_ctx=config.ollama_num_ctx,
    )
