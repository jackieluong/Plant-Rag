"""
factory.py
----------
Creates the right LLM instance based on the LLM_PROVIDER config value.

This is the ONLY place that imports concrete provider classes.
Everything else (chatbot, future agent router) just calls create_llm()
and receives a BaseLLM — it never needs to know which provider is active.

Extending: add a new elif branch + a new concrete class. Nothing else changes.
"""

from chatbot.llm.base import BaseLLM
from config import LLM_PROVIDER


def create_llm(provider: str | None = None) -> BaseLLM:
    """
    Instantiate and return an LLM backend.

    Parameters
    ----------
    provider:
        One of "anthropic", "openai", "gemini".
        Defaults to the LLM_PROVIDER value in config / .env.
    """
    selected = (provider or LLM_PROVIDER).lower()

    if selected == "anthropic":
        from chatbot.llm.anthropic_llm import AnthropicLLM
        return AnthropicLLM()

    if selected == "openai":
        from chatbot.llm.openai_llm import OpenAILLM
        return OpenAILLM()

    if selected == "gemini":
        from chatbot.llm.gemini_llm import GeminiLLM
        return GeminiLLM()

    raise ValueError(
        f"Unknown LLM provider '{selected}'. "
        f"Choose one of: anthropic, openai, gemini"
    )
