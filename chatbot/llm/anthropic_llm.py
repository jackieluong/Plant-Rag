"""
anthropic_llm.py
----------------
Anthropic Claude implementation of BaseLLM.

SDK:  anthropic >= 0.28
API:  messages.create()  — system is a top-level parameter, separate from messages.
"""

from typing import List, Dict, Optional
import anthropic

from chatbot.llm.base import BaseLLM
from config import ANTHROPIC_API_KEY, ANTHROPIC_MODEL, MAX_TOKENS, TEMPERATURE


class AnthropicLLM(BaseLLM):

    def __init__(self) -> None:
        if not ANTHROPIC_API_KEY:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        self._model  = ANTHROPIC_MODEL
        print(f"[LLM] Provider: anthropic  |  Model: {self._model}")

    @property
    def provider(self) -> str:
        return "anthropic"

    def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
    ) -> str:
        # Anthropic accepts `system` as a dedicated top-level parameter.
        # The messages list must contain only "user" and "assistant" roles.
        response = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens or MAX_TOKENS,
            temperature=TEMPERATURE,
            system=system_prompt,
            messages=messages,
        )
        return response.content[0].text
