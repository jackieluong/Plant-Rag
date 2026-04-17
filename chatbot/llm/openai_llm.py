"""
openai_llm.py
-------------
OpenAI ChatGPT implementation of BaseLLM.

SDK:  openai >= 1.0
API:  chat.completions.create()

Key difference from Anthropic:
  OpenAI does NOT have a separate `system` parameter.
  The system prompt is injected as the FIRST message with role "system".
"""

from typing import List, Dict
import openai

from chatbot.llm.base import BaseLLM
from config import OPENAI_API_KEY, OPENAI_MODEL, MAX_TOKENS, TEMPERATURE


class OpenAILLM(BaseLLM):

    def __init__(self) -> None:
        if not OPENAI_API_KEY:
            raise ValueError(
                "OPENAI_API_KEY is not set. Add it to your .env file."
            )
        self._client = openai.OpenAI(api_key=OPENAI_API_KEY)
        self._model  = OPENAI_MODEL
        print(f"[LLM] Provider: openai  |  Model: {self._model}")

    @property
    def provider(self) -> str:
        return "openai"

    def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str = "",
    ) -> str:
        # Build the full message list: system first, then conversation history.
        full_messages: List[Dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=MAX_TOKENS,
                temperature=TEMPERATURE,
                messages=full_messages,
            )
            return response.choices[0].message.content
        except openai.RateLimitError as exc:
            err = str(exc)
            if "insufficient_quota" in err:
                raise RuntimeError(
                    "OpenAI account has no credits. "
                    "Options:\n"
                    "  1. Add credits at https://platform.openai.com/settings/billing\n"
                    "  2. Switch provider: set LLM_PROVIDER=anthropic in .env"
                ) from exc
            raise RuntimeError(
                f"OpenAI rate limit hit. Please wait and retry.\n{exc}"
            ) from exc
