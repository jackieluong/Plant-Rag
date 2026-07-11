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

import logging
import time
import traceback
from typing import List, Dict, Optional

import openai

from chatbot.llm.base import BaseLLM
from config import OPENAI_API_KEY, OPENAI_MODEL, MAX_TOKENS, TEMPERATURE

log = logging.getLogger("rag_api.openai")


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
        max_tokens: Optional[int] = None,
    ) -> str:
        # Build the full message list: system first, then conversation history.
        full_messages: List[Dict[str, str]] = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        log.info(
            "Sending to OpenAI — model=%s messages=%d max_tokens=%s",
            self._model, len(full_messages), max_tokens or MAX_TOKENS,
        )
        for i, msg in enumerate(full_messages):
            log.debug("  msg[%d] role=%s content=%r", i, msg["role"], msg["content"][:200])

        try:
            response = self._client.chat.completions.create(
                model=self._model,
                max_tokens=max_tokens or MAX_TOKENS,
                temperature=TEMPERATURE,
                messages=full_messages,
            )
            answer = response.choices[0].message.content
            log.info(
                "OpenAI response — finish_reason=%s tokens(prompt=%s completion=%s)",
                response.choices[0].finish_reason,
                response.usage.prompt_tokens if response.usage else "?",
                response.usage.completion_tokens if response.usage else "?",
            )
            log.debug("OpenAI answer: %r", answer[:300])
            return answer
        except openai.RateLimitError as exc:
            log.error("OpenAI rate limit:\n%s", traceback.format_exc())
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
        except openai.InternalServerError as exc:
            log.warning(
                "OpenAI internal server error (500) — retrying once in 3s. model=%s\n%s",
                self._model, traceback.format_exc(),
            )
            time.sleep(3)
            try:
                response = self._client.chat.completions.create(
                    model=self._model,
                    max_tokens=max_tokens or MAX_TOKENS,
                    temperature=TEMPERATURE,
                    messages=full_messages,
                )
                log.info("OpenAI retry succeeded.")
                return response.choices[0].message.content
            except openai.InternalServerError as retry_exc:
                log.error(
                    "OpenAI internal server error persists after retry — model=%s\nPayload preview: %r\n%s",
                    self._model,
                    [{"role": m["role"], "content": m["content"][:100]} for m in full_messages],
                    traceback.format_exc(),
                )
                raise RuntimeError(f"OpenAI internal server error (persisted after retry): {retry_exc}") from retry_exc
        except openai.APIError as exc:
            log.error("OpenAI API error:\n%s", traceback.format_exc())
            raise RuntimeError(f"OpenAI API error: {exc}") from exc
