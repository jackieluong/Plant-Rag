"""
gemini_llm.py
-------------
Google Gemini implementation of BaseLLM.

SDK:  google-generativeai >= 0.7
API:  GenerativeModel.generate_content()

Key differences from Anthropic / OpenAI:
  • Gemini uses "model" / "user" roles (not "assistant").
  • Conversation history is passed as `contents` — a list of Content objects
    (or plain dicts with "role" and "parts" keys).
  • System instruction is set at model-construction time via `system_instruction`.
  • A new model instance is created each call because system_instruction is
    immutable after construction; this is cheap (no network call on init).
"""

from typing import List, Dict, Optional
import google.generativeai as genai

from chatbot.llm.base import BaseLLM
from config import GEMINI_API_KEY, GEMINI_MODEL, MAX_TOKENS, TEMPERATURE


class GeminiLLM(BaseLLM):

    def __init__(self) -> None:
        if not GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )
        genai.configure(api_key=GEMINI_API_KEY)
        self._model_name = GEMINI_MODEL
        print(f"[LLM] Provider: gemini  |  Model: {self._model_name}")

    @property
    def provider(self) -> str:
        return "gemini"

    def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
    ) -> str:
        # Gemini role names: "user" stays "user"; "assistant" maps to "model"
        contents = [
            {
                "role":  "model" if msg["role"] == "assistant" else "user",
                "parts": [msg["content"]],
            }
            for msg in messages
        ]

        model = genai.GenerativeModel(
            model_name=self._model_name,
            system_instruction=system_prompt or None,
            generation_config=genai.GenerationConfig(
                max_output_tokens=max_tokens or MAX_TOKENS,
                temperature=TEMPERATURE,
            ),
        )

        try:
            response = model.generate_content(contents)
            # Log non-STOP finish reasons so truncation is visible in output
            candidate = response.candidates[0] if response.candidates else None
            if candidate and str(candidate.finish_reason) not in ("FinishReason.STOP", "1", "STOP"):
                print(f"\n[GeminiLLM] finish_reason={candidate.finish_reason}", flush=True)
            return response.text
        except ValueError as exc:
            # Raised when finish_reason is RECITATION/SAFETY and text is blocked.
            candidate = response.candidates[0] if response.candidates else None
            finish_reason = candidate.finish_reason if candidate else "unknown"
            print(f"[GeminiLLM] Response blocked (finish_reason={finish_reason}): {exc} — returning partial text.")
            if candidate and candidate.content and candidate.content.parts:
                return "".join(p.text for p in candidate.content.parts if hasattr(p, "text"))
            return ""
        except Exception as exc:
            err = str(exc)
            if "RESOURCE_EXHAUSTED" in err or "429" in err:
                raise RuntimeError(
                    "Gemini quota exhausted. "
                    "Options:\n"
                    "  1. Switch provider: set LLM_PROVIDER=anthropic in .env\n"
                    "  2. Upgrade your Gemini plan at https://ai.google.dev\n"
                    "  3. Wait and retry (free tier resets daily)"
                ) from exc
            raise
