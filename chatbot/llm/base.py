"""
base.py
-------
Abstract interface that every LLM provider must implement.

Design contract
---------------
- Messages are always in the NORMALIZED format:
      [{"role": "user" | "assistant", "content": str}, ...]
  Each provider translates this to its own SDK format internally.

- system_prompt is passed as a separate string, not injected into messages,
  because different APIs handle it differently:
    • Anthropic  → separate `system=` parameter
    • OpenAI     → prepend {"role": "system", "content": ...} to messages
    • Gemini     → `system_instruction=` in GenerativeModel / GenerateContentConfig

- generate() is the single method the chatbot calls. Providers must not
  leak SDK-specific types into the return value — always return plain str.

Adding a new provider
---------------------
1. Subclass BaseLLM.
2. Implement generate() and the `provider` property.
3. Register it in factory.py.
That's it — the chatbot, memory, and RAG code stay untouched.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional


class BaseLLM(ABC):
    """Common interface for all LLM backends."""

    @abstractmethod
    def generate(
        self,
        messages: List[Dict[str, str]],
        system_prompt: str = "",
        max_tokens: Optional[int] = None,
    ) -> str:
        """
        Generate the next assistant message.

        Parameters
        ----------
        messages:
            Full conversation history in normalized format.
            The last message is always from the user.
        system_prompt:
            Optional persona / instruction text for the model.

        Returns
        -------
        str — the model's reply (plain text, no SDK wrappers).
        """

    @property
    @abstractmethod
    def provider(self) -> str:
        """Human-readable provider name, e.g. 'anthropic', 'openai', 'gemini'."""
