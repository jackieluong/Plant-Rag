"""
memory.py
---------
Keeps the conversation history for a single chat session.

Each turn is stored as {"role": "user"|"assistant", "content": str}.
The history is passed to the LLM so it can answer follow-up questions
with full context of what was said earlier.
"""

from typing import List, Dict


class ConversationMemory:
    """
    Simple in-memory store for a multi-turn conversation.

    The LLM API expects a list of message dicts:
        [{"role": "user",      "content": "..."},
         {"role": "assistant", "content": "..."},
         ...]
    This class manages exactly that list.
    """

    def __init__(self, max_turns: int = 20) -> None:
        """
        Parameters
        ----------
        max_turns:
            Maximum number of complete turns (user + assistant pairs)
            to keep.  Older turns are dropped to avoid exceeding the
            LLM's context window.
        """
        self._history: List[Dict[str, str]] = []
        self._max_messages = max_turns * 2   # each turn = 2 messages

    def add_user_message(self, content: str) -> None:
        self._history.append({"role": "user", "content": content})
        self._trim()

    def add_assistant_message(self, content: str) -> None:
        self._history.append({"role": "assistant", "content": content})
        self._trim()

    def get_history(self) -> List[Dict[str, str]]:
        """Return the full conversation history as a list of message dicts."""
        return list(self._history)

    def clear(self) -> None:
        """Reset the conversation (start a new session)."""
        self._history.clear()

    def _trim(self) -> None:
        """Keep only the most recent *_max_messages* messages."""
        if len(self._history) > self._max_messages:
            # Always drop from the front (oldest messages first)
            self._history = self._history[-self._max_messages:]

    def __len__(self) -> int:
        return len(self._history)
