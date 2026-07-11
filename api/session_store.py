"""
api/session_store.py
--------------------
In-memory store mapping session_id → PlantDiseaseRAGChatbot.

Each session has its own chatbot instance (and therefore its own
ConversationMemory). Sessions are evicted after SESSION_TTL_MINUTES
of inactivity.
"""

import logging
import time
import uuid
from threading import Lock
from typing import Dict, Optional, Tuple

log = logging.getLogger("rag_api.sessions")

from chatbot.chatbot import PlantDiseaseRAGChatbot
from rag.vector_store import VectorStore
from config import SESSION_TTL_MINUTES, TOP_K_RESULTS


# (chatbot, last_access_timestamp)
_Entry = Tuple[PlantDiseaseRAGChatbot, float]


class SessionStore:
    def __init__(self, vector_store: VectorStore) -> None:
        self._store:        Dict[str, _Entry] = {}
        self._lock:         Lock              = Lock()
        self._vector_store: VectorStore       = vector_store
        self._ttl_seconds:  float             = SESSION_TTL_MINUTES * 60

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def get_or_create(self, session_id: Optional[str] = None) -> Tuple[str, PlantDiseaseRAGChatbot]:
        """
        Return (session_id, chatbot).  Creates a new session if the id is
        unknown or expired.  Generates a fresh UUID when session_id is None.
        """
        sid = session_id or str(uuid.uuid4())
        with self._lock:
            self._evict_expired()
            if sid in self._store:
                chatbot, _ = self._store[sid]
                self._store[sid] = (chatbot, time.monotonic())
                return sid, chatbot

            chatbot = PlantDiseaseRAGChatbot(
                vector_store=self._vector_store,
                top_k=TOP_K_RESULTS,
                graph_enabled=True,
            )
            self._store[sid] = (chatbot, time.monotonic())
            log.info("New session created: %s (total active: %d)", sid, len(self._store))
            return sid, chatbot

    def delete(self, session_id: str) -> bool:
        with self._lock:
            if session_id in self._store:
                del self._store[session_id]
                return True
            return False

    def active_count(self) -> int:
        with self._lock:
            self._evict_expired()
            return len(self._store)

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [
            sid for sid, (_, ts) in self._store.items()
            if now - ts > self._ttl_seconds
        ]
        for sid in expired:
            del self._store[sid]
            log.info("Session evicted (TTL expired): %s", sid)
