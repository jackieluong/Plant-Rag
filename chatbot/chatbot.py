"""
chatbot.py
----------
Main chatbot class — ties together the RAG pipeline and the LLM.

Three execution paths per turn:

  Detection mode — GraphRAG  (disease_context + GRAPH_RAG_ENABLED=true)
  ──────────────────────────────────────────────────────────────────────
  1. Ingest detection to history DB + Neo4j DetectionEvent node.
  2. GraphRetriever walks the Neo4j graph for structured facts
     (pathogens, treatments, symptoms, community summary, history).
  3. multi_query_retrieve() provides supporting text chunks.
  4. Both are merged into a graph-augmented prompt.

  Detection mode — Dense only  (disease_context + GRAPH_RAG_ENABLED=false)
  ─────────────────────────────────────────────────────────────────────────
  Same as before: multi_query_retrieve() → structured report.
  Also persists the detection to history DB (graph step skipped).

  Chat mode  (no disease_context)
  ────────────────────────────────
  Free-form follow-up: single-query retrieval + conversational response.
"""

from typing import Optional, Dict, List

from chatbot.llm.base import BaseLLM
from chatbot.llm.factory import create_llm
from chatbot.memory import ConversationMemory
from chatbot.prompt_builder import (
    SYSTEM_PROMPT,
    build_detection_message,
    build_detection_message_with_graph,
    build_user_message,
)
from rag.query_builder import multi_query_retrieve
from rag.vector_store import VectorStore
from config import LOG_LLM_PAYLOAD, GRAPH_RAG_ENABLED
from chatbot.llm_logger import LLMLogger


class PlantDiseaseRAGChatbot:
    """
    RAG-augmented chatbot for plant disease questions.

    Parameters
    ----------
    vector_store:
        An initialised VectorStore (already indexed with documents).
    top_k:
        Chunks retrieved per query.
    llm:
        Optional pre-built LLM.  If None, create_llm() reads LLM_PROVIDER.
    graph_enabled:
        Override GRAPH_RAG_ENABLED from config.  Useful for testing.
    """

    def __init__(
        self,
        vector_store:  VectorStore,
        top_k:         int              = 3,
        llm:           Optional[BaseLLM] = None,
        graph_enabled: Optional[bool]   = None,
    ) -> None:
        self._store         = vector_store
        self._top_k         = top_k
        self._memory        = ConversationMemory(max_turns=20)
        self._llm           = llm or create_llm()
        self._logger        = LLMLogger() if LOG_LLM_PAYLOAD else None
        self._graph_enabled = graph_enabled if graph_enabled is not None else GRAPH_RAG_ENABLED

        # Lazy-loaded graph components — imported only when needed so the
        # chatbot starts even if neo4j package is not installed.
        self._graph_retriever  = None
        self._detection_repo   = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat(
        self,
        user_query:      str,
        disease_context: Optional[Dict] = None,
    ) -> Dict:
        """
        Send a message and get a response.

        Parameters
        ----------
        user_query:
            The user's question (plain text).
        disease_context:
            Detection result dict from the CV service:
              { plant_type, disease_name, confidence,
                severity (optional), additional_detail (optional) }

        Returns
        -------
        dict with keys:
            answer   – LLM reply (str)
            sources  – unique source filenames cited (List[str])
            chunks   – raw retrieved chunks (List[Dict])
            provider – which LLM backend was used (str)
            mode     – "detection_graph" | "detection" | "chat"
        """
        if disease_context:
            if self._graph_enabled:
                return self._detection_turn_graph(disease_context, user_query)
            return self._detection_turn(disease_context, user_query)
        return self._chat_turn(user_query)

    def switch_llm(self, provider: str) -> None:
        """Hot-swap the LLM backend mid-session. Memory is preserved."""
        self._llm = create_llm(provider)
        print(f"[Chatbot] Switched to provider: {provider}")

    def reset(self) -> None:
        """Clear conversation history."""
        self._memory.clear()
        print("[Chatbot] Conversation reset.")

    def get_history(self) -> List[Dict]:
        return self._memory.get_history()

    # ------------------------------------------------------------------
    # Detection turn — GraphRAG path
    # ------------------------------------------------------------------

    def _detection_turn_graph(self, detection: Dict, user_query: str = "") -> Dict:
        """
        GraphRAG detection turn.

        1. Persist detection to history DB + Neo4j.
        2. Retrieve structured graph context.
        3. Multi-query dense retrieval for supporting chunks.
        4. Merge into graph-augmented prompt → LLM.
        """
        # 1. Ingest (DB + graph node) — fire-and-forget on Neo4j failure
        self._ingest_detection(detection)

        # 2. Graph context (empty GraphContext returned gracefully on failure)
        graph_ctx = self._get_graph_retriever().retrieve(detection)

        # 3. Dense-vector chunks
        retrieved = multi_query_retrieve(
            detection=detection,
            vector_store=self._store,
            k_per_query=self._top_k,
        )

        # 4. Build prompt — with or without graph context
        message = build_detection_message_with_graph(
            detection=detection,
            retrieved_chunks=retrieved,
            graph_context=graph_ctx,
            user_query=user_query,
        )

        answer  = self._run_llm(message, mode="detection_graph")
        sources = list({c["filename"] for c in retrieved if c["filename"]})
        return {
            "answer":   answer,
            "sources":  sources,
            "chunks":   retrieved,
            "provider": self._llm.provider,
            "mode":     "detection_graph" if not graph_ctx.is_empty() else "detection",
            "graph_context": graph_ctx,
        }

    # ------------------------------------------------------------------
    # Detection turn — dense-only path  (unchanged behaviour)
    # ------------------------------------------------------------------

    def _detection_turn(self, detection: Dict, user_query: str = "") -> Dict:
        """
        Dense-vector detection turn.

        Always saves to detection history DB.
        Graph step is skipped (GRAPH_RAG_ENABLED=false).
        """
        # Persist to history DB even in dense mode
        self._ingest_detection(detection)

        retrieved = multi_query_retrieve(
            detection=detection,
            vector_store=self._store,
            k_per_query=self._top_k,
        )
        message = build_detection_message(
            detection=detection,
            retrieved_chunks=retrieved,
            user_query=user_query,
        )
        answer  = self._run_llm(message, mode="detection")
        sources = list({c["filename"] for c in retrieved if c["filename"]})
        return {
            "answer":   answer,
            "sources":  sources,
            "chunks":   retrieved,
            "provider": self._llm.provider,
            "mode":     "detection",
        }

    # ------------------------------------------------------------------
    # Chat turn — free-form follow-up
    # ------------------------------------------------------------------

    def _chat_turn(self, user_query: str) -> Dict:
        retrieved = self._store.search(user_query, k=self._top_k)
        message   = build_user_message(
            user_query=user_query,
            retrieved_chunks=retrieved,
        )
        answer  = self._run_llm(message, mode="chat")
        sources = list({c["filename"] for c in retrieved if c["filename"]})
        return {
            "answer":   answer,
            "sources":  sources,
            "chunks":   retrieved,
            "provider": self._llm.provider,
            "mode":     "chat",
        }

    # ------------------------------------------------------------------
    # Shared LLM runner
    # ------------------------------------------------------------------

    def _run_llm(self, message: str, mode: str = "chat") -> str:
        """Add message to memory, call LLM with full history, store reply."""
        self._memory.add_user_message(message)
        messages = self._memory.get_history()

        if self._logger:
            self._logger.log_input(
                messages, SYSTEM_PROMPT,
                provider=self._llm.provider, mode=mode,
            )

        answer = self._llm.generate(
            messages=messages,
            system_prompt=SYSTEM_PROMPT,
        )

        if self._logger:
            self._logger.log_output(
                answer,
                provider=self._llm.provider, mode=mode,
            )

        self._memory.add_assistant_message(answer)
        return answer

    # ------------------------------------------------------------------
    # Lazy-loaded graph helpers
    # ------------------------------------------------------------------

    def _get_graph_retriever(self):
        if self._graph_retriever is None:
            from graph.graph_retriever import GraphRetriever
            self._graph_retriever = GraphRetriever()
        return self._graph_retriever

    def _ingest_detection(self, detection: Dict) -> None:
        """
        Persist detection to history DB (always) and Neo4j (if enabled).
        Never raises — detection pipeline must not break on storage errors.
        """
        try:
            from graph.detection_ingestion import ingest_detection
            neo4j = None
            if self._graph_enabled:
                from graph.neo4j_client import Neo4jClient
                neo4j = Neo4jClient.get_instance()
            ingest_detection(detection, neo4j=neo4j)
        except Exception as exc:
            print(f"[Chatbot] Detection ingestion error (non-fatal): {exc}")
