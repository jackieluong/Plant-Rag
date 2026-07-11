"""
api/dependencies.py
-------------------
Singleton RAG pipeline components shared across all requests.

Initialized once at server startup via the FastAPI lifespan handler.
"""

import logging
import traceback
from typing import Optional

from rag.embeddings import EmbeddingModel

log = logging.getLogger("rag_api.deps")
from rag.vector_store import VectorStore
from rag.document_loader import load_documents
from rag.chunking import create_chunker
from api.session_store import SessionStore
from config import DATA_DIR, CHUNKING_STRATEGY


_embedding_model: Optional[EmbeddingModel] = None
_vector_store:    Optional[VectorStore]    = None
_session_store:   Optional[SessionStore]   = None


def init_pipeline() -> None:
    """
    Build the embedding model, vector store, and session store.
    Called once from the FastAPI lifespan on startup.
    Index documents only if the collection is empty.
    """
    global _embedding_model, _vector_store, _session_store

    _embedding_model = EmbeddingModel()
    _vector_store    = VectorStore(_embedding_model)

    if _vector_store.is_empty():
        log.info("Vector store empty — indexing documents ...")
        documents = load_documents(DATA_DIR)
        if documents:
            chunker = create_chunker()
            log.info("Chunking strategy: %s", CHUNKING_STRATEGY)
            chunks = chunker.split(documents)
            _vector_store.add_chunks(chunks)
            log.info("Indexed %d chunks.", len(chunks))
        else:
            log.warning("No documents found in data/ — vector store remains empty.")
    else:
        log.info("Vector store already populated — skipping indexing.")

    _session_store = SessionStore(_vector_store)
    log.info("Pipeline ready.")


def get_vector_store() -> VectorStore:
    assert _vector_store is not None, "Pipeline not initialized"
    return _vector_store


def get_session_store() -> SessionStore:
    assert _session_store is not None, "Pipeline not initialized"
    return _session_store


def chromadb_status() -> str:
    try:
        vs = get_vector_store()
        _ = vs.is_empty()
        return "ok"
    except Exception as exc:
        log.error("ChromaDB health check failed:\n%s", traceback.format_exc())
        return f"error: {exc}"
